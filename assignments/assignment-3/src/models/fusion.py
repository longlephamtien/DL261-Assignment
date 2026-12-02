"""Fusion of the two streams. Simple fusion by #102, cross-attention by #104."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..interfaces import NUM_CLASSES
from . import register
from .text import TextEncoder, TextMaskHead, masked_mean  # noqa: F401  masked_mean re-exported
from .vision import VisionEncoder


class LateConcatFusion(nn.Module):
    """One pooled sentence vector broadcast onto the feature map and concatenated."""

    def __init__(self, vision_width: int, text_width: int, width: int = 256) -> None:
        super().__init__()
        self.out_channels = width
        self.project = nn.Sequential(
            nn.Conv2d(vision_width + text_width, width, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )

    def forward(self, vision: Tensor, text: Tensor, attention: Tensor) -> Tensor:
        sentence = masked_mean(text, attention)
        spread = sentence[:, :, None, None].expand(-1, -1, *vision.shape[-2:])
        return self.project(torch.cat([vision, spread.to(vision.dtype)], dim=1))


def position_encoding(channels: int, height: int, width: int) -> Tensor:
    """Fixed 2D sinusoids (1, H*W, C): half the channels encode the row, half the column."""
    if channels % 4:
        raise ValueError(f"the 2D encoding needs a width divisible by 4, got {channels}")
    quarter = channels // 4
    frequency = torch.exp(-math.log(10000.0) * torch.arange(quarter) / quarter)
    rows = torch.arange(height).unsqueeze(1) * frequency
    columns = torch.arange(width).unsqueeze(1) * frequency
    rows = torch.cat([rows.sin(), rows.cos()], dim=1)[:, None].expand(-1, width, -1)
    columns = torch.cat([columns.sin(), columns.cos()], dim=1)[None].expand(height, -1, -1)
    return torch.cat([rows, columns], dim=2).reshape(1, height * width, channels)


class CrossAttentionFusion(nn.Module):
    """Each visual position attends over the tokens, so a word can address a region.

    Late concatenation hands every position the same sentence vector; here each position weighs
    the words itself and receives its own. What follows is identical in both: the language vector
    is concatenated onto the visual feature and projected, so comparing the two varies only how
    the language reaches a position. The queries carry a position encoding because nearly half the
    expressions name a side, and a query that does not know where it is cannot weigh such a word.
    """

    def __init__(self, vision_width: int, text_width: int, width: int = 256, heads: int = 8) -> None:
        super().__init__()
        self.out_channels = width
        self.query = nn.Conv2d(vision_width, width, 1)
        self.query_norm = nn.LayerNorm(width)
        # Keys and values are the raw token states; the attention projects them to its own width.
        self.attend = nn.MultiheadAttention(width, heads, kdim=text_width, vdim=text_width, batch_first=True)
        self.attended_norm = nn.LayerNorm(width)
        self.project = nn.Sequential(
            nn.Conv2d(vision_width + width, width, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )

    def forward(self, vision: Tensor, text: Tensor, attention: Tensor) -> Tensor:
        height, width = vision.shape[-2:]
        queries = self.query_norm(self.query(vision).flatten(2).transpose(1, 2))
        queries = queries + position_encoding(queries.shape[-1], height, width).to(queries)
        # A row with no real token would mask every key and turn its softmax into NaN.
        ignored = ~attention.bool()
        ignored = ignored & ~ignored.all(dim=1, keepdim=True)
        attended, _ = self.attend(queries, text, text, key_padding_mask=ignored, need_weights=False)
        attended = self.attended_norm(attended).transpose(1, 2).unflatten(2, (height, width))
        return self.project(torch.cat([vision, attended], dim=1))


class FusionSegmenter(nn.Module):
    """Vision encoder, text encoder and a fusion, read by one mask head.

    The fusion returns a map at the encoder's 1/16 resolution; the head turns it into two-class
    logits, upsampled bilinearly to the input, so every fusion model shares one decoder and the
    ablation varies only the fusion.
    """

    def __init__(self, vision: nn.Module, text: nn.Module, fusion: nn.Module, width: int,
                 branch_widths: tuple[int, int] | None = None) -> None:
        super().__init__()
        self.vision = vision
        self.text = text
        self.fusion = fusion
        self.head = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, NUM_CLASSES, 1),
        )
        # One readout per modality, so each branch has a loss of its own (section 29.2). They feed
        # nothing into the fused prediction; they only supervise, and expose, what each stream
        # can resolve on its own.
        if branch_widths is None:
            self.image_head = self.text_head = None
        else:
            vision_width, text_width = branch_widths
            self.image_head = nn.Conv2d(vision_width, NUM_CLASSES, 1)
            self.text_head = TextMaskHead(text_width)

    @property
    def text_frozen(self) -> bool:
        return not any(p.requires_grad for p in self.text.parameters())

    def train(self, mode: bool = True) -> FusionSegmenter:
        super().train(mode)
        # A frozen encoder must not run dropout while the rest trains: its states would be noisy
        # for nothing, since no gradient reaches it.
        if self.text_frozen:
            self.text.eval()
        return self

    def forward(self, images: Tensor, tokens: Tensor, attention: Tensor) -> Tensor:
        return self.forward_branches(images, tokens, attention)["main"]

    def forward_branches(self, images: Tensor, tokens: Tensor, attention: Tensor) -> dict[str, Tensor]:
        """The fused logits under "main", plus each modality's own logits when the heads exist."""
        size = images.shape[-2:]
        visual = self.vision(images)
        states = self.text(tokens, attention)
        logits = self.head(self.fusion(visual, states, attention))
        outputs = {"main": F.interpolate(logits, size=size, mode="bilinear", align_corners=False)}
        if self.image_head is not None:
            outputs["image"] = F.interpolate(self.image_head(visual), size=size, mode="bilinear",
                                             align_corners=False)
            outputs["text"] = self.text_head(masked_mean(states, attention), size)
        return outputs


def check_arguments(modalities: Sequence[str], fusion: str, expected: str) -> None:
    if sorted(modalities) != ["image", "text"]:
        raise ValueError(f"a fusion model reads both modalities, got {list(modalities)}")
    if fusion != expected:
        raise ValueError(f"this model fuses by {expected!r}, got {fusion!r}")


@register("simple-fusion")
def build_simple_fusion(
    modalities: Sequence[str] = ("image", "text"),
    fusion: str = "late-concat",
    backbone: str = "mobilenet_v3_large",
    encoder: str = "distilbert-base-uncased",
    frozen_text: bool = True,
    width: int = 256,
    pretrained: bool = True,
    branch_heads: bool = True,
) -> nn.Module:
    """Late fusion over a frozen text encoder: model 3 of the proposal."""
    check_arguments(modalities, fusion, "late-concat")
    vision = VisionEncoder(backbone=backbone, pretrained=pretrained)
    text = TextEncoder(name=encoder, frozen=frozen_text)
    late = LateConcatFusion(VisionEncoder.out_channels, text.hidden_size, width)
    branch_widths = (VisionEncoder.out_channels, text.hidden_size) if branch_heads else None
    return FusionSegmenter(vision, text, late, width, branch_widths)


@register("improved-fusion")
def build_improved_fusion(
    modalities: Sequence[str] = ("image", "text"),
    fusion: str = "cross-attention",
    backbone: str = "mobilenet_v3_large",
    encoder: str = "distilbert-base-uncased",
    frozen_text: bool = False,
    heads: int = 8,
    width: int = 256,
    pretrained: bool = True,
    branch_heads: bool = True,
) -> nn.Module:
    """Cross-attention over a fine-tuned text encoder: model 4 of the proposal.

    With `frozen_text` it is the E5 control, which differs from the simple fusion in the fusion
    operation alone.
    """
    check_arguments(modalities, fusion, "cross-attention")
    vision = VisionEncoder(backbone=backbone, pretrained=pretrained)
    text = TextEncoder(name=encoder, frozen=frozen_text)
    cross = CrossAttentionFusion(VisionEncoder.out_channels, text.hidden_size, width, heads)
    branch_widths = (VisionEncoder.out_channels, text.hidden_size) if branch_heads else None
    return FusionSegmenter(vision, text, cross, width, branch_widths)
