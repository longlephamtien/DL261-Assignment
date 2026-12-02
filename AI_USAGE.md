# AI Usage Disclosure

CO3133 course project, group DeepDive (Group 18).

## Adding an entry

Copy the template into the section for the assignment you are working on and fill in every field.

```
### <what the tool was asked to do>

- **Tool:** 
- **Used by:** 
- **Stage:** 
- **Prompt summary:** 
- **AI contribution:** 
- **Student verification:** 
- **Affected files/sections:** 
- **Responsible member:** 
- **Sources used for verification:** 
```

## Shared

### Choosing a framework for the GitHub Pages landing page

- **Tool:** Claude Opus 5
- **Used by:** Lê Phạm Tiến Long
- **Stage:** Course-wide, shared site and tooling
- **Prompt summary:** Asked which static site framework suits a GitHub Pages course site that has to host one landing page and three assignment pages
- **AI contribution:** Compared the candidates and recommended Astro with Tailwind, with content collections for the assignment pages
- **Student verification:** Built the site locally, deployed it to GitHub Pages, and confirmed the whole site is static with no runtime dependency
- **Affected files/sections:** `web/`, `.github/workflows/`
- **Responsible member:** Lê Phạm Tiến Long
- **Sources used for verification:** Astro documentation on static output and the `base` option; a real GitHub Pages deployment

### Rendering LaTeX formulas in the page UI

- **Tool:** Claude Opus 5
- **Used by:** Lê Phạm Tiến Long
- **Stage:** Course-wide, shared site and tooling
- **Prompt summary:** Asked whether a tool exists to convert LaTeX formulas into the page UI, and how the mapping works
- **AI contribution:** Recommended remark-math with rehype-katex so the formulas are rendered at build time, and explained how `$...$` and `$$...$$` map to inline and display math
- **Student verification:** Wrote formulas into the assignment page and inspected the built HTML to confirm KaTeX markup is produced and no JavaScript is shipped for it
- **Affected files/sections:** `web/astro.config.mjs`, `web/src/content/assignments/`
- **Responsible member:** Lê Phạm Tiến Long
- **Sources used for verification:** KaTeX and remark-math documentation; the generated HTML

### Debugging cross-references from MDX to the rendered page

- **Tool:** Claude Opus 5
- **Used by:** Lê Phạm Tiến Long
- **Stage:** Course-wide, shared site and tooling
- **Prompt summary:** Asked why the figure and table labels written in MDX did not resolve to the right numbers and links in the UI
- **AI contribution:** Traced the problem to the directive parsing stage and drafted the remark and rehype plugins that number the floats and resolve each reference to its target
- **Student verification:** Built the site and checked in the generated HTML that every label renders as a numbered float and every reference points at an existing one
- **Affected files/sections:** `web/src/lib/remark-scholarly.ts`, `web/src/lib/rehype-scholarly.ts`
- **Responsible member:** Lê Phạm Tiến Long
- **Sources used for verification:** remark-directive documentation; the generated HTML for the assignment page

## Assignment 1

### Deciding which aspects of the dataset the EDA should cover

- **Tool:** Claude Opus 5
- **Used by:** Lê Phạm Tiến Long
- **Stage:** Assignment 1, Milestone 1 draft
- **Prompt summary:** Asked which aspects of Fashion-MNIST the exploratory analysis should cover and whether the current coverage was sufficient
- **AI contribution:** Proposed adding class overlap, pixel correlation against distance, and the row, column, and patch sequence profiles, and pointed out that the handbook also requires input size and imbalance
- **Student verification:** Executed the notebook end to end, checked every figure against its printed output, and corrected two conclusions the measurements did not support
- **Affected files/sections:** `assignments/assignment-1/notebooks/eda.ipynb`; report Dataset and EDA
- **Responsible member:** Lê Phạm Tiến Long
- **Sources used for verification:** Notebook outputs recomputed from the committed split; the assignment handbook, section 13

### Reviewing the training code for correctness

- **Tool:** Claude Opus 5
- **Used by:** Lê Phạm Tiến Long
- **Stage:** Assignment 1, Milestone 1 draft
- **Prompt summary:** Asked whether the training code was correct
- **AI contribution:** Found that the run directory was written before the normalization statistics were computed, that metrics were rounded before checkpoint selection, and that model factories silently accepted unknown arguments; drafted the corrections
- **Student verification:** Ran the pipeline from two different working directories, inspected the written run configuration to confirm the statistics are present, and retrained both models to confirm the reported metrics are unchanged
- **Affected files/sections:** `assignments/assignment-1/src/train.py`, `src/data.py`, `src/utils.py`, `src/models/`
- **Responsible member:** Hồ Minh Nhật
- **Sources used for verification:** Real runs of `python -m src.data` and `python -m src.train`; the written run artifacts

### Writing pytest cases for the model contract

- **Tool:** Claude Opus 5
- **Used by:** Lê Phạm Tiến Long
- **Stage:** Assignment 1, Milestone 1 draft
- **Prompt summary:** Asked for pytest cases covering output shape, parameter count, and rejection of invalid model arguments
- **AI contribution:** Drafted `tests/test_models.py`, 18 cases across both models
- **Student verification:** Ran the suite, then checked a claim the assistant made about flattening being unconditional; it was wrong for unbatched input, so the guard was kept and a regression test added
- **Affected files/sections:** `assignments/assignment-1/tests/test_models.py`, `src/models/`
- **Responsible member:** Lê Phạm Tiến Long
- **Sources used for verification:** `torch.flatten` behaviour measured directly for rank 1, 2, and 4 tensors

### Proposing an MLP architecture suited to the dataset

- **Tool:** Gemini 3.8 Flash
- **Used by:** Hồ Minh Nhật
- **Stage:** Assignment 1, Milestone 1 draft
- **Prompt summary:** Asked which hidden layer sizes, activation, and regularization suit 28x28 grayscale images with ten balanced classes
- **AI contribution:** Suggested two hidden layers of 512 and 256 units with ReLU and dropout, and explained the trade-off against a single wider layer
- **Student verification:** Trained the proposed architecture and compared its parameter count and validation macro-F1 against the linear baseline before adopting it
- **Affected files/sections:** `assignments/assignment-1/configs/mlp.yaml`, `src/models/mlp.py`; report Methodology
- **Responsible member:** Hồ Minh Nhật
- **Sources used for verification:** The trained run artifacts; the assignment handbook, section 11.1

### Generating a code skeleton for the model module

- **Tool:** Gemini 3.8 Flash
- **Used by:** Hồ Minh Nhật
- **Stage:** Assignment 1, Milestone 1 draft
- **Prompt summary:** Asked for a skeleton of the model module that fits the registry interface, with depth, width, activation, and dropout taken from configuration
- **AI contribution:** Drafted the classifier class and its factory function
- **Student verification:** Completed and adjusted the skeleton by hand, then ran the model tests to confirm the output shape and the parameter count
- **Affected files/sections:** `assignments/assignment-1/src/models/mlp.py`
- **Responsible member:** Hồ Minh Nhật
- **Sources used for verification:** PyTorch documentation for `nn.Sequential` and `nn.Dropout`; the model test suite

### Reviewing whether the source code matches the handbook and is internally consistent

- **Tool:** Gemini 3.8 Flash
- **Used by:** Hồ Minh Nhật
- **Stage:** Assignment 1, Milestone 1 draft
- **Prompt summary:** Asked whether the modules satisfy the mandatory model requirements and whether they agree with each other on the batch and logits contract
- **AI contribution:** Compared the modules against the handbook requirements and pointed out where the interfaces disagreed
- **Student verification:** Re-read the relevant handbook sections and checked each point against the code, then ran the test suite
- **Affected files/sections:** `assignments/assignment-1/src/`
- **Responsible member:** Hồ Minh Nhật
- **Sources used for verification:** The assignment handbook, sections 11.1 and 11.3; the model test suite

### Drafting the experiment plan and fairness protocol

- **Tool:** Claude Opus 5
- **Used by:** Lê Phạm Tiến Long
- **Stage:** Assignment 1, Milestone 2 final
- **Prompt summary:** Asked for an experiment plan fixing the shared protocol, the seed count, the tuning budget, and a quantitative rule for deciding when one model is better
- **AI contribution:** Drafted `EXPERIMENTS.md`, proposed the non-overlap rule on mean plus or minus one standard deviation across seeds, and pointed out that the handbook requires this content in the report rather than as a repository file
- **Student verification:** Checked every protocol value against `configs/base.yaml` and the committed split, confirmed the per-epoch timings against the recorded runs, and confirmed each experiment maps to an existing backlog issue
- **Affected files/sections:** `assignments/assignment-1/EXPERIMENTS.md`, `README.md`; report Methodology
- **Responsible member:** Lê Phạm Tiến Long
- **Sources used for verification:** The assignment handbook, sections 1.5, 3.2, 12.1 and 12.2; run artifacts under `results/runs/`

## Assignment 2

### Checking the candidate datasets against the handbook thresholds

- **Tool:** Claude Opus 5
- **Used by:** Lê Phạm Tiến Long
- **Stage:** Assignment 2, Milestone 1 proposal
- **Prompt summary:** Asked whether the six candidate datasets met the section 19 thresholds, and which to choose
- **AI contribution:** Checked each candidate against the thresholds; found NYU Depth V2 short of the 5,000-pair floor at 1,449 labelled pairs, and a proposed Cityscapes link pointing at a resized subset rather than the official release
- **Student verification:** Re-read section 19 for every track, registered a Cityscapes account and confirmed the official packages, and reconciled the counts against each dataset's own documentation
- **Affected files/sections:** `assignments/assignment-2/PROPOSAL.md`; report Dataset description
- **Responsible member:** Lê Phạm Tiến Long
- **Sources used for verification:** The assignment handbook, sections 17, 18 and 19; the Cityscapes and NYU Depth dataset pages

### Designing the controlled experiment and ablation

- **Tool:** Claude Opus 5.5
- **Used by:** Hồ Minh Nhật
- **Stage:** Assignment 2, Milestone 3 final
- **Prompt summary:** Asked for an experiment plan giving each experiment a hypothesis, changed and fixed factors, metrics and a decision criterion
- **AI contribution:** Drafted `EXPERIMENTS.md`, confirmed every varied factor is already a configuration key the trainer reads, and derived the per-class hypotheses from the distribution analysis
- **Student verification:** Checked every protocol value against `configs/base.yaml`, the data loader and the committed split, and the budget against the proposal's compute table
- **Affected files/sections:** `assignments/assignment-2/EXPERIMENTS.md`; report Experimental design
- **Responsible member:** Hồ Minh Nhật
- **Sources used for verification:** The assignment handbook, sections 20 and 21; `assignments/assignment-2/PROPOSAL.md`

### Specifying the fine-tuning procedure

- **Tool:** Claude Opus 5.5
- **Used by:** Hồ Minh Nhật
- **Stage:** Assignment 2, Milestone 2 draft
- **Prompt summary:** Asked what the fine-tuning procedure still required against the existing code, then asked to complete it
- **AI contribution:** Recommended keeping the single-stage procedure of the proposal over staged unfreezing, moved the hardcoded flip probability into the configuration, and added tests holding the committed values
- **Student verification:** Ran the test suite on the branch and checked the documented procedure against `configs/base.yaml` and the proposal before merging
- **Affected files/sections:** `assignments/assignment-2/configs/base.yaml`, `src/data.py`, `tests/test_configs.py`; report Baseline and main methods
- **Responsible member:** Hồ Minh Nhật
- **Sources used for verification:** The assignment handbook, section 20; `assignments/assignment-2/PROPOSAL.md`, `configs/base.yaml`

### Checking the compute plan for the training runs

- **Tool:** Claude Opus 5
- **Used by:** Lê Phạm Tiến Long
- **Stage:** Assignment 2, Milestone 2 draft
- **Prompt summary:** Asked how many epochs each model could be trained for in the time remaining, and whether the planned budget was realistic
- **AI contribution:** Compared the per-epoch estimates in `results/compute.json` against the rate the running job was achieving, found the U-Net 1.22 times slower than estimated, and tabulated the finishing time at 10, 20, 30 and 40 epochs
- **Student verification:** Checked the projected finishing time against the per-epoch timings recorded in `history.json` as the runs progressed, and confirmed the budget left margin for evaluation
- **Affected files/sections:** `assignments/assignment-2/results/compute.json`; report Training setup
- **Responsible member:** Lê Phạm Tiến Long
- **Sources used for verification:** The per-epoch timings recorded in each run's `history.json`; `assignments/assignment-2/PROPOSAL.md`

### Reviewing the data loader for leakage

- **Tool:** Claude Opus 5
- **Used by:** Lê Phạm Tiến Long
- **Stage:** Assignment 2, Milestone 2 draft
- **Prompt summary:** Asked whether the data loading path could leak information between partitions, and whether the split holds the guarantees the proposal claims
- **AI contribution:** Traced the three routes by which leakage could enter and reported on each, and noted that masks must be resized by nearest neighbour since interpolating label ids produces classes present in neither neighbour
- **Student verification:** Confirmed 2,406, 569 and 500 images against the real archives, that no city appears in two partitions, and that validation and test batches arrive uncropped. The labelId to trainId table was checked against `cityscapesscripts.helpers.labels` rather than accepted, since a slip there would corrupt every later metric without failing
- **Affected files/sections:** `assignments/assignment-2/src/data.py`, `tests/test_data.py`; report Data splitting and Preprocessing
- **Responsible member:** Lê Phạm Tiến Long
- **Sources used for verification:** The official Cityscapes toolkit `labels.py`; the committed split file; the dataset on disk

## Assignment 3

### Auditing the Milestone 2 implementation and the experiment plan before the final runs

- **Tool:** Claude Opus 5.5, in Claude Code
- **Used by:** Lê Phạm Tiến Long
- **Stage:** Assignment 3, Milestone 3 final
- **Prompt summary:** Asked what Milestone 3 still required, and to check the existing code and experiment plan against it
- **AI contribution:** Found four problems: the simple and improved configurations differed in two factors, the fusion and whether the text encoder is frozen, so the planned ablation could not attribute a gain; the draft text-only baseline predicted an empty mask, later traced to its learning rate; the proposal defines mIoU over foreground and background while the code scores the foreground only; and the compute estimate omitted validation and loading, which put the planned matrix at about 38 hours
- **Student verification:** Checked each finding against the configuration files, the metric code and the draft runs' histories, then decided the budget of one seed and 10 epochs and the added control run
- **Affected files/sections:** `assignments/assignment-3/EXPERIMENTS.md`, `configs/`; report Data splitting, Experimental design, Training behaviour
- **Responsible member:** Lê Phạm Tiến Long
- **Sources used for verification:** The assignment handbook, sections 7.6, 29 and 30; PROPOSAL.md; the draft runs' history files

### Implementing the improved fusion, fixing the training issues, and preparing the experiment queue

- **Tool:** Claude Opus 5.5, in Claude Code
- **Used by:** Lê Phạm Tiến Long
- **Stage:** Assignment 3, Milestone 3 final
- **Prompt summary:** Asked to fix the code on a new branch, at 10 epochs with fewer seeds, following the Assignment 2 run script
- **AI contribution:** Implemented the cross-attention fusion with its position encoding; measured that the text encoder collapses at 3e-4 and gave it its own rate of 2e-5; kept the loader's workers alive between epochs; added the frozen-text control; rewrote the experiment plan and the run script
- **Student verification:** Ran the test suite and a short training of every configuration with a checkpoint reload before the main runs, then ran the queue and its results
- **Affected files/sections:** `src/models/fusion.py`, `src/train.py`, `src/data.py`, `scripts/experiments.sh`; report Baseline and main methods, Training setup
- **Responsible member:** Lê Phạm Tiến Long
- **Sources used for verification:** The assignment handbook, sections 29 and 30; PROPOSAL.md; the Assignment 2 run script

### Writing the evaluation, the comparison figures, and the support-and-conflict and error analyses

- **Tool:** Claude Opus 5.5, in Claude Code
- **Used by:** Lê Phạm Tiến Long
- **Stage:** Assignment 3, Milestone 3 final
- **Prompt summary:** Asked to implement the evaluation on the test splits, the figures, the support and conflict cases, and the error analysis
- **AI contribution:** Wrote src/evaluate.py, src/figures.py, src/interaction.py and src/errors.py, selecting every example and every error group by a stated rule; revised the example rule and the empty group after the overlays showed unrepresentative cases
- **Student verification:** Re-scoring every checkpoint on validation reproduced the training-time mIoU to within 4e-8; the grouping rules are covered by tests on hand-made counts; every overlay was inspected before use
- **Affected files/sections:** `src/evaluate.py`, `src/figures.py`, `src/interaction.py`, `src/errors.py`; report Quantitative results to Error analysis
- **Responsible member:** Lê Phạm Tiến Long
- **Sources used for verification:** The run directories and evaluation reports under results/; the assignment handbook, section 30

### Checking the experimental conclusions against the pre-registered criteria

- **Tool:** Claude Opus 5.5, in Claude Code
- **Used by:** Lê Phạm Tiến Long
- **Stage:** Assignment 3, Milestone 3 final
- **Prompt summary:** Asked whether the results support each hypothesis of the experiment plan, and whether each claim in the drafts holds
- **AI contribution:** Applied each criterion to validation, testA and testB; noted that the improved model's gain could not be attributed without the control run, and that one seed leaves margins under one point unresolved; re-checked the drafts against the result files and corrected two claims: a share given as 87% that is 77%, and a ranking said to hold on every split that does not hold on testB
- **Student verification:** [to be completed by the responsible member after checking the verdicts against results/figures/all/verdicts.json]
- **Affected files/sections:** `results/figures/all/verdicts.json`; report Comparison and discussion, Ablation study
- **Responsible member:** Lê Phạm Tiến Long
- **Sources used for verification:** EXPERIMENTS.md; the evaluation reports under results/evaluation/

### Drafting the report, the slides and the assignment page

- **Tool:** Claude Opus 5.5, in Claude Code
- **Used by:** Lê Phạm Tiến Long
- **Stage:** Assignment 3, Milestone 3 final
- **Prompt summary:** Asked to write the full report, the slides and the assignment page, following the Assignment 2 conventions
- **AI contribution:** Drafted every section of the report, the slides and the page from the committed results, and added the multimodal pipeline diagram
- **Student verification:** [to be completed by the responsible member after reading the final text]
- **Affected files/sections:** `assignments/assignment-3/report/`, `presentation/`, `web/src/content/assignments/assignment-3.mdx`
- **Responsible member:** Lê Phạm Tiến Long
- **Sources used for verification:** results/figures/, results/evaluation/, results/eda/
