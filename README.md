Estimate a randomized controlled trial's treatment effect, controlling for each student's prior knowledge.

The prior-knowledge control comes from knowledge-tracing models (BKT, DKT, DKT-P, IRT) trained on a **remnant**: problem
logs from students who were not in the trial. The trained models predict how each trial student will do on their
next problem, using only logs from before that problem. That prediction is then the control in
`outcome ~ treatment * control` (logistic by default; the formula and a linear model can be set in
[model.yaml](#treatment-effect-model)). A control that predicts the outcome better gives a narrower confidence interval for
the treatment effect. The original control, Prior5 (the average of the last five scores), is included as the
baseline.

```bash
uv run python analyzeRCT.py <remnant> <columns> <rct_students> <rct_data> [model flags]
```

---

## Contents

- [Setup](#setup)
- [Quick start](#quick-start)
- [Inputs](#inputs)
- [schema.yaml](#schemayaml)
- [Models](#models)
- [DKT settings and grid search](#dkt-settings-and-grid-search)
- [Treatment-effect model](#treatment-effect-model)
- [Outputs](#outputs)
- [Reading the results](#reading-the-results)
- [Reusing trained models](#reusing-trained-models)
- [Optional: mixed models in R](#optional-mixed-models-in-r)
- [Tests](#tests)
- [Project layout](#project-layout)
- [Known limitations](#known-limitations)

---

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). The CSVs in `Data/` are stored with Git LFS, so run
`git lfs pull` after cloning.

```bash
uv sync --no-install-package pybkt && uv sync
```

pyBKT is built from source to get its fast C++ fitter, so the first sync has to skip it. On macOS that build needs
OpenMP:

```bash
brew install libomp
uv sync --no-install-package pybkt
CPLUS_INCLUDE_PATH=$(brew --prefix libomp)/include LIBRARY_PATH=$(brew --prefix libomp)/lib uv sync
```

A CUDA GPU is used automatically if present. Otherwise training runs on CPU.

---

## Quick start

With the data in this repository:

```bash
uv run python analyzeRCT.py Data/Remnant.csv "end_time,discrete_score,skill_id/problem_id,user_xid" \
    Data/PriorRCT.csv Data/RCT.csv --Prior5 --BKT --DKT --DKT-P --IRT --out results/all_models
```

On a laptop CPU, the first run takes about 70 minutes: about 10 for BKT, a few for IRT, and the rest DKT and DKT-P training. Running again with the same
`--out` reuses the trained models and finishes in a few minutes. The report is written to
`results/all_models/summary.md`.

---

## Inputs

| # | Argument | What it is |
| --- | --- | --- |
| 1 | `remnant` | Problem logs from students **not** in the trial. The models are trained on these. |
| 2 | `columns` | The remnant's column names, as `order,score,skill/problem,user` or `order,score,problem,user`. |
| 3 | `rct_students` | Every problem log of the students **in** the trial, before and after it. |
| 4 | `rct_data` | The trial itself: one row per trial event, with the condition and the outcome. |

| Flag | What it does |
| --- | --- |
| `--Prior5` | Adds Prior5, the average of the student's last 5 scores (the original control). |
| `--BKT` | Adds Bayesian knowledge tracing. |
| `--DKT` | Adds deep knowledge tracing. |
| `--DKT-P` | Adds deep knowledge tracing with problem difficulty. |
| `--IRT` | Adds item response theory (2PL). |
| `--cold-start` | Adds a cold-start report: how much practice each student had on the target's skill, and every model's AUC by that practice. |
| `--model-config PATH` | The treatment-effect model: logistic or linear, and its formula. See [Treatment-effect model](#treatment-effect-model). |
| `--dkt-config PATH` | DKT / DKT-P settings, with optional grid search. See [DKT settings and grid search](#dkt-settings-and-grid-search). |
| `--schema PATH` | Column schema to use. Default: `schema.yaml` next to `rct_data`. |
| `--out DIR` | Where results go. Default: `results/<date-time>`. |

At least one model flag is required.

### The remnant's columns

- **order** is the order of a student's logs. It can be a log id (`id`) or a timestamp (`end_time`). Timestamps are
  parsed as ISO 8601.
- **score** is 0/1 correctness. Rows with any other value are dropped.
- **skill** is optional. Without it (`order,score,problem,user`), each problem is treated as its own skill.
  `rct_students` can have its own skill column (see schema.yaml); its blanks, or all of it if it has none, come from
  the remnant's skill for each problem.
- **problem** is the problem id. DKT-P uses it for per-problem difficulty, and it links rct_students to the
  remnant's skills.
- **user** is the student id.

Examples:

```text
id,discrete_score,skill_id/problem_id,user_xid      log id + skill
end_time,discrete_score,problem_id,user_xid         timestamp, no skill
```

### Data in this repository

| File | Role | Contents |
| --- | --- | --- |
| `Data/Remnant.csv` | remnant | 10.6M logs from 98,891 students, 2024-25 |
| `Data/PriorRCT.csv` | rct_students | 6.2M scored logs from the 20,865 trial students |
| `Data/RCT.csv` | rct_data | 88,726 trial events from 20,964 students, 49.4% treated |
| `Data/schema.yaml` | schema | Column mapping for the three files above |

---

## schema.yaml

The remnant's columns come from the command line. The columns of `rct_students` and `rct_data` are recorded in
`schema.yaml`.

1. **First run.** If there is no `schema.yaml`, the tool works out the columns (from their types, their names and
   which values match across the files), writes `schema.yaml`, and prints it.
2. **Check it.** Any column it couldn't decide is left blank and marked `UNSURE`, and the run stops until you fill
   those in. Check the guessed ones too.
3. **Later runs** read `schema.yaml` and skip the guessing.

`treatment`, `outcome` and each `exclude` rule can be a pandas expression instead of a column name.

```yaml
rct_students:
  order:     id
  score:     discrete_score
  problem:   problem_id
  user:      user_xid
rct_data:
  user:      user_xid
  log:       pl_id                        # matches rct_students.order
  problem:   problem_id                   # optional: clusters standard errors by problem
  class:     class_id                     # optional: clusters standard errors by class
  treatment: treatment                    # column or expression, 1 = treated
  outcome:   next_problem_across          # column or expression, 0/1
  prior5:    prior_5_across               # optional: blank = computed from rct_students
exclude:
  - user_xid <= 1000                      # internal test accounts
```

`rct_data.log` has to match `rct_students.order`. Each trial event's prediction target is the student's next scored
log after that event.

---

## Models

| Flag | Model | Trained on | Notes |
| --- | --- | --- | --- |
| `--Prior5` | Mean of the previous 5 scores | Nothing | Read from `rct_data.prior5` when set, otherwise computed from rct_students. |
| `--BKT` | Bayesian knowledge tracing with forgetting (pyBKT) | Remnant | One parameter set per skill, 5 EM restarts. Fitted in a subprocess (pyBKT's OpenMP clashes with PyTorch on macOS). |
| `--DKT` | LSTM over (skill, correct) | Remnant | Embed 100, hidden 200, 1 layer, lr 3e-3. |
| `--DKT-P` | LSTM over (skill, correct) + (problem, correct), with a next-problem embedding | Remnant | Embed 64, hidden 256, 1 layer, dropout 0.2, lr 1e-3. Problems seen fewer than 10 times share one embedding. |
| `--IRT` | 2PL item response theory: P(correct) = sigmoid(a · (ability − difficulty)) | Remnant | Difficulty and discrimination per problem (problems seen fewer than 10 times share one set). Each student's ability is re-estimated from their previous 200 logs before every target. |

DKT and DKT-P are trained for up to 30 epochs. Training stops early once validation AUC hasn't improved for 3 epochs,
using 10% of remnant students held out for validation. The default hyperparameters are the winners of the grid
search run on Turing; see below to change them.

Predictions use only logs from before the target problem, so nothing after treatment leaks into the control.

---

## DKT settings and grid search

[dkt.yaml](dkt.yaml) lists every DKT and DKT-P setting with its default, and running with it unchanged is the same as
running without it. Copy it, edit it, and pass it with `--dkt-config`:

```yaml
DKT:
  hidden_dim: [100, 200]   # a list is grid-searched
  num_layers: [1, 2]
training:
  epochs: 20
```

- **Any setting can be a list.** Every combination of the lists is trained (here 2 × 2 = 4 DKT models). The one with
  the best validation AUC is kept and used for the analysis.
- **Settings you leave out keep their default.** A misspelled setting is an error, not silently ignored.
- **Every combination is recorded** in `<out>/models/dkt_grid.csv`, with its validation AUC and best epoch.
- **Saved models are retrained only when their settings change.** A `dkt_models.pt` copied in from elsewhere (such
  as a Turing run) has no settings recorded, so it is always used as is.

| Setting | DKT | DKT-P | What it is |
| --- | --- | --- | --- |
| `embed_dim` | 100 | 64 | size of the input embeddings |
| `hidden_dim` | 200 | 256 | LSTM hidden units per layer |
| `num_layers` | 1 | 1 | stacked LSTM layers |
| `dropout` | | 0.2 | DKT-P output dropout, and between LSTM layers when `num_layers` > 1 |
| `lr` | 3e-3 | 1e-3 | Adam learning rate |
| `weight_decay` | 0 | 1e-5 | Adam weight decay |
| `training.epochs` | 30 | 30 | maximum epochs |
| `training.patience` | 3 | 3 | epochs without a validation AUC gain before stopping |
| `training.batch_size` | 256 | 256 | sequences per batch |

A grid multiplies training time: on the data in this repository each DKT model takes roughly 10 to 40 minutes on a
laptop CPU.

---

## Treatment-effect model

By default the effect comes from a logistic regression, `outcome ~ treatment * control`, with the control centered.
[model.yaml](model.yaml) holds these defaults. Copy it, edit it, and pass it with `--model-config`:

```yaml
family: linear                                         # or logistic
formula: outcome ~ treatment * control + prior_5_across
center: [control]                                      # centered before fitting
```

- **family.** `logistic` needs a 0/1 outcome and also reports the treatment odds ratio. `linear` works on a 0/1
  outcome (a linear probability model, effect in percentage points) or on any numeric outcome (effect in the
  outcome's own units; missing outcomes are dropped instead of counted as 0).
- **formula** is R-style ([formulaic](https://matthewwardrop.github.io/formulaic/)). The left side must be `outcome`
  and the right side must have a plain `treatment` term. `control` is each model's prediction in turn; the
  Unadjusted row is the same formula with every `control` term removed. `user`, `problem` and `prior5` are the
  schema's rct_data columns. Any other name is an rct_data column used as is, and events missing it are dropped
  from every row. `class` is a Python keyword, so name the class column itself, e.g. `C(class_id)`.
- **The effect** is always by g-computation: the mean difference between predicting every event as treated and as
  control, with a delta-method CI under every standard-error type.

---

## Outputs

```text
results/<name>/
├── schema.yaml        the columns used
├── predictions.csv    each trial event with its target log and every model's prediction
├── effects.csv        treatment effect per control and standard-error type
├── summary.md         the report to read
├── cold_start.csv     with --cold-start: each model's AUC (r for a non-0/1 outcome) by earlier attempts on the skill
└── models/            trained models, reused by later runs with the same --out
    ├── bkt_params.csv
    ├── dkt_models.pt
    ├── dkt_grid.csv   every DKT / DKT-P setting combination tried, with its validation AUC
    └── irt_params.csv
```

`results/` is ignored by git.

---

## Reading the results

The main table in `summary.md` has one row per control, plus **Unadjusted** (no control). All rows use the same
trial events: those every selected model could score.

| Column | Meaning |
| --- | --- |
| effect (pp) | Average treatment effect in percentage points (in the outcome's units, `effect (units)`, for a non-0/1 outcome): the mean difference between predicting every event as treated and as control. Shown as estimate ± 95% CI half-width. |
| odds ratio | Logistic only. Treatment odds ratio at the average value of the control, with its 95% CI. |
| AUC, R² | How well the model predicts the outcome (AUC for a 0/1 outcome only). R² is on the latent scale for logistic and the usual R² for linear; `R2` in effects.csv. Higher values give narrower CIs. |

**Model fit.** A second table shows how well each model's prediction on its own predicts the outcome: AUC, and
accuracy with a prediction of 0.5 or more counted as correct. The row "always the more common outcome" is the
accuracy to beat. For a non-0/1 outcome it shows the Pearson correlation instead.

**Cold start** (with `--cold-start`). For each prediction target, the number of earlier attempts the student had on
that target's skill, and each model's AUC at 0, 1-2, 3-5, 6-10 and more than 10 attempts. A model has little to go
on for a skill the student hasn't practised. Without a skill column every problem is its own skill, so nearly every
target is a cold start (98% in the data here), and BKT then predicts from problem difficulty alone.

**Standard errors.** `effects.csv` has every type, and `summary.md` compares their CI widths.

| SE type | Accounts for |
| --- | --- |
| `model` | Nothing beyond the model itself (events treated as independent). |
| `hc0` | Misspecified variance (White's robust SE). Events still treated as independent. |
| `student`, `class`, `problem` | Correlated events within one grouping. |
| `student+problem` | Correlation within students and within problems at once (two-way clustered). |

The main table uses `student+problem` when `rct_data` has a problem column, and `student` otherwise.

**Scales.** The percentage-point CI and the odds-ratio CI measure the same effect on different scales. Say which
one you are reporting. For example, ±0.63 pp and an odds-ratio CI 0.06 wide describe the same result.

---

## Reusing trained models

Training is the slow part. A model is trained only if `<out>/models` doesn't have it yet, so:

- Pass the same `--out` to reuse models from an earlier run, for example to add `--Prior5` or to rerun after editing
  `schema.yaml`.
- Copy a `bkt_params.csv`, `dkt_models.pt` or `irt_params.csv` from elsewhere (such as a Turing run) into `<out>/models` before
  running. The formats are the same as the Turing notebooks'.

If the remnant changes, use a new `--out`. Otherwise the old models are reused without warning. (DKT settings are
the exception: changing them retrains DKT.)

---

## Optional: mixed models in R

`R/glmer.R` fits the mixed-model version of the analysis on a finished run's `predictions.csv`:
`glmer(outcome ~ treatment * control + (1|user) + (1|problem) + (1|class))`.

```bash
Rscript R/glmer.R results/all_models/predictions.csv results/all_models/glmer prior5 bkt dkt dkt_p irt
```

It writes odds ratios (`_terms.csv`), fit statistics (`_fit.csv`) and percentage-point effects (`_pp.csv`). It needs
`install.packages(c("lme4", "marginaleffects"))`.

---

## Tests

```bash
uv run python -m pytest -q
```

The tests run the pipeline end to end on small synthetic data and finish in about 10 seconds.

---

## Project layout

```text
analyzeRCT.py            the command you run
analyzerct/
├── columns.py           parse the column argument, infer columns, read and write schema.yaml
├── load.py              read the three files into one shape, apply exclude rules
├── predict.py           find each trial event's target log and score it with every model
├── regression.py        read model.yaml: family, formula, centering
├── effects.py           treatment effect, CIs under every standard-error type
└── models/
    ├── prior5.py
    ├── bkt.py
    ├── dkt.py           DKT and DKT-P
    └── irt.py
dkt.yaml                 DKT / DKT-P settings (the defaults), for --dkt-config
model.yaml               treatment-effect model (the defaults), for --model-config
R/glmer.R                optional mixed-model analysis
tests/                   synthetic end-to-end tests
Data/                    the MQP trial data (Git LFS)
cli-design/README.md     original design notes
```

---

## Known limitations

- **Problems as skills.** Without a skill column, BKT becomes a per-problem model and DKT has about 99,000 "skills".
  This works, but real skill ids would likely give stronger BKT and DKT models.
- **Logs without a skill.** With a skill column, remnant rows with no skill (7.6% of `Remnant.csv`) are left out of
  BKT and DKT training.
- **Schema inference needs unique log ids.** If `rct_students` repeats a log id (as `PriorRCT.csv` does), the order
  column is left blank for you to fill in.
- **Duplicate timestamps.** With a timestamp order column, two logs from the same student at the same millisecond
  count as one.
- **Events without a prediction are dropped.** Trial events with no later scored log, or whose problem is unknown
  to a model, are left out of every row. In the current data that is 85,877 of 88,726 events kept.
