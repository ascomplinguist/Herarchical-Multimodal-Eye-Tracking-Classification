# Hierarchical multimodal learning for eye tracking classification of Dyslexia, ADHD and ASD

[中文](README_ch.md)

This package uses hierarchical multimodal models for participant-level classification of Dyslexia (ETDD70), ADHD and ASD. Preprocessing converts eye-movement data into three maps and twelve scalar features, ready for prediction with published weights or model training.

The package includes 150 checkpoints: five binary tasks, six input conditions and five folds. All three datasets support preprocessing, training and classification. Integrated Gradients (IG) and paired event removal are available for full multimodal Dyslexia and ADHD models.

If you do not yet have research data, install the dependencies and start with the [quick example](#quick-example) to explore CSV summary inputs and outputs.

| Goal | Workflow |
|---|---|
| [Use published weights](#use-published-weights) | Prepare data → install → preprocess → export predictions → choose IG or removal → CSV summaries |
| [Train your own models](#train-models) | Prepare data → install → preprocess → train → analyze the saved predictions |

- [Before you start](#before-you-start)
- [Installation](#installation)
- [Preprocessing](#preprocessing)
- [Use published weights](#use-published-weights)
- [Run all five folds](#run-all-five-folds)
- [Train models](#train-models)
- [Baselines and other analyses](#baselines-and-other-analyses)
- [Optional overlays](#optional-overlays)
- [Synthetic examples](#synthetic-examples)
- [Data formats and analysis rules](#data-formats-and-analysis-rules)
- [Checkpoint files and workflow](#checkpoint-files-and-workflow)
- [Options](#options)

## Before you start

Obtain research data and stimulus images separately under their source access terms. First check that your data match the expected input:

| Dataset | Input needed for preprocessing |
|---|---|
| Dyslexia | Extracted ETDD70 root containing labels and T1/T4/T5 event files |
| ADHD | Fixation CSV with line and word annotations already prepared |
| ASD | Directory containing `Metadata_Participants.csv` and `Eye-tracking Output/` |

See [source data formats](#source-data-formats) for access sources, required columns and directory layouts. Stimulus images are used for ADHD subtype training and [optional overlays](#optional-overlays).

Run commands from the package root containing `preprocess.py`, replacing `/path/to/...` with your paths. Use new output directories for preprocessing, prediction, XAI and summaries, and keep the complete outputs for later steps. Training has separate resume rules.

## Installation

Use Python 3.12. Install **either the CPU or CUDA build** of PyTorch.

CPU:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
```

CUDA 12.4:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

Then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

Preprocessing requires only a CPU. Use `opencv-python-headless` without also installing `opencv-python`. Obtain eye-movement data, GPU drivers and any required fonts separately.

## Preprocessing

Convert raw eye-movement data into maps, scalar features and the data index used by the model. Choose the command for your dataset:

```bash
python preprocess.py --dataset adhd --input /path/to/adhd.csv --output outputs/adhd
python preprocess.py --dataset dyslexia --input /path/to/ETDD70 --output outputs/dyslexia
python preprocess.py --dataset asd --input /path/to/ASD --output outputs/asd
```

Results are saved under the specified `outputs/<dataset>/` directory. Later commands read its automatically generated `manifest.csv`, which indexes participants, contents, labels, features and tensor paths.

| Output | Purpose |
|---|---|
| `manifest.csv`, `tensors/*.npz` | Data index and numerical maps |
| `provenance.json`, `config_used.json` | Source and configuration records |
| `qc.csv`, `quality_summary.csv`, `exclusions.csv` | Quality counts and exclusions |

Use `--check-only` to validate inputs without writing outputs; it does not require `--output`. Add `--save-previews` to save display images without changing tensors. Screen dimensions and representation settings are in `configs/`; published weights require their original input specification.

## Use published weights

Continue from the Dyslexia preprocessing output to analyze **fold 0 of the full multimodal model on its original test participants**. Use the weights and verification files from the same fold directory; `--compatibility` checks that they match.

After exporting predictions, run IG, event removal or both, then generate the corresponding summaries. ASD and ablation checkpoints use the same prediction-export interface; the two XAI analyses below apply only to full multimodal reading models. For compatible supplied data, first read the [mode description](#compatible-supplied-data).

### 1. Export predictions

Load the published model to obtain probabilities and classifications for that fold's test participants. These predictions are the input to XAI.

```bash
python -m checkpointing.export_test_predictions \
  --checkpoint checkpoints/dyslexia/multimodal/fold_0/best_loss.pt \
  --compatibility checkpoints/dyslexia/multimodal/fold_0/legacy_compatibility.json \
  --manifest outputs/dyslexia/manifest.csv \
  --output predictions/dyslexia/fold_0 --mode reproduce
```

Results are saved in `predictions/dyslexia/fold_0/`. `test_predictions.csv` contains probabilities, classifications and TN/TP/FP/FN groups. Keep `provenance.json` alongside it: this records the weights and data used for the predictions.

### 2A. Calculate IG

Estimate how each map and the scalar features contribute to the model's positive-class score.

```bash
python explain.py ig \
  --checkpoint checkpoints/dyslexia/multimodal/fold_0/best_loss.pt \
  --compatibility checkpoints/dyslexia/multimodal/fold_0/legacy_compatibility.json \
  --manifest outputs/dyslexia/manifest.csv \
  --predictions predictions/dyslexia/fold_0/test_predictions.csv \
  --output xai/dyslexia/fold_0 --mode reproduce
```

Results are saved in `xai/dyslexia/fold_0/`. Each participant's `joint_ig.npz` contains full pixel and scalar attributions; the run-level `content_signed_ig.csv` supplies the values for the summary step.

### 2B. Run paired event removal

Compare changes in the model's score after removing different eye-movement events. This analysis runs independently of IG, using the predictions and original events to rebuild the map after removal.

```bash
python explain.py removal \
  --checkpoint checkpoints/dyslexia/multimodal/fold_0/best_loss.pt \
  --compatibility checkpoints/dyslexia/multimodal/fold_0/legacy_compatibility.json \
  --manifest outputs/dyslexia/manifest.csv \
  --predictions predictions/dyslexia/fold_0/test_predictions.csv \
  --source /path/to/ETDD70 \
  --output xai/dyslexia/fold_0_removal --mode reproduce
```

Results are saved in `xai/dyslexia/fold_0_removal/`. `content_means.csv` contains mean removal effects for each participant and task, ready for summarization. `trials.csv` and `coverage.csv` retain individual repetitions and matching coverage. See [paired removal and missing values](#paired-removal-and-missing-values) for the comparison conditions.

### 3. Generate CSV summaries

Summarize the preceding outputs at participant and group levels. Use the first command after IG and the second after event removal. They read `content_signed_ig.csv` and `content_means.csv`, respectively, from the supplied directory and its subdirectories; a single CSV is also accepted. Include each result only once.

```bash
python -m reporting.summarize_ig --dataset dyslexia \
  --input xai/dyslexia --output outputs/dyslexia_ig_summary
```

```bash
python -m reporting.removal --dataset dyslexia \
  --input xai/dyslexia --output outputs/dyslexia_removal_summary
```

Summaries are saved in `outputs/dyslexia_ig_summary/` and `outputs/dyslexia_removal_summary/`, respectively. Both contain participant-level `participant_summary.csv`, group statistics in `group_summary.csv` and a `provenance.json` source record.

IG also produces `ig_median_summary.csv`, showing four-decimal TN/TP medians for each input branch to compare net contributions. Full spatial attributions remain in the preceding step's NPZ files.

### ADHD and additional folds

| Task name | Classification | Full multimodal checkpoint directory |
|---|---|---|
| `merged` | Control vs all ADHD | `checkpoints/adhd/merged/multimodal/` |
| `control-vs-c` | Control vs ADHD-C | `checkpoints/adhd/control-vs-c/multimodal/` |
| `control-vs-i` | Control vs ADHD-I | `checkpoints/adhd/control-vs-i/multimodal/` |

All three ADHD tasks use `outputs/adhd/manifest.csv`. For removal, set `--source` to the raw ADHD CSV. Keep each task’s prediction and XAI outputs in separate directories.

For both ADHD XAI summaries, use `--dataset adhd` and `--input merged=/path/to/results`. Add `control-vs-c=PATH` or `control-vs-i=PATH` after the same `--input` to include more models. You do not need to add a `task` column; an existing column must match the assigned task.

See [run all five folds](#run-all-five-folds) for batch commands. Match each fold's weights, compatibility report and predictions, and include each participant only from their original test fold.

### Run all five folds

These Bash examples run `fold_0` through `fold_4` for the full multimodal Dyslexia model. Complete preprocessing and export predictions for all five folds first, then choose IG, removal or both. Each block stops if a command fails.

Results use separate `predictions/dyslexia_all_folds/` and `xai/dyslexia_all_folds/` directories to keep them apart from the single-fold example. Each fold's output directory must be new. If an NVIDIA GPU is available, add `--device cuda` to any of the three Python commands below; the default is CPU.

#### Export five-fold predictions

```bash
(
  for fold in 0 1 2 3 4; do
    python -m checkpointing.export_test_predictions \
      --checkpoint "checkpoints/dyslexia/multimodal/fold_${fold}/best_loss.pt" \
      --compatibility "checkpoints/dyslexia/multimodal/fold_${fold}/legacy_compatibility.json" \
      --manifest outputs/dyslexia/manifest.csv \
      --output "predictions/dyslexia_all_folds/fold_${fold}" \
      --mode reproduce || exit 1
  done
)
```

Each fold's `test_predictions.csv` is saved in `predictions/dyslexia_all_folds/fold_<n>/`.

#### Calculate five-fold IG

```bash
(
  for fold in 0 1 2 3 4; do
    python explain.py ig \
      --checkpoint "checkpoints/dyslexia/multimodal/fold_${fold}/best_loss.pt" \
      --compatibility "checkpoints/dyslexia/multimodal/fold_${fold}/legacy_compatibility.json" \
      --manifest outputs/dyslexia/manifest.csv \
      --predictions "predictions/dyslexia_all_folds/fold_${fold}/test_predictions.csv" \
      --output "xai/dyslexia_all_folds/ig/fold_${fold}" \
      --mode reproduce || exit 1
  done
)
```

Full attributions and `content_signed_ig.csv` are saved in `xai/dyslexia_all_folds/ig/fold_<n>/`.

#### Run five-fold event removal

This loop uses the five-fold predictions and raw events and runs independently of IG. Replace `--source` with your ETDD70 location.

```bash
(
  for fold in 0 1 2 3 4; do
    python explain.py removal \
      --checkpoint "checkpoints/dyslexia/multimodal/fold_${fold}/best_loss.pt" \
      --compatibility "checkpoints/dyslexia/multimodal/fold_${fold}/legacy_compatibility.json" \
      --manifest outputs/dyslexia/manifest.csv \
      --predictions "predictions/dyslexia_all_folds/fold_${fold}/test_predictions.csv" \
      --source /path/to/ETDD70 \
      --output "xai/dyslexia_all_folds/removal/fold_${fold}" \
      --mode reproduce || exit 1
  done
)
```

Each fold's `content_means.csv`, trial results and coverage are saved in `xai/dyslexia_all_folds/removal/fold_<n>/`.

#### Summarize five-fold results

Once all five folds of your chosen analysis have finished, summarize their common parent directory once. Run only the command for the analysis you completed:

```bash
python -m reporting.summarize_ig --dataset dyslexia \
  --input xai/dyslexia_all_folds/ig --output outputs/dyslexia_all_folds_ig_summary
python -m reporting.removal --dataset dyslexia \
  --input xai/dyslexia_all_folds/removal --output outputs/dyslexia_all_folds_removal_summary
```

Summaries read each fold's subdirectory. Include only this batch's results, keeping earlier single-fold or repeated runs separate. For ADHD, substitute the weights, manifest and raw-event paths using the task table above, use separate output directories per task, and summarize with `--dataset adhd --input TASK=PATH`.

### Compatible supplied data

The default `--mode reproduce` requires the original verified cohort and that fold’s test participants. `--mode new-data` analyzes compatible supplied data with diagnostic labels. Use the same mode for preprocessing, prediction export and XAI.

Supplied data must retain the original materials, event formats, feature order and coordinates. Dyslexia may contain fewer participants or available T1/T4/T5 tasks. Raw ADHD inputs still require the [original article structure](#source-data-formats). Normalization and removal thresholds remain fixed to the training fold. The output is still named `test_predictions.csv`; this does not make supplied participants original test subjects or establish external validation.

## Train models

After preprocessing, use the root-level `train.py` to train models. For ADHD, first create the shared split so all three tasks retain the same participant roles:

```bash
python train.py splits --dataset adhd --manifest outputs/adhd/manifest.csv --output adhd_splits.json
```

Choose the task you need:

```bash
python train.py train --task dyslexia --manifest outputs/dyslexia/manifest.csv --output-dir runs
python train.py train --task asd --manifest outputs/asd/manifest.csv --output-dir runs
python train.py train --task merged --manifest outputs/adhd/manifest.csv --splits adhd_splits.json --output-dir runs
python train.py train --task control-vs-c --manifest outputs/adhd/manifest.csv \
  --splits adhd_splits.json --source /path/to/adhd.csv --stimuli /path/to/stimuli --output-dir runs
python train.py train --task control-vs-i --manifest outputs/adhd/manifest.csv \
  --splits adhd_splits.json --source /path/to/adhd.csv --stimuli /path/to/stimuli --output-dir runs
```

ADHD subtype training uses class-balanced sampling and coordinate jitter, requiring raw events and stimulus PNGs. Validation and test data are not augmented. The default input is `multimodal`; alternatives are `maps-only`, `scalars-only`, `map1`, `map2` and `map3`. Use `--fold 0` for one fold, `--prepare-only` for validation and preparation, or `--dry-run` to validate inputs and display the command.

Experiments default to `runs/<task>-<input>/`, with `splits.json` and fold-level `best_checkpoint.pt`, `normalization.json`, `test_predictions.csv` and metrics. Task settings are in `modeling/profiles.json`.

For a newly trained full multimodal reading model, pass its saved predictions directly to XAI. Use `--experiment` instead of `--compatibility`; specify exactly one:

```bash
python explain.py ig \
  --checkpoint runs/dyslexia-multimodal/fold_0/best_checkpoint.pt \
  --experiment runs/dyslexia-multimodal \
  --manifest outputs/dyslexia/manifest.csv \
  --predictions runs/dyslexia-multimodal/fold_0/test_predictions.csv \
  --output xai/dyslexia_new/fold_0 --mode reproduce
```

Apply the same substitutions to removal and add `--source`. Newly trained checkpoints currently support only the saved-test-fold `reproduce` workflow; `new-data` requires a published checkpoint with its compatibility report.

## Baselines and other analyses

### Scalar baselines

Train LR, SVM and RF with the same saved five-fold split:

```bash
python -m modeling.train_baselines --dataset dyslexia --task binary \
  --manifest outputs/dyslexia/manifest.csv \
  --splits runs/dyslexia-multimodal/splits.json \
  --feature-mode mean --output analyses/dyslexia_ml_mean
```

`--feature-mode mean` averages available contents equally within each participant; `content` concatenates them in a fixed order. Run the two representations separately. Outputs include fold predictions, fitted models and selection records. Use `--task binary` for Dyslexia/ASD, or an ADHD task name. ADHD subtype baselines require the shared full-cohort split.

### Performance comparisons and summaries

Prepare five-fold test predictions for each model before calculating metrics and intervals. Replace the Maps-only path with its completed experiment:

```bash
python -m analysis.report --task dyslexia \
  --models Multimodal=runs/dyslexia-multimodal Maps-only=/path/to/maps_only LR-average=analyses/dyslexia_ml_mean/lr \
  --reference Multimodal --output analyses/dyslexia_report
```

Main outputs include `fold_metrics.csv`, `conditional_intervals.csv`, `paired_auroc.csv`, probability metrics and `calibration_bins.csv`. Models must share test participants, labels and splits. Assign model names with `--models NAME=PATH`.

Then summarize fold metrics as comparison tables:

```bash
python -m reporting.performance \
  --input dyslexia=analyses/dyslexia_report \
  --reference Multimodal --baseline-models LR-average \
  --input-models Multimodal Maps-only \
  --output outputs/dyslexia_performance_summary
```

Outputs are `model_summary.csv`, `classification_table.csv`, `ablation_table.csv` and provenance. Model names must match the preceding command. Omit `--baseline-models` to skip highest-baseline selection. This descriptive display choice uses mean test-fold AUROC, with ties resolved by list order; it neither refits models nor performs tests.

### Reading behavior and summaries

This analysis uses raw events and saved splits to calculate diagnostic-group event proportions. For ADHD, supply the merged model’s full-cohort split:

```bash
python -m analysis.behavior --dataset adhd --source /path/to/adhd.csv \
  --manifest outputs/adhd/manifest.csv --splits adhd_splits.json \
  --output analyses/adhd_behavior
```

Summarize its `participant_content.csv` with:

```bash
python -m reporting.behavior --dataset adhd \
  --input analyses/adhd_behavior --output outputs/adhd_behavior_summary
```

Outputs include participant/group summaries and `behavior_table.csv`. For Dyslexia, change the dataset, ETDD70 source, manifest and split paths; also select Dyslexia in the summary command. All diagnostic-group participants are included, regardless of prediction outcome.

## Optional overlays

After IG completes and converges, overlay attributions and actual input maps on the original reading stimuli:

```bash
python explain.py overlay \
  --ig-runs xai/dyslexia/fold_0 \
  --stimuli /path/to/stimuli --output xai/dyslexia/overlays
```

`--stimuli` accepts an image directory only. It searches recursively for the following filenames; no stimulus CSV is required.

| Dataset | Filenames and dimensions |
|---|---|
| Dyslexia | `s7_stimuli_t1.jpg`, `s7_stimuli_t4.jpg`, `s7_stimuli_t5.jpg`; 1680 × 1050; `.jpeg`/`.png` also accepted |
| ADHD | Original `emrlab_i001t010p01l01.png` format; 1024 × 768; `i` identifies the article, `p` the page, and the layout suffix must be `l01` |

Missing images, duplicate matches and incorrect dimensions raise errors. Two-page ADHD recordings use segment order for page assignment. Ambiguous single-page records require `--page-map /path/to/page_map.csv` with `subject_id,observation_id,page`, covering every included recording.

You may supply several folds after `--ig-runs`, all from the same model and mode. Outputs include 300 dpi PNGs, numerical group means, `membership.csv`, `display_scales.csv` and source settings. Display scaling does not change the numerical attributions.

## Synthetic examples

These examples use invented attributions, metrics and counts to help you explore the summary commands after installation. They require no participant data and summarize existing values without training a model or computing IG.

### Quick example

Start with one synthetic Dyslexia IG file to generate participant and group summaries:

```bash
python -m reporting.summarize_ig --dataset dyslexia \
  --input reporting/examples/synthetic_dyslexia_ig.csv --output outputs/example_dyslexia_ig
```

Open `outputs/example_dyslexia_ig/ig_median_summary.csv` to see TN/TP medians for each input branch in T1/T4/T5. The same directory contains `participant_summary.csv` and `group_summary.csv` for participant values and group statistics.

### Additional summary examples

Choose the commands you need below. Each example uses a separate output directory.

```bash
# ADHD joint IG summaries
python -m reporting.summarize_ig \
  --input merged=reporting/examples/synthetic_ig_merged.csv  \
          control-vs-c=reporting/examples/synthetic_ig_adhdc.csv  \
          control-vs-i=reporting/examples/synthetic_ig_adhdi.csv \
  --output outputs/example_adhd_ig

# Paired event-removal summaries
python -m reporting.removal --dataset adhd \
  --input merged=reporting/examples/synthetic_removal_content.csv --output outputs/example_adhd_removal
python -m reporting.removal --dataset dyslexia \
  --input reporting/examples/synthetic_dyslexia_removal_content.csv --output outputs/example_dyslexia_removal

# Classification performance summary
python -m reporting.performance --input custom=reporting/examples/synthetic_fold_metrics.csv \
  --baseline-models LR RF --output outputs/example_performance

# Eye-movement behavior summaries
python -m reporting.behavior --dataset adhd \
  --input reporting/examples/synthetic_behavior_content.csv --output outputs/example_adhd_behavior
python -m reporting.behavior --dataset dyslexia \
  --input reporting/examples/synthetic_dyslexia_behavior_content.csv --output outputs/example_dyslexia_behavior
```

## Data formats and analysis rules

### Source data formats

| Dataset | Access source and default screen dimensions |
|---|---|
| ADHD | Obtain from the data holder under the relevant access terms; 1024 × 768 |
| Dyslexia | [ETDD70](https://doi.org/10.5281/zenodo.13332134); 1680 × 1050 |
| ASD | [Source dataset](https://doi.org/10.6084/m9.figshare.20113592.v1); 1280 × 1024 |

**ADHD:** each row is a fixation event, with milliseconds and pixel coordinates. Required fields are `id, group, trial, psid, line_page, witem, wno, fno, fonset, xpos, ypos, fixdur, sacdur`. Groups are 1=Control, 2=ADHD-C and 3=ADHD-I; `psid` identifies an article and `trial` a page recording. The source must contain 22 article labels; each participant may have 1–22 articles and each article one or two pages. Two-page trials must be adjacent with continuous word order; valid line labels are 1–4. Sample-level gaze cannot be used directly as a fixation table. Line and word labels must already be prepared; the original manual AOI-correction interface is not included.

**Dyslexia:** supply the extracted ETDD70 root containing `dyslexia_class_label.csv` and `data/data/Subject_*_T1_*_fixations.csv`, `*_saccades.csv`, with corresponding T4/T5 files. Labels require `subject_id,class_id` (0/1); fixations require `fix_x,fix_y,duration_ms,start_ms,end_ms,aoi_line`; saccades require `start_x,start_y,end_x,end_y,duration_ms`. Supplied events are retained without redetection. Original-study mode requires 70 participants and 210 recordings.

**ASD:** the root contains `Metadata_Participants.csv` and `Eye-tracking Output/`. Metadata needs `ParticipantID,Class` (ASD/TD); sample CSVs need `Participant,Trial,Stimulus,RecordingTime [ms],Category Right,Index Right,Point of Regard Right X [px],Point of Regard Right Y [px]`. File count is not participant count; use the processed manifest for the valid cohort.

ASD events are reconstructed from right-eye samples. Identical same-timestamp samples are retained once; conflicts are invalid. The interval is the median positive time difference, falling back to 20 ms. Gaps above three intervals and invalid samples interrupt sequences. Only consecutive valid Fixation/Saccade samples with the same type and index are merged. Durations sum temporal supports and coordinates are time-weighted means; these are reconstructed estimates, not instrument-exported event durations. Duplicate segments with identical participant, trial, stimulus and complete ordered input are retained once. Outputs record exclusions, duplicates and source audits.

### Maps and scalar order

Map1 uses full-screen measurement-valid fixations weighted by `log1p(duration_ms)` Gaussians. Map2/Map3 encode rightward/leftward transitions between adjacent valid fixations; transitions do not bridge invalid events and zero horizontal displacement is excluded. Maps are float32 arrays of shape `3 × 224 × 224`, with Gaussian sigma 2 output pixels, truncation at 3 sigma and additive overlap. Preprocessing does not fit training-fold normalization.

The twelve scalar features follow the order below, also stored as `scalar_feature_order` in the manifest. Do not reorder them. ASD’s last three describe horizontal movement rather than reading order.

| Position | ADHD/Dyslexia | ASD |
|---|---|---|
| 1 | `log1p_recording_duration_ms` | Same as reading datasets |
| 2 | `log1p_fixation_count` | Same as reading datasets |
| 3 | `log1p_total_fixation_duration_ms` | Same as reading datasets |
| 4 | `mean_fixation_duration_ms` | Same as reading datasets |
| 5 | `std_fixation_duration_ms` | Same as reading datasets |
| 6 | `mean_saccade_duration_ms` | Same as reading datasets |
| 7 | `std_saccade_duration_ms` | Same as reading datasets |
| 8 | `mean_saccade_amplitude_roi` | Same as reading datasets |
| 9 | `std_saccade_amplitude_roi` | Same as reading datasets |
| 10 | `regression_fraction` | `leftward_fraction` |
| 11 | `mean_progression_amplitude_roi` | `mean_rightward_amplitude_roi` |
| 12 | `mean_regression_amplitude_roi` | `mean_leftward_amplitude_roi` |

Custom `--config` files copied from `configs/<dataset>.json` accept only `dataset`, `screen.width`, `screen.height` and `representation_mode`; keep `all_valid_horizontal_c3`. They do not configure column renaming or event formulas. `qc.csv` and `quality_summary.csv` contain recording-level counts, not group means. ASD also exports stimulus, source, duplicate and sequence sidecars; the current CNN does not use those sidecars as LSTM inputs.

### Splits and model selection

Stratified participant-level five-fold CV uses one test fold, the next validation fold and three training folds. ADHD stratifies the three diagnostic groups; subtype tasks filter their saved roles without reshuffling. Map clipping (P99), normalization, scalar standardization and class weights use training participants only.

Neural checkpoints are selected by validation loss; validation AUROC breaks ties within `1e-12`, and improvements determine early stopping. The threshold is fixed at 0.5. Default maximum epochs/patience are 100/20 for Dyslexia, 100/10 for ASD and 150/25 for ADHD. Other defaults are in `modeling/profiles.json`; overrides change the research setup.

Baseline imputation, missingness indicators and LR/SVM scaling are fitted on training data. Validation AUROC selects the candidate, with grid order breaking ties. Training and validation data are not combined for refitting.

### IG and aggregation

Joint IG attributes the participant-level positive-class logit to maps and scalars together. The map reference is raw zero transformed by the saved normalization; the scalar reference is zero in standardized space. Trapezoidal integration starts with 64 intervals and doubles while the residual exceeds 0.01 logit, up to 1,024. Unconverged outputs remain flagged; they have not passed completeness checks and overlays reject them.

Each participant's `joint_ig.npz` preserves full pixel and scalar attributions. `ig_completeness.json` records completeness checks, and `segment_index.csv` maps arrays to input recordings. Keep the NPZ files: branch sums cannot reconstruct spatial attribution arrays.

Summaries read `content_signed_ig.csv`, summing twelve scalar attributions within participant/content before equal-content averaging for ADHD. Dyslexia T1/T4/T5 remain separate. Signs are retained, not replaced by absolute values. Participant outputs include TN/TP/FP/FN; group medians and quartiles describe TN/TP only. These are prediction-defined subsets, not complete diagnostic groups, and attribution scales across separately trained models are not directly comparable.

Required input fields are `subject_id,group,content_id,component,signed_sum`, with three map branches and either all twelve scalar features or one pre-summed scalar row. Optional `fold` must be consistent within participant/model. Legacy Dyslexia files using `task=T1/T4/T5` without `content_id` remain supported. Validation checks structure and aggregation, not the derivation of a pre-summed value or reproduction of published results.

### Paired removal and missing values

Supported comparisons are short/long fixations, short/long same-line rightward and leftward transitions, and same-line/cross-line leftward transitions. Same-line/cross-line rightward comparisons are omitted from the public implementation: no Dyslexia participant met the event-count requirement, and ADHD matched-article coverage was limited and variable, so these were not primary results.

Training participants define content-specific median fixation durations and same-line, direction-specific transition distances: values ≤ median are short and values > median long. Same/cross-line membership requires identifiable endpoint line labels; cross-line leftward movements are not assumed to be return sweeps.

Each repetition samples three events without replacement from each target/control pool within participant, content and map, then removes each set separately. Defaults are 30 repetitions and seed 42. Only the selected map channel is rebuilt; other maps and scalars stay fixed. `Δlogit = original − post-removal logit`; a positive value means a decrease. `Excess = target_delta − control_delta` is calculated within paired trials, not by subtracting group medians.

Raw events must reconstruct the saved maps. With published weights, `reproduce` recomputes training thresholds and checks the bundled file; `new-data` reads that fold’s fixed `train_thresholds.csv`, never refitting on supplied data. Insufficient-event trials/articles are excluded, not zero-filled. Successful trials are averaged within participant/content; ADHD then averages successfully paired articles equally, whereas Dyslexia keeps reading tasks separate. Summaries read `content_means.csv`, not `trials.csv` or already-averaged `subject_means.csv`.

Required fields are `subject_id,group,content_id,channel,condition,target_delta,control_delta,excess`; optional `fold` must be consistent. Keep trial-level data and `coverage.csv`: content means cannot recover failed matches. A participant with no successful match is absent from that condition’s count. Neither removal nor IG establishes causation.

### Behavior and performance statistics

Behavior ratios are calculated within participant/content, then averaged equally over available ADHD articles; Dyslexia tasks stay separate. Denominators are all valid fixations for long fixations, all same-line transitions with identifiable endpoint labels in the relevant direction for long transitions, and all valid leftward transitions, including unknown line labels, for cross-line leftward proportions. Zero targets remain zero; zero denominators are missing. Group means and sample SD use participant values; SD is undefined for n<2. Merged ADHD overlaps its subtype groups and is not another independent cohort.

Behavior summaries read `participant_content.csv` with `subject_id,content_id,stratify_label,measure,target_count,denominator_count`, not previously aggregated outputs. Counts must be nonnegative integers, with target no greater than denominator; an optional `proportion` must agree with the counts. Supply one cohort’s threshold analysis per command. Optional `line_availability` averages contents with directional events. ADHD behavior uses shared merged-model thresholds; subtype removal uses each model’s own training thresholds.

Performance analysis requires each model’s `fold_0` through `fold_4`, each containing `test_predictions.csv` (also accepted under `by_loss/`). Each participant must appear in exactly one test fold. Metrics include AUROC, balanced accuracy, sensitivity, specificity, F1, Brier score and log loss. Default conditional intervals use 10,000 participant bootstrap draws stratified by fold and class, without retraining. Models share draws for paired AUROC differences. Intervals exclude retraining variability and have no multiplicity correction. Pooled reference-model predictions also yield five fixed calibration bins, without recalibration or plotting.

Performance summaries read `fold_metrics.csv` with `model,fold,auroc,balanced_accuracy,sensitivity,specificity,f1`, requiring exactly folds 0–4 per model and an explicit `TASK=PATH`. Outputs give means and sample SD, not new confidence intervals. Baseline and neural input-model lists must be disjoint. Every listed baseline must exist in that task; run different candidate lists separately.

## Checkpoint files and workflow

Dyslexia/ASD weights use `checkpoints/<dataset>/<condition>/fold_<n>/`; ADHD uses `checkpoints/adhd/<task>/<condition>/fold_<n>/`. Keep each fold’s files together. Input conditions share the same task splits.

ADHD subtype material provenance records filenames, image SHA256 hashes, content/page identifiers and line geometry. Original machine-specific image paths are not required.

| File | Purpose |
|---|---|
| `best_loss.pt` | Published model weights and settings |
| `normalization.json` | Normalization fitted on that fold’s training data |
| `legacy_compatibility.json` | Checkpoint, data-fingerprint and source verification |
| `input_spec.json` | Representation, content and coordinate requirements for supplied data |
| `train_thresholds.csv` | Event thresholds for the 20 full multimodal reading-model folds |
| Parent-level `splits.json` | Original training/validation/test roles for five folds |

```mermaid
flowchart LR
    raw[Raw data] --> prep[Preprocessing]
    prep --> inputs[Manifest and tensors]
    inputs --> train[Training or published-weight inference]
    train --> predictions[Predictions]
    predictions --> analysis[Performance or reading XAI]
    inputs --> analysis
    raw --> analysis
    analysis --> summary[CSV summaries]
```

## Options

Use each command’s `--help` for its complete options:

| Command |
|---|
| `python preprocess.py --help` |
| `python train.py splits --help` |
| `python train.py train --help` |
| `python -m checkpointing.export_test_predictions --help` |
| `python explain.py ig --help` |
| `python explain.py removal --help` |
| `python explain.py overlay --help` |
| `python -m modeling.train_baselines --help` |
| `python -m analysis.report --help` |
| `python -m analysis.behavior --help` |
| `python -m reporting.summarize_ig --help` |
| `python -m reporting.removal --help` |
| `python -m reporting.performance --help` |
| `python -m reporting.behavior --help` |

Published checkpoints have fold-specific compatibility records for environments and tolerances. Selected real-data workflows have been checked, but complete five-fold retraining and study-scale XAI have not all been rerun. Running the synthetic examples successfully does not establish reproduction of published performance.
