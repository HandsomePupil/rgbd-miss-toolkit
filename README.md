# RGB-D Miss Toolkit

Train and evaluate your own RGB-D or RGB-X tracker on **DepthTrack_Miss v5** and **RGBD1K_Miss v5**. Both benchmarks use depth as the second sensor and provide both sensors for initialization. The toolkit runs in your tracker’s Python environment. [中文指南](README.zh-CN.md)

If you already have weights, go from [Setup](#1-setup) to [Test](#4-test). To train with missing inputs, see [Train](#3-train).

## 1. Setup

### Install in your tracker environment

Clone or extract the toolkit, then set the two paths and the name of your existing Conda environment before running this block in Bash.

```bash
TRACKER_DIR="/srv/projects/your-tracker"       # Root of your tracker project
TOOLKIT_DIR="/srv/tools/rgbd-miss-toolkit"    # Extracted directory containing setup.sh
TRACKER_ENV="your-tracker-env"                # Existing Python 3.10+ environment from conda env list

conda activate "$TRACKER_ENV" &&
  cd "$TRACKER_DIR" &&
  bash "$TOOLKIT_DIR/setup.sh"
```

Setup checks the two bundled v5 test manifests and creates `paths.local.json` in your tracker project if needed. Run the remaining commands from that project in the same environment.

- **venv** users can replace the `conda activate` line with `source "/path/to/venv/bin/activate" &&`.
- **Offline installation** uses the wheel from the same release. Append `--wheel "/your/downloads/rgbd_miss-0.3.2-py3-none-any.whl"` to the `setup.sh` command.

### Prepare the original data

Download the RGB frames, depth maps and boxes from the dataset authors. Set the test root to the directory that directly contains the sequences. The toolkit applies the v5 masks as it reads the original frames.

| Original data | Value for `--dataset` | Example under the test root | Box file in each sequence | v5 test assignments |
|---|---|---|---|---|
| [DepthTrack](https://github.com/xiaozai/DeT) | `depthtrack` | `pigeon04_wild/` | `groundtruth.txt` | [Sequences and conditions](rgbd_miss/data/DepthTrack_Miss_v5/assignment.csv) |
| [RGBD1K](https://github.com/xuefeng-zhu5/RGBD1K) | `rgbd1k` | `cart1/` | `groundtruth_rect.txt` | [Sequences and conditions](rgbd_miss/data/RGBD1K_Miss_v5/assignment.csv) |

Both datasets store the first frame of each sequence as `color/00000001.jpg` and `depth/00000001.png`.

Your adapter receives encoded JPEG bytes in `frame.rgb`, depth PNG bytes in `frame.x`, and `None` for a hidden sensor. Decode only the available inputs. If your model needs two tensors, use the visible frame size for the placeholder and carry `frame.availability` through normalization, fusion and template updates.

## 2. How the two benchmarks work

**Five temporal patterns and three missing rates (30%, 60%, 90%) give 15 conditions.** Each frame keeps its original index and box. The `(RGB, Depth)` mask is `(1,1)` when both sensors are available, `(1,0)` for RGB only and `(0,1)` for depth only.

**Frame 1 is complete and supplies the task’s initial box.** Missingness is sampled over frames 2–T. For `L = T − 1` prediction frames, the budget is `n = floor(rate_percent × L / 100)`. The manifest stores the initial `[1,1]` explicitly, and readers reject an inconsistent initial state.

![Five v5 examples each contain one complete initialization frame and 20 prediction frames. Exactly 12 prediction frames lose one sensor at 60%. Minus D marks missing depth, minus R marks missing RGB, and brackets show the structured interval.](docs/figures/missing-patterns.png)

**Random** chooses frames and hides one sensor at random on each. **Continuous** hides the same sensor throughout one interval. **Alternating** switches the hidden sensor across up to four nearly equal blocks in one interval. **Continuous + random** and **alternating + random** use half the missing frames (rounded down) for their interval and scatter the rest outside it.

![A 3,001-frame v5 sequence has one complete initialization frame and 3,000 prediction frames. Prediction-frame missing counts are 900, 1,800 and 2,700 at 30%, 60% and 90%. Complete prediction-frame counts are 2,100, 1,200 and 300.](docs/figures/missing-rates.png)

The realized prediction-frame rate is `n/L`. The full-timeline rate `n/T` is reported separately. Both count RGB and depth outages together. Every frame retains at least one sensor. Only the initialization frame is reserved as complete. Frames 2 onward may be complete as part of the sampled pattern.

**Training** samples a condition for each replay. Templates, search frames and memory observations share the same availability for each timestamp. **Testing** fixes the condition and mask for each sequence. v5 keeps the v4 sequence assignments and missing-direction semantics. DepthTrack retains FlexTrack’s sequence groups, while RGBD1K uses length-stratified groups. The numbers of sequences at 30%/60%/90% are 15/15/20 and 17/17/16 respectively. Each benchmark has 50 sequences, giving **200 trajectories** for missing and complete inputs across both benchmarks. [FlexTrack subgroup annotations](https://huggingface.co/datasets/taryya/RGBX-Missing)

Sequences with `T ≤ 1` or a zero missing budget are rejected. Continuous + random needs at least two missing frames, alternating needs at least two, and alternating + random needs at least four. Unsupported training draws consume their sampling opportunity and are skipped. If the recorded native state lacks a sensor at initialization, the input is rejected. Initial paired memory may use the observed sensors and initial box when depth and region validity checks pass.

Toolkit 0.3.2 changes scoring only. The v5 protocol, masks and manifests are byte-for-byte unchanged from 0.3.1. The default seed is **42**. You can score saved 0.3.1 trajectories directly without rerunning your tracker.

The **v4 cold-start test** remains available with its own masks and release files. It samples over all T frames, including initialization, and uses `floor(rate_percent × T / 100)`. Select it explicitly with `--protocol v4` for verification, inference, scoring and export, and report its results separately from v5.

## 3. Train

### 1. Prepare the training data and adapter

For the toolkit training loop, fill in both `datasets.depthtrack` and `datasets.rgbd1k` in `paths.local.json`. Relative paths start in the directory containing the JSON file. [Example configuration](examples/paths.example.json)

| Field | What to provide |
|---|---|
| `train_root` | Training data directory containing the sequences in both lists. Use only annotated RGBD1K frames. |
| `train_list`, `validation_list` | Training and validation lists, one sequence ID per line, with no overlap. Keep `category/sequence` paths for RGBD1K. |
| `test_root` | Test data directory, used to check for overlap with training and validation. Set to `null` if unused. |

In your tracker project, create `my_adapter.py` with a `make_trainer(*, stage, seed, checkpoint)` factory. Its trainer implements `initialize`, `predict`, `loss`, `optimize` and `save`. For a trial run, copy the example as `demo_adapter.py` and use `demo_adapter` as the module name in the train and test commands. [Runnable training and test adapter](examples/causal_training.py)

### 2. Check the splits and train

```bash
CONFIG="./paths.local.json"          # Your completed data configuration
TRAINER="my_adapter:make_trainer"    # Importable Python module:factory for your trainer
WEIGHTS="./runs/mytracker-v1.pt"     # New checkpoint to write
EPOCHS=1                            # Trial epoch count, adjustable
REPLAYS=128                         # Sampling opportunities per epoch, adjustable
SEED=42                            # Random seed

python -m rgbd_miss audit-splits --config "$CONFIG" --inspect-files &&
  python -m rgbd_miss train --config "$CONFIG" --trainer "$TRAINER" \
    --epochs "$EPOCHS" --replays-per-epoch "$REPLAYS" --seed "$SEED" --output "$WEIGHTS"
```

Choose a new `WEIGHTS` filename for each run. To start from existing weights, append `--checkpoint "/path/to/starting-weights"` to `train`.

### Use your own training loop

For each training sample, generate a mask for the whole sequence, then use the original frame indices to load templates and search frames. A frame keeps the same mask whenever it is used. Indices start at zero; `global_index` is the sample number within the epoch. Here, `seq` provides the sequence length, dataset name, sequence ID and two sensor readers.

```python
from rgbd_miss import read_observation, sample_replay

mask = sample_replay(seq.frame_count, dataset=seq.dataset, sequence_id=seq.id,
                     seed=42, epoch=epoch, sample_index=global_index,
                     native=getattr(seq, "native", None))

def load_frame(i):
    return read_observation(i, mask.at([i])[0], seq.read_rgb, seq.read_x)

init_frame = load_frame(0)
templates = [load_frame(i) for i in template_ids]
searches = [load_frame(i) for i in search_ids]
```

This example starts at frame 0. To start later in the same sequence, choose a frame that already has mask `(1,1)` and an initial box. Keep the existing mask for all selected frames. If you define a separate training episode, pass its actual length and native sensor states, and map its local indices to the original frames. Both sensors must be present at its real start.

## 4. Test

### 1. Connect your tracker

To test existing weights, you only need the original test split and a test adapter. In `my_adapter.py`, implement `make_tracker(*, checkpoint)` to load your weights and return a fresh tracker for each sequence. `initialize(frame, init_box)` receives the first frame and initial box. `track(frame)` returns `Prediction(xywh, confidence)` with a box in original image pixels and confidence in [0,1], or `Prediction(None, None)` when the tracker predicts absence. [Adapter example](examples/causal_training.py)

### 2. Run the missing and complete conditions

Set the variables for your tracker and test data. The example runs DepthTrack.

```bash
DATASET="depthtrack"                  # depthtrack or rgbd1k
PROTOCOL="v5"                        # v5 main benchmark, or v4 cold-start test
TEST_ROOT="/data/DepthTrack/test"     # Original test root matching DATASET
TRACKER="my_adapter:make_tracker"     # Importable factory for your tracker
WEIGHTS="./runs/mytracker-v1.pt"      # Existing weights from toolkit training or your own training
RUN_ID="mytracker-v1"                # Identifies this model configuration and these weights
RESULTS="./results/$RUN_ID"          # Trajectory output root. Use a new directory for a new run.

python -m rgbd_miss run --dataset "$DATASET" --protocol "$PROTOCOL" --root "$TEST_ROOT" \
  --tracker "$TRACKER" --checkpoint "$WEIGHTS" --tracker-id "$RUN_ID" \
  --condition both --results "$RESULTS"
```

`both` writes the v5 trajectories to `$RESULTS/v5/DepthTrack_Miss/{missing,complete}/`. To try one sequence first, append `--sequence pigeon04_wild` and use a separate `RESULTS` directory. Use the full 50-sequence run for scoring.

### 3. Score and switch datasets

In the same Bash session, print one score for each condition.

```bash
for CONDITION in missing complete; do
  python -m rgbd_miss score --dataset "$DATASET" --protocol "$PROTOCOL" --root "$TEST_ROOT" \
    --results "$RESULTS" --condition "$CONDITION" --evaluator vot-lt
done
```

For RGBD1K, set `DATASET="rgbd1k"` and `TEST_ROOT` to its original test root, then repeat the run and score blocks. Its v5 trajectories go to `$RESULTS/v5/RGBD1K_Miss/{missing,complete}/`. Use the same `PROTOCOL` for inference and scoring. v4 retains the legacy `$RESULTS/<dataset>/{missing,complete}/` layout.

`--evaluator vot-lt` (default) follows [VOT Toolkit 0.5.3](https://pypi.org/project/vot-toolkit/0.5.3/) (`votrgbd2021`). It samples up to 100 thresholds from the pooled confidences, averages precision and recall across sequences, and reports both at the highest F-score. Missing or zero-area ground-truth boxes count as target absence. The scorer reads the first image header for frame bounds.

Across five trackers on both datasets and both conditions (20 comparisons), precision, recall and F-score each matched VOT Toolkit 0.5.3 within 0.01 percentage points.

Use `--evaluator diagnostic-v1` to reproduce the 0.3.1 scores: 101 fixed thresholds, continuous IoU and unknown status for invalid ground truth. For custom labels, pass `--presence-file FILENAME` to both `run` and `score` (1 present, 0 absent, −1 excluded). The JSON identifies the evaluator and flags custom labels or missing image bounds with `official_parity: false`. For VOT export, see `python -m rgbd_miss export-vot --help`.
