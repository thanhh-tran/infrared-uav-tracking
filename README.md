# Infrared UAV Detection and Tracking

A compact research implementation for detecting and tracking a single small UAV
in thermal infrared video. The project combines a YOLOv12-S detector with
BoT-SORT or TrackTrack and explores two detector extensions: infrared-specific
augmentation and a parallel anomaly-aware objectness head.

This repository was developed as a course/research project from the public
[Dist-Tracker](https://github.com/earth-insights/Dist-Tracker) codebase. It is
not an official implementation of Dist-Tracker, AA-YOLO, BoT-SORT, or
TrackTrack.

## Motivation

Infrared UAV tracking is difficult because the target is often only a few
pixels wide, has weak appearance cues, may share its temperature with the
background, and frequently disappears behind clutter. A detector can recover
from long target absence, while a tracker can suppress isolated false positives
and maintain temporal continuity. This project studies both parts with a small,
reproducible set of variants rather than a large collection of heuristics.

## Method

### Detector variants

| Detector | Description |
|---|---|
| **Baseline** | One-class YOLOv12-S with P3/P4/P5 detection heads, CIoU box loss, BCE classification loss, and DFL. |
| **IR** | Baseline trained with sinusoidal IR augmentation at probability `0.1`. The transform preserves the image shape and supports both bright and dark targets. |
| **AA** | YOLOv12 detector trained with the same IR augmentation and an additional anomaly-aware objectness branch at P3/P4/P5. The original classification and box branches are retained. |

For the AA detector, Task-Aligned Assignment uses the class branch so that a
randomly initialized AA head cannot collapse assignment at the beginning of
training. At inference, the final confidence is

```text
p = sigmoid(class_logit) * p_AA
```

The AA statistical test is evaluated in FP32 under mixed precision. There is no
duplicate sigmoid. Training uses `box:cls:AA:DFL = 7.5:0.5:0.5:1.5`.

### Tracking variants

| Public variant | Detector | Tracker | Detection floor |
|---|---|---|---:|
| `baseline_botsort` | Baseline | BoT-SORT | `0.01` |
| `ir_botsort` | IR | BoT-SORT | `0.01` |
| `ir_tracktrack` | IR | TrackTrack | `0.01` |
| `aa_botsort` | AA | BoT-SORT | `0.001` |
| `aa_tracktrack` | AA | TrackTrack | `0.001` |

Both trackers run without ReID and use sparse-optical-flow GMC. TrackTrack is a
minimal port with NSA-Kalman filtering, HMIoU/confidence/corner-angle
association, iterative matching, Track-Aware Initialization, and loose-NMS
recovery. The final output policy emits at most one UAV box per frame and
applies `min_box_area=10` only at output selection; it does not remove internal
tracks or alter association.

## Results on Anti-UAV410

The detector was trained on YOLO-formatted Anti-UAV410 frames sampled with
temporal stride 5. Detection and tracking results below use the full-frame-rate
120-video Anti-UAV410 test subset. These are project results, not numbers
reported by the original papers.

### Detection

| Detector | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Baseline | **0.9554** | 0.8094 | 0.8690 | 0.4736 |
| IR | 0.9523 | 0.8067 | 0.8779 | 0.4772 |
| AA | 0.9527 | **0.8131** | **0.8840** | **0.4894** |

### Confidence-score analysis

The table below analyzes every prediction retained at the validation floor
`conf=0.001`. A prediction is counted as a true positive only when it is part of
the one-to-one, class-aware Ultralytics matching at IoU >= 0.50; all remaining
predictions are counted as false positives. The deployed AA confidence is the
product `p_cls * p_AA`.

Here, **predictions** means the total number of boxes remaining over the entire
test set after confidence filtering at `0.001` and NMS (subject also to the
validator's per-image `max_det` limit). It is not the number of raw YOLO anchor
outputs, frames, or unique targets. Therefore, the AA total of 146,219 is
exactly `107,856 TP + 38,363 FP`. For comparison, IR retains
`115,970 TP + 715,157 FP = 831,127` boxes under the same validation protocol.
The much smaller AA total is primarily caused by the product score pushing a
large number of weak candidates below `0.001` before they enter the reported
statistics.

| Score | Predictions | TP@0.50 | FP@0.50 | TP confidence (mean / median) | FP confidence (mean / median) |
|---|---:|---:|---:|---:|---:|
| IR class score | 831,127 | **115,970** | 715,157 | **0.6681 / 0.7550** | 0.0119 / 0.0021 |
| AA product (`p_cls * p_AA`) | **146,219** | 107,856 | **38,363** | 0.6075 / 0.6332 | 0.0924 / 0.0128 |
| AA anomaly score only (`p_AA`, ablation) | 372,433 | 111,703 | 260,730 | 0.8657 / 1.0000 | 0.0400 / 0.0034 |

![TP retention and FP suppression versus confidence threshold](pretrained/validation/confidence_product/confidence_threshold_analysis.svg)

Changes from IR to AA:

- Total predictions decrease by **82.4%**.
- False positives decrease by **94.6%**.
- True positives decrease by **7.0%**.
- The number of lost true positives is **8,114**.
- Median TP confidence decreases from **0.755 to 0.633**.
- Median confidence among the remaining false positives increases from
  **0.0021 to 0.0128**.

#### Interpretation

AA behaves like a strong prediction filter:

- It removes most low-confidence background predictions.
- It retains approximately 93% of the true positives produced by IR.
- Its median TP confidence is lower, but this alone does not describe the
  low-confidence tail that controls tracker thresholds.

The cumulative threshold analysis gives a more useful operational picture:

| Threshold | IR TP retained | AA TP retained | IR FP remaining | AA FP remaining |
|---:|---:|---:|---:|---:|
| 0.01 | 96.08% | **98.74%** | 90,188 | **20,890** |
| 0.05 | 93.24% | **97.44%** | 25,621 | **10,862** |
| 0.10 | 91.88% | **96.73%** | 15,528 | **7,634** |
| 0.20 | 90.27% | **95.96%** | 9,271 | **5,405** |
| 0.25 | 89.67% | **95.56%** | 7,647 | **4,877** |

At all tested tracker thresholds from 0.01 to 0.25, AA retains a larger
fraction of its initial true positives and leaves fewer false positives than
IR. Consequently, AA's lower TP median does **not** by itself explain its
tracking misses. A median summarizes the center of a distribution, whereas
tracker initiation depends on the mass below a particular threshold and on
when detections occur in each video. The remaining tracking gap must therefore
also involve temporal factors such as detection gaps, track initialization,
association, and the final one-box output policy. AA achieves better mAP
because its overall ranking and localization are better, but detector AP and
tracking miss rate still do not necessarily improve together.

The official SA rule has four frame outcomes: visible with a box receives its
IoU, visible without a box receives zero, invisible without a box receives one,
and invisible with a box receives zero. The first and third outcomes contribute
positive points; the other two explain lost opportunities. We recomputed all
four categories from the original per-frame predictions and annotations for
the measured AA threshold runs and both final tracker comparisons. The
reconstructed per-video SA and miss counts match the original AOA reports.

![AA BoT-SORT threshold trade-off](pretrained/validation/sa_decomposition/aa_threshold_tradeoff.png)

The AA BoT-SORT threshold sequence (high/low/new) was
`0.25/0.10/0.25` → `0.10/0.005/0.10` → `0.005/0.001/0.005`.
Across those measured configurations, visible misses fell
**11,458 → 8,928 → 7,010**, while false alarms in invisible frames rose
**1,067 → 1,108 → 1,194** and mean IoU conditional on a visible output fell
**0.7154 → 0.7036 → 0.6945**. The additional recovered frames still raised
SA **0.6611 → 0.6641 → 0.6651** and AOA **0.6165 → 0.6243 → 0.6303**.
The dashed IR BoT-SORT reference uses `0.25/0.10/0.25`; its 8,355 misses,
SA 0.6708, and AOA 0.6355 show that fewer misses do not necessarily imply
better overlap accuracy. These experiments changed three tracker thresholds
together, so they cannot isolate the effect of any single threshold.

In BoT-SORT, `low` is the minimum confidence considered for association,
`high` enters the first association stage, and `new` permits unmatched
detections to start a track. AA's product confidence `p_cls * p_AA` makes
weak UAV detections easier to discard at the IR thresholds. Lowering all three
AA thresholds lets more of them maintain or start tracks, reducing misses;
it also admits weaker boxes and more false alarms. The net effect favors the
low AA setting on AOA, even though its conditional IoU falls. The histogram
above is detector-level evidence for testing lower thresholds; the measured
tracker AOA is what selects the final setting.

![Four SA frame outcomes and conditional IoU](pretrained/validation/sa_decomposition/sa_four_outcomes.png)

| Tracker | Model | Visible with box | Visible miss | Invisible empty | Invisible false alarm | Mean IoU given visible box | SA |
|---|---|---:|---:|---:|---:|---:|---:|
| BoT-SORT | IR | 118,673 | 8,355 | 1,575 | 1,047 | 0.7026 | 0.6708 |
| BoT-SORT | AA | 120,018 | 7,010 | 1,428 | 1,194 | 0.6945 | 0.6651 |
| TrackTrack | IR | 122,525 | 4,503 | 961 | 1,661 | 0.6913 | 0.6756 |
| TrackTrack | AA | 123,288 | 3,740 | 1,008 | 1,614 | 0.6835 | 0.6690 |

The main reason IR has higher SA is now measured rather than inferred: among
visible frames where a box is emitted, IR has higher mean IoU on both trackers.
AA recovers more visible frames, but those additional outputs and other output
differences lower its overall visible-IoU contribution by 0.0040 on BoT-SORT
and 0.0067 on TrackTrack. BoT-SORT AA also gets 147 fewer correct invisible
frames, reducing its SA by another 0.0017. TrackTrack's invisible contribution
is effectively tied. AA therefore has a lower miss rate but lower SA on both
trackers; its miss advantage does not fully offset the SA deficit in AOA.

The detector-level confidence figure above explains why threshold choice is
worth testing: at the common validation floor of `0.001`, the AA product score
retains far fewer boxes and 8,114 fewer IoU-matched TPs than IR, despite AA's
better AP ranking. It cannot alone predict tracker behavior: its TP/FP
histograms contain no temporal association or one-box output policy, and the
stored 0.01-wide bins cannot resolve the `0.005` operating point. The tracker
figure supplies the direct empirical evidence for choosing AA's lower
thresholds. It does not establish that the confidence product alone caused
every tracking miss or localization difference.

The 8,114 fewer AA TP at the common `0.001` floor cannot be attributed solely
to thresholding from these aggregated files: a candidate may fall below the
floor, be removed by NMS, or fail the IoU-based one-to-one match.

Using `p_AA` alone recovers only 3,847 true positives compared with the product
score, but introduces 222,367 additional false positives. Its TP median also
saturates at 1.0, indicating poor calibration as a standalone detection
confidence. It is consequently retained only as an ablation; `p_cls * p_AA`
is the final AA score used by this project.

The original probability-density plot is retained as a supplementary artifact.
Those density curves are normalized independently for TP and FP, so their
vertical heights describe distribution shape rather than absolute detection
counts. In particular, within the first confidence
bin `[0.00, 0.01)`, IR has 624,969 false positives and AA has only 17,473, even
though both curves are independently rescaled to integrate to one. The plotted
density is 87.4 for IR and 45.5 for AA because this bin contains 87.4% of all
IR false positives but 45.5% of all AA false positives. Thus, the lower AA
curve near zero does **not** imply a larger absolute FP count. It means that AA
has far fewer false positives overall, while its smaller residual FP population
is relatively less concentrated at scores extremely close to zero. This is
also why the median confidence of the remaining AA false positives is higher
despite their count being much lower. Absolute comparisons must use the table
or the `tp_count` and `fp_count` columns in the CSV. Full CSV/JSON statistics,
PR/F1/P/R curves, confusion matrices, and the `p_AA`-only ablation are available under
[`pretrained/validation/`](pretrained/validation/).

### Tracking

AOA is the official Anti-UAV CVPR 2025 Track-2 metric, computed per video and
then macro-averaged.

| Variant | AOA | SA | Mean miss rate |
|---|---:|---:|---:|
| `baseline_botsort` | 0.6280 | 0.6639 | 0.0534 |
| `ir_botsort` | 0.6355 | 0.6708 | 0.0563 |
| `ir_tracktrack` | **0.6517** | **0.6756** | 0.0294 |
| `aa_botsort` | 0.6303 | 0.6651 | 0.0492 |
| `aa_tracktrack` | 0.6454 | 0.6690 | **0.0251** |

## Checkpoints

The five tracking variants use three detector checkpoints:

| Checkpoint | Used by | Download |
|---|---|---|
| `baseline.pt` | `baseline_botsort` | [Download](https://github.com/thanhh-tran/infrared-uav-tracking/releases/latest/download/baseline.pt) |
| `ir.pt` | `ir_botsort`, `ir_tracktrack` | [Download](https://github.com/thanhh-tran/infrared-uav-tracking/releases/latest/download/ir.pt) |
| `aa.pt` | `aa_botsort`, `aa_tracktrack` | [Download](https://github.com/thanhh-tran/infrared-uav-tracking/releases/latest/download/aa.pt) |

Download all three into `pretrained/`:

```bash
mkdir -p pretrained

base=https://github.com/thanhh-tran/infrared-uav-tracking/releases/latest/download
curl -L "$base/baseline.pt" -o pretrained/baseline.pt
curl -L "$base/ir.pt"       -o pretrained/ir.pt
curl -L "$base/aa.pt"       -o pretrained/aa.pt
```

## Data

Training and reported evaluation use
[Anti-UAV410](https://github.com/HwangBo94/Anti-UAV410). The unlabeled CVPR
2025 challenge test sets are available from the
[official 4th Anti-UAV release](https://zenodo.org/records/15103888) and are
used only for inference/visualization.

The detector expects standard one-class YOLO labels:

```text
class_id x_center y_center width height
```

All coordinates are normalized to `[0, 1]`, and the UAV class is `0`. A minimal
dataset YAML is:

```yaml
path: /absolute/path/to/anti_uav410_yolo
train: images/train
val: images/val
test: images/test
names:
  0: UAV
```

Keep train/validation/test separation at video level. Do not randomly split
individual frames, as that leaks nearly identical neighboring frames across
splits.

## Installation

Python 3.10–3.12 is recommended. Install a PyTorch build compatible with the
local CUDA driver first, then install the remaining dependencies:

```bash
git clone https://github.com/thanhh-tran/infrared-uav-tracking.git
cd infrared-uav-tracking

python -m venv .venv
source .venv/bin/activate

# Select the correct CUDA command at https://pytorch.org/get-started/locally/
pip install torch torchvision
pip install -r requirements-disttracker.txt
```

The vendored Ultralytics source in this repository is used directly; installing
another `ultralytics` package is not required.

## Inference

The portable wrapper accepts one video, one directory of frames, or a root
whose immediate subdirectories are videos:

```bash
# Baseline + BoT-SORT
bash scripts/infer_variant.sh \
  baseline_botsort pretrained/baseline.pt /path/to/video.mp4

# IR + TrackTrack
bash scripts/infer_variant.sh \
  ir_tracktrack pretrained/ir.pt /path/to/frame_directory

# AA + TrackTrack
bash scripts/infer_variant.sh \
  aa_tracktrack pretrained/aa.pt /path/to/test_root
```

Outputs are written under `runs/inference/<variant>/` and include a rendered
MP4 plus one compact `predictions.jsonl` file per video. Runtime settings are
overridable without editing the script:

```bash
DEVICE=0 IMGSZ=1280 FPS=25 \
  bash scripts/infer_variant.sh ir_botsort pretrained/ir.pt /path/to/frames
```

The Python entrypoint can also be called directly:

```bash
python infer.py \
  --weights pretrained/ir.pt \
  --source /path/to/frames \
  --tracker ultralytics/cfg/trackers/botsort_uav.yaml \
  --imgsz 1280 --conf 0.01 --device 0 \
  --save-video --compact-labels --fps 25
```

## Training

### Baseline and IR detector

```bash
# Continue/fine-tune a standard YOLOv12-UAV checkpoint without IR augmentation
DEVICE=0 BATCH=16 EPOCHS=10 \
  bash scripts/train_detector.sh \
  baseline /path/to/data.yaml /path/to/initial_detector.pt baseline

# IR augmentation probability defaults to 0.1 in IR mode
DEVICE=0 BATCH=16 EPOCHS=10 IR_SINE_P=0.1 \
  bash scripts/train_detector.sh \
  ir /path/to/data.yaml /path/to/initial_detector.pt ir
```

### AA detector

AA training has two phases. Phase 1 uses base LR `1e-6` and AA-head LR `1e-3`.
Phase 2 loads the phase-1 best weights into a fresh optimizer and fine-tunes all
parameters at LR `1e-4`.

```bash
DEVICE=0 BATCH=16 \
  bash scripts/train_aa.sh \
  /path/to/data.yaml pretrained/ir.pt
```

Use `WANDB_OFFLINE=1` to enable offline Weights & Biases logging. The scripts
disable multi-scale training and use input size 1280 by default.

## Validation

```bash
SPLIT=test DEVICE=0 BATCH=16 \
  bash scripts/validate_detector.sh \
  pretrained/ir.pt /path/to/data.yaml ir
```

This writes JSON and CSV summaries below `runs/validation/ir/`. For one-pass
video-attribute evaluation, use `validate_attributes.py` with an attribute
manifest:

```bash
python validate_attributes.py \
  --weights pretrained/ir.pt \
  --data /path/to/data.yaml \
  --attribute-manifest /path/to/attribute_manifest.json \
  --output runs/validation/ir/attribute_metrics.json \
  --imgsz 1280 --device 0
```

## Repository layout

```text
.
├── train.py                       # detector/AA training entrypoint
├── validate.py                    # standard detector validation
├── validate_attributes.py         # one-pass attribute validation
├── infer.py                       # detector + tracker + rendering
├── scripts/                       # portable Bash entrypoints
└── ultralytics/
    ├── cfg/models/12/             # YOLOv12-UAV and AA model definitions
    ├── cfg/trackers/              # BoT-SORT and TrackTrack configs
    └── trackers/                  # tracker implementations
```

Datasets, checkpoints, experiment runs, logs, Slurm scripts, and local virtual
environments are intentionally excluded from Git.

## Notes and limitations

- ReID is disabled in all supplied tracker configurations.
- Challenge Track 1/2 test labels are not public; those sets can be used for
  inference and rendering but not local metric computation.
- The reported results depend on the prepared Anti-UAV410 split and should not
  be interpreted as official challenge submissions.
- See [`IMPLEMENTATION.md`](IMPLEMENTATION.md) for lower-level implementation
  notes and design decisions.

## Citation

If this repository is useful, please cite the original Dist-Tracker paper:

```bibtex
@inproceedings{wang2025dist,
  title     = {Dist-Tracker: A Small Object-aware Detector and Tracker for UAV Tracking},
  author    = {Wang, Wenzhen and Fu, Jing and Song, Jiayi and Li, Kaiyu and
               Qiao, Hui and Liu, Jiang and Sun, Hao and Cao, Xiangyong},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and
               Pattern Recognition Workshops},
  pages     = {6601--6609},
  year      = {2025}
}
```

## Acknowledgements

This project builds on Dist-Tracker, Ultralytics YOLO, BoT-SORT, TrackTrack,
Anti-UAV410, and the 4th Anti-UAV Challenge.
