# Penalty-kick prediction (CS-GY 6643 Project 3 Q4): handoff of the best setup

> Written in November 2026 to hand the pipeline to a teammate. It describes a folder that also held `cache/` and `weights/`, which are too large for this repository. The later best public score is 0.77611 (see the main README).

Best submission: `reference/sub_ens_role3.csv`, **CV 0.7504** (source-grouped 5-fold x 3 seeds), **Kaggle LB 0.77222**.
Score = 0.7 x kick-direction accuracy + 0.3 x keeper-direction accuracy (goal outcome is not scored; we predict "goal").

## Quick start (Mac)
1. Unzip. Keep the folder structure as it is.
2. Activate your Python environment and open `reproduce_baseline.ipynb` from this folder (Jupyter / VS Code).
3. In the first cell set `DATA_DIR` to your data folder: the one with `public/`, `private/`, `public_ground_truth.csv`,
   `private_metadata.csv`, `public_position_clicks.csv` and `submission_template.csv`. That is the only path to set: the notebook
   writes `config.json`, and every script reads it through `src/paths.py`.
4. Run all cells. Section 2 checks your packages and files; section 5 rebuilds the models (fast mode, about 15-30 min);
   section 6 should print `REPLICATED` (CV about 0.7504, `out/sub_ens.csv` equal or within a few rows of the reference).

Packages: numpy >= 2, pandas, scikit-learn, lightgbm, opencv-python, tqdm (fast mode). Full mode also needs torch, ultralytics,
rtmlib, onnxruntime. Exact versions of the run that produced the reference are in `src/cluster_versions.json`; section 2 prints
them next to yours. If lightgbm fails to train on the Mac: `brew install libomp`.

## Folder map
| path | what |
|---|---|
| `reproduce_baseline.ipynb` | reproduce + experiment |
| `src/` | all project scripts (cluster versions; `detect_all.py` and `roledet.py` patched to use MPS/CPU on a Mac) |
| `src/pk_experiment.py` | helpers to build a new member and judge it with the fixed rule |
| `weights/yolo11x.pt` | stock YOLO11x (Ultralytics, COCO) used for person + ball detection |
| `cache/yolo_runs/fold{0,1,2}/weights/best.pt` | **our** fine-tuned kicker/keeper detectors (YOLO11l, 3 source-folds). Training took several GPU-hours on A100s; no need to redo |
| `cache/yolo_roles/folds.csv`, `index.csv` | which source-fold each public clip belongs to; label index used by the tracking check |
| `cache/dets/` | YOLO11x people + ball, every frame of the last 1 s |
| `cache/roledet/` | fine-tuned detector on every frame + box optical flow + camera homographies |
| `cache/calib/` | pitch calibration (NBJW, SoccerNet) at 6 frames per clip |
| `cache/role3/`, `cache/role_tracks.csv`, `role_summary.csv`, `geometry.csv` | chosen kicker + keeper and their tracks (what everything downstream reads) |
| `cache/roles_v1/` | the previous picker's files (role3 uses its anchor frame and falls back to it for 4 clips) |
| `cache/pose/`, `cache/pose_hq/` | whole-body pose (133 keypoints) of kicker and keeper at 13 steps, -0.6 ... 0 s |
| `cache/feats_*.pkl`, `cache/oof_*.pkl` | feature tables and out-of-fold predictions |
| `cache/members/` | every model we built on the current roles, as OOF + private probabilities (for blending experiments) |
| `cache/runup_dets/` | person detections every 0.1 s over the last 3 s (old run-up experiment) |
| `reference/` | the best submission, the previous best (old roles, LB 0.75527) and the experiment summaries |

## Pipeline (what produces the best submission)
| step | script | pretrained model (Rule 3) |
|---|---|---|
| people + ball in the last 1 s | `detect_all.py` | YOLO11x, Ultralytics, COCO |
| kicker/keeper on every frame, optical flow, camera motion | `roledet.py` | YOLO11l fine-tuned by us on the public clicks (from COCO weights); Lucas-Kanade flow + RANSAC homography (OpenCV) |
| choose kicker + keeper, track over the whole clip | `role3.py` | uses NBJW pitch calibration (HRNet keypoint + line models, SoccerNet) |
| pose, 13 steps | `pose_extract.py` | RTMW-dw-x-l 256x192 via rtmlib (COCO-WholeBody) |
| sharper pose on the last 4 steps + flip TTA | `pose_hq.py` | RTMW-x 384x288 via rtmlib |
| features + LightGBM (v1, v1hq, v2 x5 bags, v2hq x5 bags) | `train_pose*.py` | - |
| equal average of the 4 | `ensemble.py` | - |

How the roles are chosen (`role3.py`): the 3 detector folds' boxes are fused per frame. The kicker/keeper pair maximises
log(kicker score) + log(keeper score) + a soft pitch-position term (keeper near the goal line, kicker near the spot; weight chosen
on clicked public clips with held-out detectors). Both are tracked forwards/backwards through the whole clip by predicting each box
with its optical flow (or the camera homography). Ambiguous frames are left as gaps; gaps with a detection on both sides are interpolated.
Public clips always use the detector fold that never saw their source, so CV numbers are honest about role errors.

## Results history
| version | CV | LB |
|---|---|---|
| foot rule (kick to the side of the preferred foot) | 0.5205 | - |
| 4-model pose ensemble, old picker (LightGBM classifier on stock YOLO boxes; clicks used where available) | 0.7390 | 0.75527 |
| same ensemble on the new roles (fine-tuned detector + role3 tracking) | **0.7504** | **0.77222** |

Role detection, measured on held-out sources: both roles right at the click frame 0.963, over the last second 0.987, in the run-up 0.993
(old picker: 0.915). The new roles changed the kicker in 5.9% and the keeper in 5.1% of private clips. On the 104 public clips whose roles
changed, the ensemble score rose from 0.577 to 0.667.

## Tried and rejected on the current roles (keep this in mind before redoing them)
Rule for every decision (fixed before looking): an equal-weight candidate replaces C4 only with mean gain >= +0.003 over 3 seeds,
a gain in every seed, and nested CV above C4.

| idea | alone | added to C4 (mean gain, per seed) |
|---|---|---|
| pitch-plane features in metres (`pitch.py`) | 0.646 | +0.0015 (+.003 +.003 -.001) |
| ball position vs feet (`extras.py`) | kick 0.552 | +0.0017 (+.004 +.004 -.003) |
| 5 LightGBM/HGB diversity models (`overnight.py div`) | best 0.749 | +0.0031 (+.005 +.008 -.004) |
| GRU / 1D-CNN on keypoint sequences (`seq.py`) | 0.71 | +0.0027 (-.000 +.006 +.003) |
| run-up, every 0.1 s, median camera shift (`extras.py`) | kick 0.468 | -0.0005 |
| run-up over the whole clip, homography camera compensation, every frame (TA suggestion; `runup2.py`) | kick 0.481 (majority 0.43) | +0.0006; with GRU -0.0009 |
| RAFT optical flow on crops (old roles, `overnight.py flow`) | kick 0.486 | - |
All candidates together, nested CV: +0.0017 (one seed negative), so the decision stayed C4.
Reading: everything built on information the pose already captures is redundant; the run-up carries no kick-direction information.

## How to continue
- New idea -> features as a DataFrame indexed by clip (in the mirrored frame: keeper to the right of the kicker) -> `px.build_member`
  -> `px.evaluate` with a candidate list written beforehand (see notebook section 7).
- Untested on the new roles: appearance of the kicker/keeper crops (TA tip: give a video model only the two players). `crops.py`
  must first be rerun on the new tracks; `finetune_mvit.py` (MViTv2-S, Kinetics-400) is the earlier attempt on old crops.
- Competition rules we follow: no manual labelling of private clips; no searching for the original broadcasts; each private prediction
  uses only that clip's video and its metadata row; every pretrained model is named; the final notebook must reproduce the submission.

## Troubleshooting
- `OMP: Error #15` on a Mac: the notebook sets `KMP_DUPLICATE_LIB_OK=TRUE`; when running scripts from a terminal, export it yourself.
- Worker crash mentioning fork on macOS (role3): the notebook sets `OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES`.
- rtmlib downloads its ONNX pose models on first use (full mode only), so the first pose run needs internet.
- Running a script from a terminal instead of the notebook: `cd src && PK_DATA=/path/to/data python script.py`.
