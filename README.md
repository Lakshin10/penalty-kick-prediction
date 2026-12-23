# Predicting a penalty kick before the ball is struck

Given a short broadcast clip that ends just before the foot meets the ball, predict which way the kick goes and which way the goalkeeper moves. Built for a CS-GY 6643 (Computer Vision, NYU, Fall 2026) Kaggle competition.

**Public leaderboard: 0.77611** (course baseline: 0.52277) · Team CodeDINOs: Achint Kiran and Lakshin Nagpal · [Project page with demo](https://lakshin10.github.io/projects/penalty/) · [What I learned from the top solution](docs/LESSONS_FROM_THE_WINNER.md)

## The problem

There are 1,300 labelled clips and 900 to predict. Players are small, the camera moves, and the ball has not left the spot, so the signal has to come from the body. The score is 70% kick direction and 30% goalkeeper direction.

## Approach

1. **Find people.** YOLO11x on the last second of each clip.
2. **Find the right two people.** A YOLO11l detector fine-tuned on the provided player clicks, combined with pitch calibration, picks the kicker and goalkeeper. Optical flow tracks them.
3. **Read the body.** 133 pose keypoints at 13 moments over the last 0.6 s, mirrored so that every kick faces the same way.
4. **Predict.** An equal average of four LightGBM models on pose, joint angles, motion and metadata.

All validation folds are grouped by source video, so clips from one shootout never appear on both sides.

## Results

| Version | Weighted CV | Public score |
|---|---|---|
| First player picker | 0.7390 | 0.75527 |
| Rebuilt player detection and tracking | 0.7504 | 0.77222 |
| Same pipeline reproduced on a Mac | 0.7535 | **0.77611** |

The biggest gain came from identifying the right two players, not from a new model.

Role detection on sources the detector never saw went from 91.5% to 96.3% at the click frame. On the 104 labelled clips whose players changed, the ensemble score rose from 0.577 to 0.667.

## Experiments that did not help

We fixed the rule before looking at results: an idea is adopted only if it gains at least +0.003 on average and improves on every split seed. None passed.

| Idea | Mean gain |
|---|---|
| Five extra gradient-boosting models | +0.0031, but one seed was negative |
| GRU and 1-D CNN on the pose sequence | +0.0027 |
| Ball position relative to the feet | +0.0017 |
| Pitch-plane features in metres | +0.0015 |
| Explicit shoulder-hip alignment angles | +0.0013 |
| Run-up over the whole clip | +0.0006 |
| V-JEPA 2 video features | +0.0005 |
| Separate middle-kick classifier | −0.0004 |
| DINOv2 image features | −0.0005 |
| MViTv2 video features (one fold only) | −0.0049 |

The run-up alone predicts the kick 48% of the time, against 43% for always guessing the most common side. Most of the signal is in the last 0.6 seconds.

![Gains of four rejected extensions](docs/figures/extension_gains.png)

## My part

I built the baseline pipeline: detection, role finding and tracking, pose features, the LightGBM ensemble and the cluster experiments, including the V-JEPA 2 runs there. Achint reproduced it on macOS, which gave our best public score, and ran the later body-alignment, DINOv2 and V-JEPA 2 experiments.

## Repository

| Path | Contents |
|---|---|
| `src/` | Pipeline and experiment scripts |
| `reproduce_baseline.ipynb` | Rebuilds the four-model ensemble from cached features |
| `notebooks/experiments_log.ipynb` | Development log of the Mac experiments. It is a record, not a run-all notebook |
| `reference/` | Our earlier predictions and experiment summaries |
| `docs/PIPELINE_DETAILS.md` | Each stage, every rejected idea with its numbers, and troubleshooting |

## Running it

The competition clips, cached features and weights are not included, so the notebook will not run from a fresh clone alone. You need the competition data in `data/`, plus either our `cache/` and `weights/` folders or a full recompute from the videos. The [pipeline notes](docs/PIPELINE_DETAILS.md) explain both.

## Credits

Ultralytics YOLO11, RTMW pose models through rtmlib, NBJW pitch calibration (SoccerNet), DINOv2 and V-JEPA 2. AI assistants helped with code, debugging, experiment design and drafting the write-up.
