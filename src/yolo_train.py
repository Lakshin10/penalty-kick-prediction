"""Step 2 - fine-tune YOLO11l (COCO-pretrained, Ultralytics) as a 2-class detector (0 = kicker, 1 = keeper) on
cache/yolo_roles, one model per source fold, then test it on that fold's held-out clips (sources it never saw):
is the top-scoring kicker box the clicked kicker, and the top-scoring keeper box the clicked keeper?
  --fold k      train (resumes an interrupted run) + evaluate fold k  -> cache/yolo_runs/fold<k>/weights/best.pt,
                                                                        out/yolo_eval/fold<k>.csv
  --summary     combine the per-fold evaluations
  --quick       1 epoch on 3% of the training images, to test the pipeline"""
import argparse, os, time, multiprocessing
multiprocessing.set_start_method("fork", force=True)   # Python 3.14 defaults to forkserver, which re-runs this script in every dataloader worker
import numpy as np, pandas as pd
from paths import ROOT, CACHE, OUT, WEIGHTS

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--summary", action="store_true")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--model", default="yolo11l.pt")
ap.add_argument("--epochs", type=int, default=35)
ap.add_argument("--imgsz", type=int, default=1280)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--device", default="0")
args = ap.parse_args()
YD, RUNS, EV = CACHE / "yolo_roles", CACHE / "yolo_runs", OUT / "yolo_eval"
EV.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def report(D, title):
    print(f"\n===== {title}: {len(D)} images, {D['clip'].nunique()} clips (sources never seen in training) =====")
    groups = [("click frame (-0.23 s)", D[D["is_anchor"] == 1]),
              ("other last-second frames", D[(D["src"] == "tail") & (D["is_anchor"] == 0)]),
              ("run-up frames (-1.2 to -2.6 s)", D[D["src"] == "runup"])]
    for nm, g in groups:
        if len(g):
            print(f"  {nm:32s} n={len(g):5d} | kicker {g['k_ok'].mean():.3f} | keeper {g['g_ok'].mean():.3f} "
                  f"| both {(g['k_ok'] & g['g_ok']).mean():.3f}")
    print("  old picker at the click frame (source-grouped CV): kicker 0.948 | keeper 0.953 | both 0.915")
    A = D[D["is_anchor"] == 1]
    if len(A):
        print("  click frame, accuracy by the detector's own top score (to set trust thresholds later):")
        for role in ("k", "g"):
            b = pd.cut(A[f"{role}_conf"], [-0.01, 0.1, 0.3, 0.5, 0.7, 1.01])
            t = A.groupby(b, observed=True)[f"{role}_ok"].agg(["size", "mean"]).round(3)
            print(f"    {'kicker' if role == 'k' else 'keeper'}: " +
                  " | ".join(f"{i}: n={int(r['size'])} acc={r['mean']:.3f}" for i, r in t.iterrows()))


if args.summary:
    fs = sorted(EV.glob("fold[0-9].csv"))
    if not fs:
        raise SystemExit("no out/yolo_eval/fold<k>.csv yet")
    for f in fs:
        report(pd.read_csv(f), f.stem)
    report(pd.concat([pd.read_csv(f) for f in fs], ignore_index=True), "ALL FOLDS")
    raise SystemExit

os.chdir(ROOT)   # Ultralytics' AMP self-check loads yolo26n.pt from <settings weights_dir> (relative to here); no internet needed
from ultralytics import YOLO

k = args.fold; name = f"fold{k}" + ("_quick" if args.quick else "")
rdir = RUNS / name; best, last, done = rdir / "weights" / "best.pt", rdir / "weights" / "last.pt", rdir / "DONE"
log(f"fold {k} | run {rdir} | train list {sum(1 for _ in open(YD / f'train_{k}.txt'))} images")
if done.exists():
    log("training finished earlier, skipping to evaluation")
else:
    if last.exists() and not args.quick:
        log("resuming from", last)
        try:
            YOLO(str(last)).train(resume=True)
        except AssertionError as e:                   # 'nothing to resume' = all epochs already ran
            log("resume:", e)
    else:
        YOLO(str(WEIGHTS / args.model)).train(
            data=str(YD / f"data_{k}.yaml"), epochs=1 if args.quick else args.epochs, imgsz=args.imgsz, batch=args.batch,
            device=args.device, workers=args.workers, project=str(RUNS), name=name, exist_ok=True, seed=0,
            fraction=0.03 if args.quick else 1.0, cos_lr=True, patience=10, plots=False, verbose=True,
            # augmentation: no mosaic/mixup (they cut the scene apart, and "keeper = the one in the goal" needs context);
            # left-right flip is fine because both roles are symmetric
            mosaic=0.0, close_mosaic=0, mixup=0.0, fliplr=0.5, scale=0.3, translate=0.1, degrees=0.0,
            hsv_h=0.015, hsv_s=0.5, hsv_v=0.4)
    if not args.quick:
        done.write_text(time.ctime())
    log("training done")

# ---- held-out evaluation on every saved frame of this fold's clips
idx = pd.read_csv(YD / "index.csv")
te = idx[idx["fold"] == k]
if args.quick:
    te = te[te["is_anchor"] == 1].head(40)
model = YOLO(str(best if best.exists() else last))
rows = []
for i in range(0, len(te), 32):
    chunk = te.iloc[i:i + 32]
    res = model.predict([str(YD / "images" / f"{x}.jpg") for x in chunk["name"]], imgsz=args.imgsz, conf=0.01,
                        device=args.device, verbose=False, max_det=50)
    for (_, r), p in zip(chunk.iterrows(), res):
        s = p.orig_shape[1] / r["W"]
        xy, c, cf = p.boxes.xyxy.cpu().numpy(), p.boxes.cls.cpu().numpy().astype(int), p.boxes.conf.cpu().numpy()
        out = dict(clip=r["clip"], name=r["name"], src=r["src"], is_anchor=r["is_anchor"], rel_t=r["rel_t"])
        for role, cls, gt in (("k", 0, np.array([r.kx1, r.ky1, r.kx2, r.ky2]) * s), ("g", 1, np.array([r.gx1, r.gy1, r.gx2, r.gy2]) * s)):
            m = np.where(c == cls)[0]
            if len(m):
                o = m[np.argsort(-cf[m])]
                out[f"{role}_ok"] = bool(iou(xy[o[0]], gt) > 0.5); out[f"{role}_conf"] = float(cf[o[0]])
                out[f"{role}_conf2"] = float(cf[o[1]]) if len(o) > 1 else 0.0
            else:
                out[f"{role}_ok"], out[f"{role}_conf"], out[f"{role}_conf2"] = False, 0.0, 0.0
        rows.append(out)
    if (i // 32) % 20 == 0:
        log(f"eval {min(i + 32, len(te))}/{len(te)} images")
D = pd.DataFrame(rows)
D.to_csv(EV / f"{name}.csv", index=False)
report(D, name)
log("ALL DONE")
