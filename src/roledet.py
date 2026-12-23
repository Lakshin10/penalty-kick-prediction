"""Step 3 - run the fine-tuned kicker/keeper detector on EVERY frame of every clip, and measure motion with optical flow.
Per clip -> cache/roledet/<clip>.npz
  det  (n,10) float32: frame, model, cls (0 kicker, 1 keeper), conf, x1, y1, x2, y2, fdx, fdy
       (fdx, fdy) = median Lucas-Kanade flow of points inside the box to the NEXT frame, full-res pixels (nan if unknown)
  Hcam (N,3,3): background homography frame i -> frame i+1 (LK on corners outside the boxes + RANSAC), full-res
                pixels; identity when unreliable (last frame = identity)
  hin  (N,)  RANSAC inlier count of Hcam (low = unreliable, e.g. a camera cut)
  t (N,) frame times, W, H, fps, models (fold models that ran)
Which models: a public clip gets the fold model that never saw its source (honest numbers for validation);
a private clip gets all 3 fold models (their scores are averaged later).
  --shard i --nshards n   split the clips over processes/GPUs (resumable: finished clips are skipped)
  --quick                 3 clips, prints what it found"""
import argparse, os, time, traceback, multiprocessing
multiprocessing.set_start_method("fork", force=True)   # Python 3.14 defaults to forkserver (re-runs the script in workers)
import numpy as np, pandas as pd, cv2
from paths import ROOT, CACHE
from common import load, video_path

ap = argparse.ArgumentParser()
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--imgsz", type=int, default=1280)
ap.add_argument("--conf", type=float, default=0.02)
ap.add_argument("--device", default="auto")
args = ap.parse_args()
if args.device == "auto":                     # CUDA GPU -> 0, Apple silicon -> mps, else cpu
    import torch
    args.device = "0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
PREC = {"quantize": 16} if args.device not in ("cpu", "mps") else {}   # fp16 only on CUDA
OD = CACHE / "roledet"; OD.mkdir(parents=True, exist_ok=True)
RUNS = CACHE / "yolo_runs"
CAM_W, BOX_W = 640, 960            # widths used for background flow / box flow
T0 = time.time()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def lk_fb(g0, g1, p0):
    """LK forward + backward; returns p1 and a mask of points whose round trip comes back within 1 px."""
    p1, s1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(21, 21), maxLevel=3)
    pb, s2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, winSize=(21, 21), maxLevel=3)
    ok = (s1[:, 0] == 1) & (s2[:, 0] == 1) & (np.linalg.norm((pb - p0).reshape(-1, 2), axis=1) < 1.0)
    return p1, ok


def cam_homography(g0, g1, boxes, s):
    """Background motion g0 -> g1 (both CAM_W wide). Corners inside detected boxes and at the borders are ignored;
    RANSAC removes the remaining moving players. Returns full-res H and the inlier count."""
    h, w = g0.shape
    mask = np.zeros_like(g0); mask[int(0.04 * h):int(0.96 * h), int(0.03 * w):int(0.97 * w)] = 255
    for b in boxes:
        x1, y1, x2, y2 = (np.asarray(b) * s).astype(int)
        mask[max(y1 - 4, 0):y2 + 4, max(x1 - 4, 0):x2 + 4] = 0
    p0 = cv2.goodFeaturesToTrack(g0, 500, 0.01, 7, mask=mask)
    if p0 is None or len(p0) < 15:
        return np.eye(3), 0
    p1, ok = lk_fb(g0, g1, p0)
    if ok.sum() < 15:
        return np.eye(3), int(ok.sum())
    Hm, inl = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 1.5)
    if Hm is None:
        return np.eye(3), 0
    S = np.diag([s, s, 1.0])
    return np.linalg.inv(S) @ Hm @ S, int(inl.sum())


def box_flow(g0, g1, boxes, s):
    """Median LK flow of a 5x7 grid inside each box (central part, where the body is), full-res pixels."""
    out = np.full((len(boxes), 2), np.nan)
    if not len(boxes):
        return out
    pts, own = [], []
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = np.asarray(b) * s; bw, bh = x2 - x1, y2 - y1
        if bh < 8:
            continue
        gx, gy = np.meshgrid(np.linspace(x1 + 0.25 * bw, x2 - 0.25 * bw, 5), np.linspace(y1 + 0.1 * bh, y2 - 0.15 * bh, 7))
        pts.append(np.c_[gx.ravel(), gy.ravel()]); own += [i] * gx.size
    if not pts:
        return out
    p0 = np.vstack(pts).astype(np.float32).reshape(-1, 1, 2); own = np.array(own)
    p1, ok = lk_fb(g0, g1, p0)
    d = (p1 - p0).reshape(-1, 2) / s
    for i in np.unique(own):
        m = (own == i) & ok
        if m.sum() >= 5:
            out[i] = np.median(d[m], 0)
    return out


def run_clip(clip, models):
    """models: list of (model_id, YOLO)."""
    cap = cv2.VideoCapture(str(video_path(clip))); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    raws, gcam, gbox, rows, batch, fi = [], [], [], [], [], 0
    W = H = None

    def flush(batch, f0):
        for mid, m in models:
            res = m.predict(batch, imgsz=args.imgsz, conf=args.conf, device=args.device, **PREC, verbose=False, max_det=30)
            for j, r in enumerate(res):
                b = r.boxes
                if len(b):
                    rows.append(np.column_stack([np.full(len(b), f0 + j), np.full(len(b), mid), b.cls.cpu().numpy(),
                                                 b.conf.cpu().numpy(), b.xyxy.cpu().numpy()]))
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if W is None:
            H, W = fr.shape[:2]
        raws.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        gcam.append(cv2.resize(g, (CAM_W, int(round(H * CAM_W / W))), interpolation=cv2.INTER_AREA))
        gbox.append(cv2.resize(g, (BOX_W, int(round(H * BOX_W / W))), interpolation=cv2.INTER_AREA) if W > BOX_W else g)
        batch.append(fr); fi += 1
        if len(batch) == args.batch:
            flush(batch, fi - len(batch)); batch = []
    cap.release()
    if batch:
        flush(batch, fi - len(batch))
    N = fi
    if N == 0:
        raise RuntimeError("no frames decoded")
    det = np.vstack(rows) if rows else np.zeros((0, 8))
    det = np.c_[det, np.full((len(det), 2), np.nan)]
    s_cam, s_box = CAM_W / W, (BOX_W / W if W > BOX_W else 1.0)
    Hcam, hin = np.tile(np.eye(3), (N, 1, 1)), np.zeros(N, int)
    for f in range(N - 1):
        m = det[:, 0] == f
        Hcam[f], hin[f] = cam_homography(gcam[f], gcam[f + 1], det[m & (det[:, 3] >= 0.05), 4:8], s_cam)
        idx = np.where(m & (det[:, 3] >= 0.05))[0]
        if len(idx):
            det[idx, 8:10] = box_flow(gbox[f], gbox[f + 1], det[idx, 4:8], s_box)
    raw, fb = np.array(raws), np.arange(N) / fps
    t = raw if (np.all(np.isfinite(raw)) and (N == 1 or np.all(np.diff(raw) > 0))) else fb
    return dict(det=det.astype(np.float32), Hcam=Hcam.astype(np.float32), hin=hin, t=t, W=W, H=H, fps=fps,
                models=np.array(sorted({mid for mid, _ in models})))


def main():
    os.chdir(ROOT)
    cv2.setNumThreads(2)
    from ultralytics import YOLO
    pub, prv, _ = load()
    fold = pd.read_csv(CACHE / "yolo_roles" / "folds.csv").set_index("clip")["fold"]
    ALL = list(pub["clip"]) + list(prv["clip"])
    mine = ALL[args.shard::args.nshards]
    if args.quick:
        mine = [c for c in mine if "_public" in c][:2] + [c for c in mine if "_public" not in c][:1]
    M = {}
    for k in range(3):
        w = RUNS / f"fold{k}" / "weights" / "best.pt"
        if not w.exists() or not (RUNS / f"fold{k}" / "DONE").exists():
            raise SystemExit(f"missing {w} - wait for all 3 training folds")
        M[k] = YOLO(str(w))
    todo = [c for c in mine if args.quick or not (OD / c.replace(".mp4", ".npz")).exists()]
    log(f"shard {args.shard}/{args.nshards}: {len(mine)} clips, {len(todo)} to do")
    nf, nerr = 0, 0
    for i, clip in enumerate(todo):
        try:
            ks = [int(fold[clip])] if clip in fold.index else [0, 1, 2]
            z = run_clip(clip, [(k, M[k]) for k in ks]); nf += len(z["t"])
            dest = OD / clip.replace(".mp4", ".npz"); tmp = OD / clip.replace(".mp4", ".tmp.npz")
            np.savez_compressed(tmp, **z); os.replace(tmp, dest)
            if args.quick:
                d = z["det"]; n = len(z["t"])
                for mid in z["models"]:
                    dm = d[d[:, 1] == mid]
                    top = [np.max(dm[(dm[:, 0] == f) & (dm[:, 2] == c), 3], initial=0) for c in (0, 1) for f in range(n)]
                    top = np.array(top).reshape(2, n)
                    log(f"{clip} model {mid}: {n} frames | frames with kicker conf>0.5: {np.mean(top[0] > 0.5):.2f} "
                        f"| keeper conf>0.5: {np.mean(top[1] > 0.5):.2f} | box flow known {np.isfinite(dm[:, 8]).mean():.2f}")
                log(f"{clip}: camera homography inliers median {np.median(z['hin'][:-1]):.0f} "
                    f"(frames with < 30: {np.mean(z['hin'][:-1] < 30):.2f})")
        except Exception:
            nerr += 1; log(f"{clip} FAILED"); traceback.print_exc()
        if (i + 1) % 20 == 0 or i + 1 == len(todo):
            el = time.time() - T0
            log(f"{i + 1}/{len(todo)} clips | {nf} frames | {nf / el:.1f} frames/s | errors {nerr} "
                f"| ETA {(len(todo) - i - 1) * el / (i + 1) / 60:.0f} min")
    log("ALL DONE")


if __name__ == "__main__":
    main()