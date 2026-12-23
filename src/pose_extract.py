"""RTMW whole-body pose (133 COCO-WholeBody keypoints) on the kicker and keeper boxes at fixed times
before the clip end. Saves cache/pose/<clip>.npz: kp (T,2,133,2) px, sc (T,2,133), bx (T,2,4), fidx, t."""
import sys, argparse, collections
import numpy as np, pandas as pd, cv2
from tqdm import tqdm
from paths import CACHE
from common import load, video_path

OFFS = np.round(np.arange(-0.60, 0.001, 0.05), 3)          # 13 steps; role role 0 = kicker, 1 = keeper
ap = argparse.ArgumentParser()
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--mode", default="balanced"); ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()

from rtmlib import Wholebody
pose = Wholebody(mode=args.mode, backend="onnxruntime", device="cpu").pose_model
out_dir = CACHE / "pose"; out_dir.mkdir(exist_ok=True)
tr = pd.read_csv(CACHE / "role_tracks.csv")
tracks = {c: {r: g[g["role"] == r] for r in ("kicker", "keeper")} for c, g in tr.groupby("clip")}
pub, prv, _ = load()
clips = sorted(list(pub["clip"]) + list(prv["clip"]))[args.shard::args.nshards]
if args.limit:
    clips = clips[:args.limit]

def tail_frames(clip, window=1.0):          # identical to detect_all.py, so frame indices match role_tracks
    cap = cv2.VideoCapture(str(video_path(clip)))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    buf = collections.deque(maxlen=int(np.ceil(fps * (window + 0.1))) + 2)
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        buf.append((cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, i / fps, fr)); i += 1
    cap.release()
    if not buf:
        return np.zeros(0), []
    raw = np.array([b[0] for b in buf]); fb = np.array([b[1] for b in buf])
    t = raw if (np.all(np.isfinite(raw)) and (len(raw) == 1 or np.all(np.diff(raw) > 0))) else fb
    keep = t >= t[-1] - window - 1e-6
    return t[keep], [b[2] for b, k in zip(buf, keep) if k]

def role_box(g, f):
    if g is None or len(g) == 0:
        return None
    i = int(np.argmin(np.abs(g["frame"].values - f)))
    return g[["x1", "y1", "x2", "y2"]].values[i].astype(float)

for clip in tqdm(clips, file=sys.stderr):
    dest = out_dir / clip.replace(".mp4", ".npz")
    if dest.exists() or clip not in tracks:
        continue
    t, frames = tail_frames(clip)
    if not frames:
        continue
    T = len(OFFS)
    kp = np.full((T, 2, 133, 2), np.nan, np.float32); sc = np.zeros((T, 2, 133), np.float32)
    bx = np.full((T, 2, 4), np.nan, np.float32); fidx = np.zeros(T, int); memo = {}
    for i, off in enumerate(OFFS):
        f = int(np.argmin(np.abs(t - (t[-1] + off)))); fidx[i] = f
        if f not in memo:
            bb = [role_box(tracks[clip].get(r), f) for r in ("kicker", "keeper")]
            ok = [j for j, b in enumerate(bb) if b is not None]
            res = pose(frames[f], bboxes=[bb[j].tolist() for j in ok]) if ok else (None, None)
            memo[f] = (bb, ok, res)
        bb, ok, (k, s) = memo[f]
        for n, j in enumerate(ok):
            kp[i, j], sc[i, j], bx[i, j] = k[n], s[n], bb[j]
    np.savez_compressed(dest, kp=kp, sc=sc, bx=bx, fidx=fidx, t=t[fidx] - t[-1],
                        W=frames[0].shape[1], H=frames[0].shape[0])
print("pose files:", len(list(out_dir.glob("*.npz"))))
