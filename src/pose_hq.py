"""Sharper pose on the last 4 time steps (-0.15 ... 0 s): RTMW-x 384x288 ('performance') + horizontal-flip TTA,
same frames and boxes as cache/pose. Writes cache/pose_hq/<clip>.npz in the same format (steps 0-8 copied)."""
import argparse, collections, time
import numpy as np, cv2
from paths import CACHE
from common import load, video_path

HQ = [9, 10, 11, 12]
ap = argparse.ArgumentParser()
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()

from rtmlib import Wholebody
pose = Wholebody(mode="performance", backend="onnxruntime", device="cpu").pose_model
src_dir, out_dir = CACHE / "pose", CACHE / "pose_hq"; out_dir.mkdir(exist_ok=True)
FP = np.arange(133)
for a, b in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]:
    FP[a], FP[b] = b, a
pub, prv, _ = load()
clips = sorted(list(pub["clip"]) + list(prv["clip"]))[args.shard::args.nshards]
if args.limit:
    clips = clips[:args.limit]

def tail_frames(clip, window=1.0):          # identical to detect_all.py / pose_extract.py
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

def run(frame, boxes):
    W = frame.shape[1]
    k1, s1 = pose(frame, bboxes=[b.tolist() for b in boxes])
    fb = [np.array([W - 1 - b[2], b[1], W - 1 - b[0], b[3]]) for b in boxes]
    k2, s2 = pose(np.ascontiguousarray(frame[:, ::-1]), bboxes=[b.tolist() for b in fb])
    k1, s1 = np.asarray(k1, float), np.asarray(s1, float)
    k2, s2 = np.asarray(k2, float).copy(), np.asarray(s2, float)
    k2[..., 0] = W - 1 - k2[..., 0]; k2, s2 = k2[:, FP], s2[:, FP]
    w1, w2 = s1[..., None].clip(1e-3), s2[..., None].clip(1e-3)
    k, s = (w1 * k1 + w2 * k2) / (w1 + w2), (s1 + s2) / 2
    k[:, 23:], s[:, 23:] = k1[:, 23:], s1[:, 23:]
    return k, s

t0, done = time.time(), 0
for idx, clip in enumerate(clips):
    name = clip.replace(".mp4", ".npz"); dest = out_dir / name
    if dest.exists() or not (src_dir / name).exists():
        continue
    z = dict(np.load(src_dir / name))
    t, frames = tail_frames(clip)
    if not frames:
        continue
    kp, sc, bx, fidx = z["kp"].copy(), z["sc"].copy(), z["bx"], z["fidx"]
    memo = {}
    for i in HQ:
        f = int(fidx[i]); roles = [j for j in range(2) if np.isfinite(bx[i, j]).all()]
        if not roles or f >= len(frames):
            continue
        if f not in memo:
            memo[f] = run(frames[f], [bx[i, j] for j in roles])
        k, s = memo[f]
        for n, j in enumerate(roles):
            kp[i, j], sc[i, j] = k[n], s[n]
    z["kp"], z["sc"] = kp.astype(np.float32), sc.astype(np.float32)
    np.savez_compressed(dest, **z); done += 1
    if done % 25 == 0 or idx == len(clips) - 1:
        print(f"[shard {args.shard}] {idx + 1}/{len(clips)} clips | {done} new | {time.time() - t0:.0f}s", flush=True)
print("pose_hq files:", len(list(out_dir.glob("*.npz"))), flush=True)
