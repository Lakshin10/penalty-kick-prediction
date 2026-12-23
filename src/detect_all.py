"""YOLO11x persons (cls 0) + sports balls (cls 32) on every frame of the last WINDOW seconds of every clip.
Saves cache/dets/<clip>.npz with det rows [frame, cls, conf, x1, y1, x2, y2] (pixels) and frame times."""
import sys, argparse, collections
import numpy as np, cv2, torch
from tqdm import tqdm
from ultralytics import YOLO
from paths import CACHE, WEIGHTS
from common import load, video_path

ap = argparse.ArgumentParser()
ap.add_argument("--window", type=float, default=1.0)
ap.add_argument("--imgsz", type=int, default=1280)
ap.add_argument("--conf", type=float, default=0.05)
ap.add_argument("--batch", type=int, default=16)
args = ap.parse_args()

out_dir = CACHE / "dets"; out_dir.mkdir(exist_ok=True)
pub, prv, _ = load()
clips = sorted(list(pub["clip"]) + list(prv["clip"]))
model = YOLO(str(WEIGHTS / "yolo11x.pt"))
dev = 0 if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("device", dev, "| clips", len(clips), flush=True)

def tail_frames(clip, window):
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
        return np.zeros(0), [], fps, i
    raw = np.array([b[0] for b in buf]); fb = np.array([b[1] for b in buf])
    t = raw if (np.all(np.isfinite(raw)) and (len(raw) == 1 or np.all(np.diff(raw) > 0))) else fb
    keep = t >= t[-1] - window - 1e-6
    return t[keep], [b[2] for b, k in zip(buf, keep) if k], fps, i

for clip in tqdm(clips, file=sys.stderr):
    dest = out_dir / clip.replace(".mp4", ".npz")
    if dest.exists():
        continue
    t, frames, fps, n_total = tail_frames(clip, args.window)
    rows = []
    for s in range(0, len(frames), args.batch):
        res = model.predict(frames[s:s + args.batch], imgsz=args.imgsz, conf=args.conf, classes=[0, 32],
                            device=dev, half=(dev == 0), verbose=False)
        for j, r in enumerate(res):
            b = r.boxes
            if len(b):
                rows.append(np.column_stack([np.full(len(b), s + j), b.cls.cpu().numpy(),
                                             b.conf.cpu().numpy(), b.xyxy.cpu().numpy()]))
    det = np.vstack(rows).astype(np.float32) if rows else np.zeros((0, 7), np.float32)
    H, W = frames[0].shape[:2] if frames else (0, 0)
    np.savez_compressed(dest, det=det, t=t, W=W, H=H, fps=fps, n_total=n_total)
print("done", len(list(out_dir.glob("*.npz"))), "files")
