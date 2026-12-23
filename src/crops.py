"""Square kicker / keeper crops (16 frames x 224 x 224, RGB) over the last 0.75 s of every clip,
mirrored so the keeper is right of the kicker. Saves cache/crops/<clip>.npz: kicker, keeper (uint8), t, mirrored."""
import sys, argparse, collections
import numpy as np, pandas as pd, cv2
from tqdm import tqdm
from paths import CACHE
from common import load, video_path

OFFS = np.round(np.linspace(-0.75, 0.0, 16), 3)
SIZE = 224
SCALE = {"kicker": 1.5, "keeper": 1.7}          # crop side = SCALE x median box height
ap = argparse.ArgumentParser()
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()

out_dir = CACHE / "crops"; out_dir.mkdir(exist_ok=True)
tr = pd.read_csv(CACHE / "role_tracks.csv")
tracks = {c: {r: g[g["role"] == r] for r in ("kicker", "keeper")} for c, g in tr.groupby("clip")}
geo = pd.read_csv(CACHE / "geometry.csv").set_index("clip")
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

def crop_sq(fr, cx, cy, side):
    s = max(8, int(round(side))); x1, y1 = int(round(cx - s / 2)), int(round(cy - s / 2))
    H, W = fr.shape[:2]
    pad = max(0, -x1, -y1, x1 + s - W, y1 + s - H)
    if pad:
        fr = cv2.copyMakeBorder(fr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(114, 114, 114)); x1 += pad; y1 += pad
    return cv2.resize(fr[y1:y1 + s, x1:x1 + s], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)

def centre_at(g, f):
    i = int(np.argmin(np.abs(g["frame"].values - f)))
    x1, y1, x2, y2 = g[["x1", "y1", "x2", "y2"]].values[i]
    return (x1 + x2) / 2, (y1 + y2) / 2

for clip in tqdm(clips, file=sys.stderr):
    dest = out_dir / clip.replace(".mp4", ".npz")
    if dest.exists() or clip not in tracks:
        continue
    t, frames = tail_frames(clip)
    if not frames:
        continue
    mir = bool(geo.loc[clip, "dx"] < 0)
    out = {}
    for role in ("kicker", "keeper"):
        g = tracks[clip][role]
        side = SCALE[role] * float(np.median(g["y2"].values - g["y1"].values))
        seq = []
        for off in OFFS:
            f = int(np.argmin(np.abs(t - (t[-1] + off))))
            c = crop_sq(frames[f], *centre_at(g, f), side)
            if mir:
                c = c[:, ::-1]
            seq.append(cv2.cvtColor(np.ascontiguousarray(c), cv2.COLOR_BGR2RGB))
        out[role] = np.stack(seq)
    np.savez_compressed(dest, kicker=out["kicker"], keeper=out["keeper"], t=OFFS, mirrored=mir)
print("crop files:", len(list(out_dir.glob("*.npz"))))
