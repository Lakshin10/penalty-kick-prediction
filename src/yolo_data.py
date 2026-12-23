"""Step 1 - training data for a 2-class YOLO (0 = kicker, 1 = keeper) from the clicked public clips.
At the click frame, the clicked people (stock YOLO11x boxes from cache/dets) are the kicker and the keeper. Both are
followed (a) frame by frame through the last 1 s and (b) back through the run-up in 0.1 s steps (cache/runup_dets),
with a STRICT rule: a step is accepted only if exactly one person fits (after removing camera pan); otherwise the
track stops there. A frame is kept only if both roles are known in it. Everyone else in a kept frame is background,
which is what teaches the detector that referees, linesmen, the other keeper and spectators are not the roles.
Out: cache/yolo_roles/{images,labels}/<clip>_<src>_<frame>.{jpg,txt}, meta/ (per clip, makes it resumable),
     index.csv, folds.csv, train_<k>.txt / val_<k>.txt / data_<k>.yaml, out/yolo_check/labels_XX.jpg (check sheets)."""
import argparse, multiprocessing, os, time, traceback, collections
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, cv2
from paths import CACHE, OUT
from common import load, video_path, make_folds

YD = CACHE / "yolo_roles"; IMG, LAB, META = YD / "images", YD / "labels", YD / "meta"
RDIR = CACHE / "runup_dets"
MAXSIDE = 1280                                         # images are saved with the long side <= 1280 (YOLO trains at 1280)
TAIL_T = np.round(-np.arange(0, 1.0, 0.1), 2)          # last-second samples, s before the last frame (+ the click frame)
RUN_T = [-1.2, -1.5, -1.8, -2.2, -2.6]                 # run-up samples
COLS = ["clip", "name", "src", "frame", "rel_t", "is_anchor", "W", "H",
        "kx1", "ky1", "kx2", "ky2", "gx1", "gy1", "gx2", "gy2"]
T0 = time.time()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def iou1(a, B):
    x1 = np.maximum(a[0], B[:, 0]); y1 = np.maximum(a[1], B[:, 1]); x2 = np.minimum(a[2], B[:, 2]); y2 = np.minimum(a[3], B[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter + 1e-9)


def cen(B):
    return np.c_[(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2]


def cam_shift(A, B):
    """Camera pan between two frames = median displacement of people matched by nearest centre (0 if < 3 matches)."""
    if len(A) < 3 or len(B) < 3:
        return np.zeros(2)
    ca, cb = cen(A), cen(B); d = np.linalg.norm(ca[:, None] - cb[None], axis=2); j = d.argmin(1)
    ok = d[np.arange(len(A)), j] < 0.5 * (A[:, 3] - A[:, 1])
    return np.median(cb[j[ok]] - ca[ok], 0) if ok.sum() >= 3 else np.zeros(2)


def step_match(cur, cand, shift, dmax, margin):
    """Index of the ONE candidate that continues box `cur` (after camera shift), or None if none / ambiguous."""
    if not len(cand):
        return None
    h0 = max(cur[3] - cur[1], 1.0); c0 = (cur[:2] + cur[2:]) / 2 + shift
    d = np.linalg.norm(cen(cand) - c0, axis=1) / h0
    lr = np.abs(np.log(np.maximum(cand[:, 3] - cand[:, 1], 1.0) / h0))
    cost = d + lr; o = np.argsort(cost); j = int(o[0])
    if d[j] > dmax or lr[j] > 0.25:
        return None
    for j2 in o[1:]:                                   # someone else almost as good -> ambiguous -> stop
        if cost[j2] >= cost[j] + margin:
            break
        if iou1(cand[j], cand[j2][None])[0] < 0.5:     # (a near-duplicate box of the same person doesn't count)
            return None
    return j


def follow(per, s0, j0, dmax, margin, dirs=(-1, 1)):
    tr = {s0: per[s0][j0]}
    for st in dirs:
        cur, s = tr[s0], s0 + st
        while 0 <= s < len(per):
            j = step_match(cur, per[s], cam_shift(per[s - st], per[s]), dmax, margin)
            if j is None:
                break
            cur = per[s][j]; tr[s] = cur; s += st
    return tr


def click_hit(per, x, y):
    inside = np.where((per[:, 0] <= x) & (x <= per[:, 2]) & (per[:, 1] <= y) & (y <= per[:, 3]))[0]
    if not len(inside):
        return None
    c = cen(per[inside])
    return int(inside[np.argmin(np.hypot(c[:, 0] - x, c[:, 1] - y))])


def persons(det, n, conf=0.1):
    return [det[(det[:, 0] == f) & (det[:, 1] == 0) & (det[:, 2] >= conf)][:, 3:7].astype(float) for f in range(n)]


def do_clip(job):
    clip, a, kx, ky, gx, gy = job
    stem = clip.replace(".mp4", ""); mf = META / f"{stem}.csv"
    if mf.exists():
        return "done before", 0
    try:
        zd = np.load(CACHE / "dets" / f"{stem}.npz"); det = zd["det"]; n = len(zd["t"])
        W, H = float(zd["W"]), float(zd["H"]); trel = zd["t"] - zd["t"][-1]
        per = persons(det, n)
        status = "ok"
        if not (0 <= a < n) or not len(per[a]):
            status = "no people at click frame"
        else:
            kh, gh = click_hit(per[a], kx * W, ky * H), click_hit(per[a], gx * W, gy * H)
            if kh is None or gh is None or kh == gh:
                status = "click not on a detected person"
        if status != "ok":
            pd.DataFrame(columns=COLS).to_csv(mf, index=False)
            return status, 0
        # (a) last second, every frame
        K, G = follow(per, a, kh, 0.30, 0.30), follow(per, a, gh, 0.30, 0.30)
        both = [f for f in sorted(set(K) & set(G)) if iou1(K[f], G[f][None])[0] < 0.3]
        chosen = {a}
        for tt in TAIL_T:
            if both:
                f = min(both, key=lambda f: abs(trel[f] - tt))
                if abs(trel[f] - tt) < 0.04:
                    chosen.add(f)
        samples = [("tail", f, float(trel[f]), K[f], G[f], int(f == a)) for f in sorted(chosen)]
        # (b) run-up, 0.1 s steps, backwards from the click time
        rf = RDIR / f"{stem}.npz"
        if rf.exists():
            zr = np.load(rf); rrel = zr["t"] - float(zr["tend"]); rper = persons(zr["det"], len(rrel))
            if len(rrel):
                s0 = int(np.argmin(np.abs(rrel - trel[a])))
                if abs(rrel[s0] - trel[a]) < 0.06:
                    jk = step_match(K[a], rper[s0], np.zeros(2), 0.4, 0.3)
                    jg = step_match(G[a], rper[s0], np.zeros(2), 0.4, 0.3)
                    if jk is not None and jg is not None and jk != jg:
                        RK = follow(rper, s0, jk, 0.70, 0.40, dirs=(-1,)); RG = follow(rper, s0, jg, 0.70, 0.40, dirs=(-1,))
                        rb = [s for s in sorted(set(RK) & set(RG)) if iou1(RK[s], RG[s][None])[0] < 0.3]
                        used = set()
                        for tt in RUN_T:
                            if rb:
                                s = min(rb, key=lambda s: abs(rrel[s] - tt))
                                if abs(rrel[s] - tt) < 0.06 and s not in used:
                                    used.add(s); samples.append(("runup", s, float(rrel[s]), RK[s], RG[s], 0))
        # decode the clip once; keep only the last ~3.3 s of frames (all samples are within the last 2.7 s)
        cap = cv2.VideoCapture(str(video_path(clip))); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        buf = collections.deque(maxlen=int(np.ceil(3.3 * fps)) + 5); raws = []; i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            raws.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0); buf.append((i, fr)); i += 1
        cap.release()
        N = i; frames = dict(buf)
        raw = np.array(raws); fb = np.arange(N) / fps
        tt_ = raw if (N and np.all(np.isfinite(raw)) and (N == 1 or np.all(np.diff(raw) > 0))) else fb
        kk = max(1, int(round(fps * 0.05)))                         # same frame grid as the run-up detector used
        kidx = np.array(sorted(set(range(0, N, kk)) | {N - 1})) if N else np.zeros(0, int)
        rows = []
        for src, key, rel, kb, gb, isa in samples:
            fi = N - n + key if src == "tail" else int(kidx[np.argmin(np.abs(tt_[kidx] - (tt_[-1] + rel)))])
            if fi not in frames or abs((tt_[fi] - tt_[-1]) - rel) > 0.03:
                continue                                             # frame not found / timing disagrees with the cache
            img = frames[fi]
            if img.shape[1] != int(W) or img.shape[0] != int(H):
                continue                                             # frame size mismatch: don't trust the boxes
            s = MAXSIDE / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            name = f"{stem}_{src}_{fi:04d}"
            lines = []
            for c, b in ((0, kb), (1, gb)):
                x1, x2 = np.clip([b[0], b[2]], 0, W); y1, y2 = np.clip([b[1], b[3]], 0, H)
                lines.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            cv2.imwrite(str(IMG / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (LAB / f"{name}.txt").write_text("\n".join(lines) + "\n")
            rows.append(dict(clip=clip, name=name, src=src, frame=fi, rel_t=round(rel, 3), is_anchor=isa, W=W, H=H,
                             kx1=kb[0], ky1=kb[1], kx2=kb[2], ky2=kb[3], gx1=gb[0], gy1=gb[1], gx2=gb[2], gy2=gb[3]))
        pd.DataFrame(rows, columns=COLS).to_csv(mf, index=False)
        return ("ok" if rows else "no frame kept"), len(rows)
    except Exception:
        traceback.print_exc()
        return "error", 0


def fit_tile(img, w=400, h=225):
    ih, iw = img.shape[:2]; s = min(w / iw, h / ih)
    r = cv2.resize(img, (max(1, int(iw * s)), max(1, int(ih * s))))
    out = np.full((h, w, 3), 30, np.uint8); y0, x0 = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return out


def sheets(idx, n_clips=36):
    od = OUT / "yolo_check"; od.mkdir(parents=True, exist_ok=True)
    clips = idx["clip"].drop_duplicates().sample(min(n_clips, idx["clip"].nunique()), random_state=0)
    rows = []
    for clip in clips:
        g = idx[idx["clip"] == clip]; t = g[g["src"] == "tail"]; r = g[g["src"] == "runup"]
        pick = [g[g["is_anchor"] == 1], t.nsmallest(1, "rel_t"), t.nlargest(1, "rel_t"), r.nsmallest(1, "rel_t")]
        tiles = []
        for p in pick:
            if not len(p):
                tiles.append(np.full((225, 400, 3), 30, np.uint8)); continue
            p = p.iloc[0]; img = cv2.imread(str(IMG / f"{p['name']}.jpg")); s = img.shape[1] / p["W"]
            th = max(2, img.shape[1] // 500)
            for (x1, y1, x2, y2), col in (((p.kx1, p.ky1, p.kx2, p.ky2), (0, 140, 255)), ((p.gx1, p.gy1, p.gx2, p.gy2), (255, 170, 0))):
                cv2.rectangle(img, (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s)), col, th)
            tile = fit_tile(img)
            lbl = f"{clip} {p['src']} {p['rel_t']:+.2f}s" + (" (click)" if p["is_anchor"] else "")
            for c_, w_ in ((0, 3), (255, 1)):
                cv2.putText(tile, lbl, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (c_, c_, c_), w_, cv2.LINE_AA)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    for i in range(0, len(rows), 6):
        cv2.imwrite(str(od / f"labels_{i // 6:02d}.jpg"), np.vstack(rows[i:i + 6]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    log(f"check sheets: {(len(rows) + 5) // 6} x out/yolo_check/labels_XX.jpg "
        "(columns: click frame | earliest last-second frame | last frame | earliest run-up frame; orange kicker, blue keeper)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="first 20 clips only (test)")
    ap.add_argument("--nfold", type=int, default=3)
    args = ap.parse_args()
    for d in (IMG, LAB, META):
        d.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    pub, prv, clk = load()
    RS = pd.read_csv(CACHE / "role_summary.csv").set_index("clip")
    CK = clk.drop_duplicates("clip").set_index("clip")
    clips = [c for c in pub["clip"] if c in CK.index and c in RS.index and RS.loc[c, "how"] == "click"]
    if args.quick:
        clips = clips[:20]
    jobs = [(c, int(RS.loc[c, "anchor"]), float(CK.loc[c, "kicker_x_norm"]), float(CK.loc[c, "kicker_y_norm"]),
             float(CK.loc[c, "keeper_x_norm"]), float(CK.loc[c, "keeper_y_norm"])) for c in clips]
    nw = min(12, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4)))
    log(f"clicked public clips: {len(clips)} | workers {nw}")
    stats, nimg = collections.Counter(), 0
    with ProcessPoolExecutor(nw, mp_context=multiprocessing.get_context("fork")) as ex:
        for i, (st, k) in enumerate(ex.map(do_clip, jobs, chunksize=2)):
            stats[st] += 1; nimg += k
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                log(f"{i + 1}/{len(jobs)} clips | new images {nimg} | {dict(stats)}")
    metas = [pd.read_csv(META / f"{c.replace('.mp4', '')}.csv") for c in clips if (META / f"{c.replace('.mp4', '')}.csv").exists()]
    idx = pd.concat([m for m in metas if len(m)], ignore_index=True)
    folds = pd.DataFrame({"clip": pub["clip"].values, "fold": make_folds(pub, args.nfold, 0)})
    folds.to_csv(YD / "folds.csv", index=False)
    idx = idx.merge(folds, on="clip", how="left")
    idx.to_csv(YD / "index.csv", index=False)
    per_clip = idx.groupby("clip").size()
    log(f"images {len(idx)} from {idx['clip'].nunique()} clips | per clip median {per_clip.median():.0f} "
        f"| last-second {int((idx['src'] == 'tail').sum())} | run-up {int((idx['src'] == 'runup').sum())} "
        f"| clips with run-up frames {idx.loc[idx['src'] == 'runup', 'clip'].nunique()}")
    print("run-up frames by time before the end:", idx.loc[idx["src"] == "runup", "rel_t"].round(1).value_counts().sort_index().to_dict())
    for k in range(args.nfold):
        tr = idx[idx["fold"] != k]
        is_val = (idx["is_anchor"] == 1) | ((idx["src"] == "runup") & idx["rel_t"].between(-1.6, -1.4))
        va = idx[(idx["fold"] == k) & is_val]
        (YD / f"train_{k}.txt").write_text("\n".join(str(IMG / f"{x}.jpg") for x in tr["name"]) + "\n")
        (YD / f"val_{k}.txt").write_text("\n".join(str(IMG / f"{x}.jpg") for x in va["name"]) + "\n")
        (YD / f"data_{k}.yaml").write_text(f"path: {YD}\ntrain: {YD / f'train_{k}.txt'}\nval: {YD / f'val_{k}.txt'}\n"
                                           "names:\n  0: kicker\n  1: keeper\n")
        log(f"fold {k}: train {len(tr)} images ({tr['clip'].nunique()} clips) | val {len(va)} images "
            f"({va['clip'].nunique()} clips, sources never seen in training)")
    sheets(idx)
    log("ALL DONE")


if __name__ == "__main__":
    main()
