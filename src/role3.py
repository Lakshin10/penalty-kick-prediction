"""Step 4 - final kicker / keeper assignment and tracking.
Inputs : cache/roledet/<clip>.npz  (fine-tuned detector on every frame + LK flow per box + camera homography per frame pair)
         cache/calib/<clip>.npz    (NBJW pitch calibration at 6 tail frames)     cache/dets (tail length), cache/role_summary.csv (old anchor)
Method : (1) fuse the detector boxes of the fold models / classes into 'people' with a kicker score and a keeper score
         (2) at the anchor frame choose the (kicker, keeper) PAIR maximising  log(kicker score) + log(keeper score)
             + lam * log(pitch plausibility): keeper in the goal mouth, kicker near the spot (soft, so a wrong calibration
             cannot veto a confident detection). lam is chosen on the clicked public clips (honest: fold models).
         (3) track both people over the WHOLE clip, forwards and backwards, with the TA-style rule: predict each box from its
             optical flow (or the camera homography), accept only a candidate inside a small gate with a high role score,
             never the one the other role holds, skip ambiguous frames (a gap is better than a jump), stop after ~0.35 s.
Outputs (cache/role3/): role_tracks.csv, role_summary.csv, geometry.csv (same layout as the old files, for the pose scripts),
         full/<clip>.npz (whole-clip tracks for the run-up step).   Sheets: out/role3_check/.
  --stage eval    accuracy of the pair choice against the clicks for lam in {0, .5, 1, 2}
  --stage run     eval (unless --lam given) + track every clip + tracking check against the YOLO labels + summary
  --stage sheets  check sheets (--mode random|suspect|lowconf|guessed, --part private|public|all, --n 24)"""
import argparse, os, sys, time, traceback, collections, multiprocessing
multiprocessing.set_start_method("fork", force=True)   # Python 3.14 defaults to forkserver
import numpy as np, pandas as pd, cv2
from paths import CACHE, OUT
from common import load, video_path

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="run", choices=["eval", "run", "sheets"])
ap.add_argument("--lam", type=float, default=None)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4)))
ap.add_argument("--mode", default="random", choices=["random", "suspect", "lowconf", "guessed"])
ap.add_argument("--part", default="private", choices=["private", "public", "all"])
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

RD, DETS, CAL = CACHE / "roledet", CACHE / "dets", CACHE / "calib"
R3 = CACHE / "role3"; FULL = R3 / "full"; SHEETS = OUT / "role3_check"
OLDC = CACHE / "roles_v1" if (CACHE / "roles_v1" / "role_summary.csv").exists() else CACHE   # old picker files (moved there by step5.py)
for d in (R3, FULL, SHEETS):
    d.mkdir(parents=True, exist_ok=True)
LAMS = [0.0, 0.5, 1.0, 2.0]
EPS, FLOOR, MINS, CAND = 0.02, 0.02, 0.10, 0.05       # score offset, geometry floor, min role score to track, min score to be a candidate
GATE, LGATE, AMB = 0.30, 0.35, 0.08                   # box heights per frame (after prediction), log size ratio, ambiguity margin
OFFS = [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 8, -8]
T0 = time.time()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


# ----------------------------------------------------------------------------------------------- basic geometry
def iou_vec(a, B):
    B = np.asarray(B, float).reshape(-1, 4)
    x1 = np.maximum(a[0], B[:, 0]); y1 = np.maximum(a[1], B[:, 1]); x2 = np.minimum(a[2], B[:, 2]); y2 = np.minimum(a[3], B[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter + 1e-9)


def load_clip(clip):
    name = clip.replace(".mp4", ".npz")
    z = np.load(RD / name)
    Hc = z["Hcam"].astype(float)
    try:
        Hi = np.linalg.inv(Hc)
    except np.linalg.LinAlgError:
        Hi = np.linalg.pinv(Hc)
    return dict(det=z["det"].astype(float), Hcam=Hc, Hinv=Hi, hin=z["hin"], t=z["t"], W=float(z["W"]), H=float(z["H"]),
                fps=float(z["fps"]), nmod=len(z["models"]), N=len(z["t"]), n_tail=len(np.load(DETS / name)["t"]))


def fuse(det, nmod, N):
    """Per frame: people = clusters (IoU > 0.5) of the boxes of all models / classes.
    -> list over frames of (boxes (c,4), kicker score (c), keeper score (c), flow (c,2)); score = mean over models of the best conf."""
    empty = (np.zeros((0, 4)), np.zeros(0), np.zeros(0), np.zeros((0, 2)))
    out = [empty] * N
    if not len(det):
        return out
    det = det[det[:, 3] >= CAND]
    if not len(det):
        return out
    fr = det[:, 0].astype(int); order = np.argsort(fr, kind="stable"); det, fr = det[order], fr[order]
    lo, hi = np.searchsorted(fr, np.arange(N), "left"), np.searchsorted(fr, np.arange(N), "right")
    for f in range(N):
        rows = det[lo[f]:hi[f]]
        if not len(rows):
            continue
        rows = rows[np.argsort(-rows[:, 3])]
        seeds, members = [], []
        for r in rows:
            if seeds:
                ov = iou_vec(r[4:8], np.array(seeds)); j = int(np.argmax(ov))
                if ov[j] > 0.5:
                    members[j].append(r); continue
            seeds.append(r[4:8]); members.append([r])
        boxes, sk, sg, fl = [], [], [], []
        for m in members:
            m = np.array(m); w = m[:, 3]
            boxes.append((m[:, 4:8] * w[:, None]).sum(0) / w.sum())
            k = g = 0.0
            for mid in np.unique(m[:, 1]):
                mm = m[m[:, 1] == mid]
                k += mm[mm[:, 2] == 0, 3].max(initial=0.0); g += mm[mm[:, 2] == 1, 3].max(initial=0.0)
            sk.append(k / nmod); sg.append(g / nmod)
            ok = np.isfinite(m[:, 8])
            fl.append((m[ok, 8:10] * w[ok, None]).sum(0) / w[ok].sum() if ok.any() else [np.nan, np.nan])
        sk, sg = np.array(sk), np.array(sg); keep = np.maximum(sk, sg) >= CAND
        out[f] = (np.array(boxes)[keep], sk[keep], sg[keep], np.array(fl, float)[keep])
    return out


def load_cal(clip, N, n_tail):
    f = CAL / clip.replace(".mp4", ".npz")
    if not f.exists():
        return []
    zc = np.load(f); out = []
    for P, fi in zip(zc["P"], zc["fidx"]):
        Hg = P[:, [0, 1, 3]]
        if not np.isfinite(Hg).all():
            continue
        try:
            out.append((int(N - n_tail + fi), np.linalg.inv(Hg)))
        except np.linalg.LinAlgError:
            pass
    return out


def to_frame(c, fa, fc, pts):
    """Pixel points of frame fa -> pixel coordinates of frame fc, by chaining the per-frame background homographies."""
    p = np.c_[pts, np.ones(len(pts))]
    if fc > fa:
        for f in range(fa, fc):
            p = p @ c["Hcam"][f].T; p = p / np.where(np.abs(p[:, 2:3]) < 1e-9, 1e-9, p[:, 2:3])
    elif fc < fa:
        for f in range(fa - 1, fc - 1, -1):
            p = p @ c["Hinv"][f].T; p = p / np.where(np.abs(p[:, 2:3]) < 1e-9, 1e-9, p[:, 2:3])
    return p[:, :2]


def ground_xy(boxes, fa, cal, c):
    """Feet (bottom centre) of the boxes of frame fa -> pitch coordinates (X along the pitch, goals at +-52.5, Y across)
    through the nearest calibrated frame. None if no calibration."""
    if not cal or not len(boxes):
        return None
    fc, Hi = min(cal, key=lambda x: abs(x[0] - fa))
    feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
    lo, hi = min(fa, fc), max(fa, fc)
    pts = to_frame(c, fa, fc, feet) if (hi == lo or c["hin"][lo:hi].min() >= 15) else feet   # unreliable camera fit: skip the chain
    p = np.c_[pts, np.ones(len(pts))] @ Hi.T
    return p[:, :2] / np.where(np.abs(p[:, 2:3]) < 1e-9, 1e-9, p[:, 2:3])


def g_keeper(u, v):     # u metres out from the goal line, v metres from the goal centre
    du = np.maximum(np.maximum(-0.5 - u, u - 2.5), 0); dv = np.maximum(np.abs(v) - 3.7, 0)
    return np.exp(-0.5 * ((du / 1.5) ** 2 + (dv / 1.5) ** 2))


def g_kicker(u, v):
    du = np.maximum(np.maximum(9.0 - u, u - 14.0), 0); dv = np.maximum(np.abs(v) - 3.0, 0)
    return np.exp(-0.5 * ((du / 2.0) ** 2 + (dv / 2.5) ** 2))


def pair_scores(cf, XY, lam):
    """All (kicker i, keeper j) pairs, best first: [(score, i, j)]."""
    boxes, sk, sg = cf[0], cf[1], cf[2]; res = []
    for j in range(len(sk)):
        if sg[j] < CAND:
            continue
        s = 1.0 if (XY is None or XY[j, 0] >= 0) else -1.0          # which goal the keeper is in
        for i in range(len(sk)):
            if i == j or sk[i] < CAND or iou_vec(boxes[i], boxes[j])[0] > 0.3:
                continue
            sc = np.log(sk[i] + EPS) + np.log(sg[j] + EPS)
            if XY is not None and lam > 0:
                gk = g_keeper(52.5 - s * XY[j, 0], s * XY[j, 1]); gi = g_kicker(52.5 - s * XY[i, 0], s * XY[i, 1])
                sc += lam * (np.log(max(gk, FLOOR)) + np.log(max(gi, FLOOR)))
            res.append((float(sc), i, j))
    res.sort(reverse=True)
    return res


def margin_of(res, boxes):
    """Score gap to the best alternative that differs by a different PERSON (not a duplicate box)."""
    if not res:
        return np.nan
    s0, i0, j0 = res[0]
    for s, i, j in res[1:]:
        if (i != i0 and iou_vec(boxes[i], boxes[i0])[0] < 0.5) or (j != j0 and iou_vec(boxes[j], boxes[j0])[0] < 0.5):
            return s0 - s
    return 10.0


def click_hit(boxes, x, y):
    inside = np.where((boxes[:, 0] <= x) & (x <= boxes[:, 2]) & (boxes[:, 1] <= y) & (y <= boxes[:, 3]))[0]
    if not len(inside):
        return None
    ctr = np.c_[(boxes[inside, 0] + boxes[inside, 2]) / 2, (boxes[inside, 1] + boxes[inside, 3]) / 2]
    return int(inside[np.argmin(np.hypot(ctr[:, 0] - x, ctr[:, 1] - y))])


# ----------------------------------------------------------------------------------------------- tracker
def cam_shift(c, box, f, d):
    """Where the background moves at this box centre when going from frame f to frame f + d."""
    if not (0 <= f + d < c["N"]):
        return np.zeros(2)
    ctr = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, 1.0])
    p = (c["Hcam"][f] if d > 0 else c["Hinv"][f - 1]) @ ctr
    return np.zeros(2) if abs(p[2]) < 1e-9 else p[:2] / p[2] - ctr[:2]


def run_tracks(F, c, fa, ik, ig):
    N, fps = c["N"], c["fps"]
    maxmiss = max(4, int(round(0.35 * fps)))
    box = np.full((N, 2, 4), np.nan); st = np.zeros((N, 2), np.int8); sc = np.zeros((N, 2))
    b0 = [F[fa][0][ik], F[fa][0][ig]]
    for r, j in ((0, ik), (1, ig)):
        box[fa, r], st[fa, r], sc[fa, r] = b0[r], 1, F[fa][1 + r][j]
    for d in (1, -1):
        cur = [b0[0].copy(), b0[1].copy()]; flw = [F[fa][3][ik].copy(), F[fa][3][ig].copy()]
        own = [np.zeros(2), np.zeros(2)]; miss = [0, 0]; alive = [True, True]; gap = [[], []]
        f = fa
        while 0 <= f + d < N and (alive[0] or alive[1]):
            g = f + d; boxes, sk, sg, fls = F[g]; taken = None
            for r in (0, 1):
                if not alive[r]:
                    continue
                cs = cam_shift(c, cur[r], f, d)
                shift = d * flw[r] if np.isfinite(flw[r]).all() else cs + own[r]
                pb = cur[r] + np.r_[shift, shift]
                sR = sk if r == 0 else sg; j = None
                if len(sR):
                    h0 = max(cur[r][3] - cur[r][1], 1.0)
                    dist = np.linalg.norm((boxes[:, :2] + boxes[:, 2:]) / 2 - (pb[:2] + pb[2:]) / 2, axis=1) / h0
                    lr = np.abs(np.log(np.maximum(boxes[:, 3] - boxes[:, 1], 1.0) / h0))
                    ok = (sR >= MINS) & (dist <= min(GATE * (1 + 0.5 * miss[r]), 1.0)) & (lr <= LGATE + 0.05 * miss[r])
                    if taken is not None:
                        ok &= iou_vec(taken, boxes) <= 0.5
                    cand = np.where(ok)[0]
                    if len(cand):
                        cost = dist[cand] + 0.5 * lr[cand] + 0.6 * (1 - sR[cand]); o = np.argsort(cost)
                        amb = len(o) > 1 and cost[o[1]] - cost[o[0]] < AMB and iou_vec(boxes[cand[o[0]]], boxes[cand[o[1]]])[0] < 0.5
                        if not amb:
                            j = int(cand[o[0]])
                if j is not None:
                    cur[r], flw[r], miss[r] = boxes[j].copy(), fls[j].copy(), 0
                    if np.isfinite(fls[j]).all():
                        own[r] = d * fls[j] - cam_shift(c, boxes[j], g, d)
                    box[g, r], st[g, r], sc[g, r] = boxes[j], 1, sR[j]; gap[r] = []; taken = boxes[j] if r == 0 else taken
                else:
                    miss[r] += 1; cur[r], flw[r] = pb, np.full(2, np.nan); own[r] = own[r] * 0.85
                    if miss[r] > maxmiss:
                        alive[r] = False
                        for gg in gap[r]:
                            box[gg, r], st[gg, r] = np.nan, 0          # a track that ended in a gap loses its guessed tail
                    else:
                        box[g, r], st[g, r] = pb, 2; gap[r].append(g)
                    if r == 0:
                        taken = None
            f = g
    return box, st, sc


def fill_gaps(box, st, c):
    """A guessed gap (st == 2) with a detected frame (st 1 or 4) on BOTH sides is interpolated instead of extrapolated."""
    N = c["N"]
    for r in (0, 1):
        f = 0
        while f < N:
            if st[f, r] != 2:
                f += 1; continue
            a = f
            while f < N and st[f, r] == 2:
                f += 1
            lo, hi = a - 1, f
            if lo >= 0 and hi < N and st[lo, r] == 1 and st[hi, r] == 1:
                for g in range(a, hi):
                    w = (g - lo) / (hi - lo); box[g, r] = (1 - w) * box[lo, r] + w * box[hi, r]


# ----------------------------------------------------------------------------------------------- per-clip analysis
def anchor_candidates(F, c, cal, a0):
    nt, N = c["n_tail"], c["N"]
    for off in OFFS:
        a = a0 + off
        if 0 <= a < nt:
            fa = N - nt + a
            if len(F[fa][1]) >= 2:
                yield a, fa


def process(clip):
    try:
        c = load_clip(clip); N, nt = c["N"], c["n_tail"]
        F = fuse(c["det"], c["nmod"], N); cal = load_cal(clip, N, nt)
        a0 = OLD_ANCHOR.get(clip, nt - 1 - int(round(0.23 * c["fps"])))
        pick = None
        for a, fa in anchor_candidates(F, c, cal, a0):
            XY = ground_xy(F[fa][0], fa, cal, c); res = pair_scores(F[fa], XY, LAM_RUN)
            if res:
                pick = (a, fa, XY, res); break
        if pick is None:
            return dict(clip=clip, failed=True)
        a, fa, XY, res = pick; _, ik, ig = res[0]
        name = clip.replace(".mp4", ".npz")
        box, st, sc = run_tracks(F, c, fa, ik, ig)
        fill_gaps(box, st, c)      # boxes only: st, coverage and lengths are exactly those of the first version
        np.savez_compressed(FULL / name, box=box.astype(np.float32), st=st, sc=sc.astype(np.float32), t=c["t"], anchor_full=fa,
                            n_tail=nt, W=c["W"], H=c["H"], fps=c["fps"])
        tail = np.arange(N - nt, N)
        S = dict(clip=clip, how="det", kicker_p=float(sc[fa, 0]), keeper_p=float(sc[fa, 1]), W=c["W"], H=c["H"], n_frames=nt, anchor=a,
                 anchor_shift=a - a0, n_cand=len(F[fa][1]), margin=margin_of(res, F[fa][0]), nmodels=c["nmod"],
                 kicker_cov=float((st[tail, 0] == 1).mean()), keeper_cov=float((st[tail, 1] == 1).mean()),
                 kicker_guess=float((st[tail, 0] == 2).mean()), keeper_guess=float((st[tail, 1] == 2).mean()),
                 kicker_len_s=float((st[:fa + 1, 0] > 0).sum() / c["fps"]), keeper_len_s=float((st[:fa + 1, 1] > 0).sum() / c["fps"]),
                 gk_u=np.nan, gk_v=np.nan, kk_u=np.nan, kk_v=np.nan, geo_ok=np.nan)
        if XY is not None:
            s = 1.0 if XY[ig, 0] >= 0 else -1.0
            S.update(gk_u=52.5 - s * XY[ig, 0], gk_v=s * XY[ig, 1], kk_u=52.5 - s * XY[ik, 0], kk_v=s * XY[ik, 1])
            S["geo_ok"] = float(-2.5 < S["gk_u"] < 5.0 and abs(S["gk_v"]) < 4.5 and 6.0 < S["kk_u"] < 16.0 and abs(S["kk_v"]) < 6.0)
        rows = [dict(clip=clip, role=("kicker", "keeper")[r], frame=f - (N - nt), t=float(c["t"][f] - c["t"][-1]),
                     x1=box[f, r, 0], y1=box[f, r, 1], x2=box[f, r, 2], y2=box[f, r, 3], st=int(st[f, r]))
                for f in tail for r in (0, 1) if st[f, r] > 0]
        kb, gb = box[fa, 0], box[fa, 1]
        G = dict(clip=clip, kicker_cx=(kb[0] + kb[2]) / 2 / c["W"], kicker_cy=(kb[1] + kb[3]) / 2 / c["H"], kicker_hpx=kb[3] - kb[1],
                 keeper_cx=(gb[0] + gb[2]) / 2 / c["W"], keeper_cy=(gb[1] + gb[3]) / 2 / c["H"], keeper_hpx=gb[3] - gb[1])
        G["dx"], G["dy"] = G["keeper_cx"] - G["kicker_cx"], G["keeper_cy"] - G["kicker_cy"]
        return dict(clip=clip, failed=False, S=S, rows=rows, G=G)
    except Exception:
        return dict(clip=clip, failed=True, err=traceback.format_exc())


def eval_clip(clip):
    try:
        c = load_clip(clip); N, nt = c["N"], c["n_tail"]
        F = fuse(c["det"], c["nmod"], N); cal = load_cal(clip, N, nt)
        a = OLD_ANCHOR[clip]; fa = N - nt + a; cf = F[fa]
        if len(cf[1]) == 0:
            return dict(clip=clip, kh=None, gh=None, picks={l: (None, None) for l in LAMS}, ncand=0)
        XY = ground_xy(cf[0], fa, cal, c); k, g = CLICKS[clip]
        kh, gh = click_hit(cf[0], k[0] * c["W"], k[1] * c["H"]), click_hit(cf[0], g[0] * c["W"], g[1] * c["H"])
        picks = {}
        for lam in LAMS:
            res = pair_scores(cf, XY, lam); picks[lam] = (res[0][1], res[0][2]) if res else (None, None)
        return dict(clip=clip, kh=kh, gh=gh, picks=picks, ncand=len(cf[1]), geo=XY is not None)
    except Exception:
        return dict(clip=clip, err=traceback.format_exc())


def do_eval():
    clips = [x for x in CLICKED if (RD / x.replace(".mp4", ".npz")).exists()]
    if args.quick:
        clips = clips[:40]
    log(f"eval: {len(clips)} clicked public clips (detections come from the fold model that never saw their source)")
    with multiprocessing.Pool(args.workers) as pool:
        R = pool.map(eval_clip, clips, chunksize=4)
    errs = [r for r in R if "err" in r]
    if errs:
        print(errs[0]["err"])
    R = [r for r in R if "err" not in r]
    n = len(R); rec = np.mean([r["kh"] is not None and r["gh"] is not None for r in R])
    print(f"clips {n} | both clicked people are among the candidates in {rec:.3f} of clips (ceiling for any picker)")
    print(f"{'lam':>5} | kicker | keeper |  both  | (old picker, source-grouped CV: kicker 0.948, keeper 0.953, both 0.915)")
    best = {}
    for lam in LAMS:
        k = np.mean([r["picks"][lam][0] is not None and r["picks"][lam][0] == r["kh"] for r in R])
        g = np.mean([r["picks"][lam][1] is not None and r["picks"][lam][1] == r["gh"] for r in R])
        b = np.mean([r["picks"][lam] == (r["kh"], r["gh"]) and r["kh"] is not None for r in R]); best[lam] = b
        print(f"{lam:5.1f} | {k:.3f}  | {g:.3f}  | {b:.3f}  |")
    top = max(best.values()); ok = [l for l in LAMS if best[l] >= top - 0.002]
    lam = max([l for l in ok if l <= 1.0] or ok)
    bad = [r["clip"] for r in R if r["picks"][lam] != (r["kh"], r["gh"])]
    pd.Series(bad, name="clip").to_csv(R3 / "eval_wrong_clips.csv", index=False)
    log(f"chosen lam = {lam} (best both-accuracy within 0.002, geometry weight capped at 1) | wrong clips listed in cache/role3/eval_wrong_clips.csv ({len(bad)})")
    return lam


def track_check():
    """Does the whole-clip track stay on the labelled person? GT = the YOLO label boxes (last second + run-up frames) of clicked clips."""
    f = CACHE / "yolo_roles" / "index.csv"
    if not f.exists():
        return
    idx = pd.read_csv(f); rows = []
    for clip, g in idx.groupby("clip"):
        fz = FULL / clip.replace(".mp4", ".npz")
        if not fz.exists():
            continue
        z = np.load(fz); B, S = z["box"], z["st"]
        for _, r in g.iterrows():
            fi = int(r["frame"])
            if fi >= len(B):
                continue
            for ro, gt in ((0, [r.kx1, r.ky1, r.kx2, r.ky2]), (1, [r.gx1, r.gy1, r.gx2, r.gy2])):
                if S[fi, ro] == 0 or not np.isfinite(B[fi, ro]).all():
                    res = "missing"
                else:
                    res = "ok" if iou_vec(np.array(gt, float), B[fi, ro])[0] > 0.5 else "wrong"
                rows.append(dict(role=("kicker", "keeper")[ro], src=r["src"], rel=r["rel_t"], res=res, pred=int(S[fi, ro] == 2)))
    D = pd.DataFrame(rows)
    D["when"] = np.where(D["src"] == "tail", "last second", "run-up " + D["rel"].round(1).astype(str) + " s")
    print("\n===== whole-clip tracks vs the labelled people (clicked clips) =====")
    t = D.groupby(["role", "when"])["res"].value_counts(normalize=True).unstack(fill_value=0).round(3)
    t["n"] = D.groupby(["role", "when"]).size(); t["guessed"] = D.groupby(["role", "when"])["pred"].mean().round(3)
    print(t.to_string())


def do_run():
    global LAM_RUN
    LAM_RUN = args.lam if args.lam is not None else do_eval()
    clips = ALL[:24] if args.quick else ALL
    log(f"run: lam {LAM_RUN} | {len(clips)} clips | {args.workers} workers")
    out, nfail, k = [], 0, 0
    with multiprocessing.Pool(args.workers) as pool:
        for r in pool.imap(process, clips, chunksize=4):
            k += 1
            if r["failed"]:
                nfail += 1
                if r.get("err") and nfail <= 3:
                    print(r["err"])
            out.append(r)
            if k % 200 == 0 or k == len(clips):
                log(f"{k}/{len(clips)} clips | failed {nfail}")
    good = [r for r in out if not r["failed"]]
    S = pd.DataFrame([r["S"] for r in good]); G = pd.DataFrame([r["G"] for r in good])
    T = pd.DataFrame([x for r in good for x in r["rows"]])
    failed = [r["clip"] for r in out if r["failed"]]
    old_t, old_s = OLDC / "role_tracks.csv", OLDC / "role_summary.csv"
    if failed and old_t.exists():                                   # clips the new method could not do keep their old tracks
        ot = pd.read_csv(old_t); ot = ot[ot["clip"].isin(failed)].assign(st=3)
        os_ = pd.read_csv(old_s); os_ = os_[os_["clip"].isin(failed)]
        T = pd.concat([T, ot], ignore_index=True); S = pd.concat([S, os_.assign(how="old")], ignore_index=True)
        og = pd.read_csv(OLDC / "geometry.csv"); G = pd.concat([G, og[og["clip"].isin(failed)]], ignore_index=True)
    G["group"] = np.where(G["clip"].str.contains("_private"), "private", np.where(G["clip"].isin(CLICKED), "public_clicked", "public_unclicked"))
    T.to_csv(R3 / "role_tracks.csv", index=False); S.to_csv(R3 / "role_summary.csv", index=False); G.to_csv(R3 / "geometry.csv", index=False)
    log(f"wrote cache/role3: tracks {len(T)} rows | summary {len(S)} clips | geometry {len(G)} | failed (old tracks kept) {len(failed)}")
    S["part"] = np.where(S["clip"].str.contains("_private"), "private", "public"); n = S[S["how"] == "det"]
    print("\n===== new tracks (all clips) =====")
    print(n.groupby("part")[["kicker_p", "keeper_p", "kicker_cov", "keeper_cov", "kicker_len_s", "keeper_len_s", "margin"]].median().round(3).to_string())
    print("share of clips: geometry ok", n.groupby("part")["geo_ok"].mean().round(3).to_dict(),
          "| anchor moved", (n["anchor_shift"] != 0).groupby(n["part"]).mean().round(3).to_dict(),
          "| margin < 1.0", (n["margin"] < 1.0).groupby(n["part"]).mean().round(3).to_dict(),
          "| lowest role score < 0.6", (n[["kicker_p", "keeper_p"]].min(axis=1) < 0.6).groupby(n["part"]).mean().round(3).to_dict())
    if "kicker_guess" in n:
        print("\nlast-second frames still GUESSED (st 2, no detection)")
        print(n.groupby("part")[["kicker_guess", "keeper_guess"]].mean().round(4).to_string())
        print("clips with > 10% of the last second guessed (after):", {p: int((g["kicker_guess"] > 0.1).sum()) for p, g in n.groupby("part")} if len(n) else {},
              "(kicker) |", {p: int((g["keeper_guess"] > 0.1).sum()) for p, g in n.groupby("part")} if len(n) else {}, "(keeper)")
    track_check()
    log("ALL DONE")


# ----------------------------------------------------------------------------------------------- check sheets
COL = {0: (0, 140, 255), 1: (255, 170, 0)}


def fit_tile(img, w=400, h=300):
    ih, iw = img.shape[:2]; s = min(w / iw, h / ih)
    r = cv2.resize(img, (max(1, int(iw * s)), max(1, int(ih * s))))
    out = np.full((h, w, 3), 30, np.uint8); y0, x0 = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return out


def put(img, lines):
    for i, s in enumerate(lines):
        for col, w in ((0, 3), (255, 1)):
            cv2.putText(img, s, (6, 18 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (col, col, col), w, cv2.LINE_AA)
    return img


def do_sheets():
    S = pd.read_csv(R3 / "role_summary.csv")
    S = S[S["how"] == "det"].copy(); S["part"] = np.where(S["clip"].str.contains("_private"), "private", "public")
    if args.part != "all":
        S = S[S["part"] == args.part]
    S["minp"] = S[["kicker_p", "keeper_p"]].min(axis=1)
    S["bad_geo"] = (S["geo_ok"] == 0) | (S["margin"] < 1.0)
    if args.mode == "random":
        sel = S.sample(min(args.n, len(S)), random_state=args.seed)
    elif args.mode == "guessed":      # clips with the most guessed (undetected) last-second frames
        S = S.assign(_r=S[["kicker_guess", "keeper_guess"]].sum(axis=1))
        sel = S.sort_values("_r", ascending=False).head(args.n)
    elif args.mode == "lowconf":
        sel = S.sort_values("minp").head(args.n)
    else:
        sel = S[S["bad_geo"] | (S["minp"] < 0.6)].sort_values(["bad_geo", "minp"], ascending=[False, True]).head(args.n)
    sel.to_csv(SHEETS / f"{args.mode}_{args.part}.csv", index=False)
    log(f"sheets: {len(sel)} clips ({args.mode}, {args.part}); suspect clips in this part: {int((S['bad_geo'] | (S['minp'] < 0.6)).sum())}/{len(S)}")
    rows = []
    for _, r in sel.iterrows():
        clip = r["clip"]; name = clip.replace(".mp4", ".npz"); z = np.load(FULL / name)
        box, st, t, fa, nt = z["box"], z["st"], z["t"], int(z["anchor_full"]), int(z["n_tail"]); N = len(t)
        c = load_clip(clip); F = fuse(c["det"], c["nmod"], N)
        at = lambda off: int(np.argmin(np.abs(t - (t[-1] + off))))
        run_f = at(-2.0)
        if st[run_f, 0] == 0:                                        # no kicker track 2 s back: show the earliest tracked frame in the last 3 s
            ok = np.where((st[:, 0] > 0) & (t >= t[-1] - 3.0))[0]; run_f = int(ok[0]) if len(ok) else run_f
        want = {"anchor": fa, "run": run_f, "m06": at(-0.6), "m02": at(-0.2), "last": N - 1}
        cap = cv2.VideoCapture(str(video_path(clip))); frames, i = {}, 0; need = set(want.values())
        while True:
            ok_, fr = cap.read()
            if not ok_:
                break
            if i in need:
                frames[i] = fr
            i += 1
        cap.release()
        th = None; tiles = []
        for key, lbl in (("anchor", "anchor (-0.23 s)"), ("run", "run-up"), ("m06", "-0.6 s"), ("m02", "-0.2 s"), ("last", "last frame")):
            f = want[key]
            if f not in frames:
                tiles.append(np.full((300, 400, 3), 30, np.uint8)); continue
            img = frames[f].copy(); th = max(2, img.shape[1] // 600)
            for b, sk, sg in zip(F[f][0], F[f][1], F[f][2]):
                if max(sk, sg) >= 0.2:
                    cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (150, 150, 150), 1)
            bb = []
            for ro in (0, 1):
                if st[f, ro] > 0 and np.isfinite(box[f, ro]).all():
                    b = box[f, ro]; bb.append(b)
                    cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), COL[ro], 1 if st[f, ro] == 2 else th)
            if key in ("m06", "m02", "last", "run") and bb:
                bb = np.array(bb); m = 0.8 * (bb[:, 3] - bb[:, 1]).max(); H, W = img.shape[:2]
                if key != "run":
                    img = img[int(max(bb[:, 1].min() - m, 0)):int(min(bb[:, 3].max() + m, H)), int(max(bb[:, 0].min() - m, 0)):int(min(bb[:, 2].max() + m, W))]
            tile = fit_tile(img)
            tiles.append(put(tile, [lbl + (f"  t={t[f] - t[-1]:+.1f}s" if key == "run" else "")]))
        info = [clip, f"{r['part']} | scores k {r['kicker_p']:.2f} g {r['keeper_p']:.2f} | margin {r['margin']:.1f}"]
        if np.isfinite(r["gk_u"]):
            info.append(f"pitch: keeper {r['gk_u']:.1f} m out, {abs(r['gk_v']):.1f} m off | kicker {r['kk_u']:.1f} m | ok {int(r['geo_ok'])}")
        info.append(f"tracked before anchor: k {r['kicker_len_s']:.1f} s, g {r['keeper_len_s']:.1f} s")
        tiles[0] = put(tiles[0], [""] + info)
        rows.append(np.hstack(tiles))
    for i in range(0, len(rows), 6):
        cv2.imwrite(str(SHEETS / f"{args.mode}_{args.part}_{i // 6:02d}.jpg"), np.vstack(rows[i:i + 6]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    log(f"wrote {(len(rows) + 5) // 6} sheets to out/role3_check/ (orange = kicker, blue = keeper, thin = still guessed, no detection, grey = other role-like people)")


# ----------------------------------------------------------------------------------------------- main
pub, prv, clk = load()
ALL = list(pub["clip"]) + list(prv["clip"])
CK = clk.drop_duplicates("clip").set_index("clip")
OS = pd.read_csv(OLDC / "role_summary.csv").set_index("clip")
OLD_ANCHOR = {c: int(a) for c, a in OS["anchor"].items()}
CLICKED = [c for c in pub["clip"] if c in CK.index and c in OS.index and OS.loc[c, "how"] == "click"]
CLICKS = {c: ((float(CK.loc[c, "kicker_x_norm"]), float(CK.loc[c, "kicker_y_norm"])),
              (float(CK.loc[c, "keeper_x_norm"]), float(CK.loc[c, "keeper_y_norm"]))) for c in CLICKED}
LAM_RUN = 1.0

if __name__ == "__main__":
    if args.stage == "eval":
        do_eval()
    elif args.stage == "run":
        do_run()
    else:
        do_sheets()