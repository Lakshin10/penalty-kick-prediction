"""Extra information sources for Track A, one resumable file. Stages:
  ballfeat  ball (YOLO class 32, already detected) relative to plant / kicking foot, last 0.1 s     -> cache/feats_ball.pkl   (CPU)
  ballmod   members: pose_v2hq_ball_b5, div_et_ball, ball_only                                     -> cache/members/
  rundet    YOLO11x persons every 0.1 s over the last 3 s of each clip                             -> cache/runup_dets/      (GPU)
  runfeat   kicker run-up track (camera-compensated, mirrored): speeds, approach angle, pauses     -> cache/feats_runup.pkl
  runmod    members: pose_v2hq_runup_b5, div_et_runup, runup_only
  combo     members on pose + ball + run-up: pose_v2hq_ball_runup_b5, div_et_ball_runup
Afterwards: overnight.py --stages ensemble (blends every member). --quick = tiny test into members_quick/."""
import os, sys, time, pickle, argparse, traceback, collections
import numpy as np, pandas as pd, lightgbm as lgb, cv2
from paths import CACHE, DATA, OUT, WEIGHTS
from common import load, make_folds, video_path

ap = argparse.ArgumentParser()
ap.add_argument("--stages", default="ballfeat,ballmod")
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
QUICK = args.quick
NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
SEEDS = (0,) if QUICK else (0, 1, 2)
MDIR = CACHE / ("members_quick" if QUICK else "members"); MDIR.mkdir(exist_ok=True)
TAG = "_quick" if QUICK else ""
BALL_PKL, RUN_PKL = CACHE / f"feats_ball{TAG}.pkl", CACHE / f"feats_runup{TAG}.pkl"
RDIR = CACHE / "runup_dets"; RDIR.mkdir(exist_ok=True)
RUN_WIN = 3.0
T0 = time.time()
def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)

SW = {"left": "right", "right": "left"}
K, G = ["left", "middle", "right"], ["left", "right", "stands in the middle"]
pub, prv, _ = load()
geo = pd.read_csv(CACHE / "geometry.csv").set_index("clip")
TMPL = pd.read_csv(DATA / "submission_template.csv")[["clip"]]
def canon(labels, m):
    return np.array([SW.get(s, s) if mm else s for s, mm in zip(labels, m)])
MP = geo.loc[pub["clip"], "dx"].values < 0
YK, YG = canon(pub["kick_direction"], MP), canon(pub["goalkeeper_direction"], MP)
PUB, PRIV = list(pub["clip"]), list(TMPL["clip"])
ALL = list(pub["clip"]) + list(prv["clip"])
FOOT = pd.read_pickle(CACHE / "feats_pose_v2hq.pkl")["foot_right_c"]
NB = lambda n: 1 if QUICK else n
PERM = np.arange(133)
for a_, b_ in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]:
    PERM[a_], PERM[b_] = b_, a_

def lgbm(seed=0, **kw):
    p = dict(n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=25, colsample_bytree=0.3,
             subsample=0.8, subsample_freq=1, reg_lambda=5.0, random_state=seed, n_jobs=NJ, verbose=-1)
    p.update(kw)
    if QUICK:
        p["n_estimators"] = 40
    return lgb.LGBMClassifier(**p)
ET = lambda b: lgbm(b, extra_trees=True, colsample_bytree=0.5, n_estimators=900, learning_rate=0.03)

def _fit(model, X, y, Xv, C):
    model.fit(X, y); p = model.predict_proba(Xv)
    out = np.zeros((len(Xv), len(C))); out[:, [C.index(c) for c in model.classes_]] = p
    return out

def score(pk, pg):
    ak = float(np.mean(np.array(K)[pk.argmax(1)] == YK)); ag = float(np.mean(np.array(G)[pg[:, :2].argmax(1)] == YG))
    return ak, ag, 0.7 * ak + 0.3 * ag

def cv_member(make, X, nbag, name):
    oof = {}
    for s in SEEDS:
        fold = make_folds(pub, 5, s); pk, pg = np.zeros((len(X), 3)), np.zeros((len(X), 3))
        for k in range(5):
            tr, va = fold != k, fold == k
            pk[va] = np.mean([_fit(make(b), X[tr], YK[tr], X[va], K) for b in range(nbag)], 0)
            pg[va] = np.mean([_fit(make(b), X[tr], YG[tr], X[va], G) for b in range(nbag)], 0)
            log(f"[{name}] seed {s} fold {k} done")
        oof[s] = {"k": pk, "g": pg}
    return oof

def build_member(name, make, X, Xq, nbag):
    if (MDIR / f"{name}.pkl").exists():
        log(f"{name}: exists, skip"); return
    try:
        oof = cv_member(make, X, nbag, name)
        priv = {"k": np.mean([_fit(make(b), X, YK, Xq, K) for b in range(nbag)], 0),
                "g": np.mean([_fit(make(b), X, YG, Xq, G) for b in range(nbag)], 0)}
        with open(MDIR / f"{name}.pkl", "wb") as f:
            pickle.dump({"oof": oof, "priv": priv}, f)
        r = np.array([score(oof[s]["k"], oof[s]["g"]) for s in SEEDS])
        log(f"RESULT {name:24s} kick {r[:, 0].mean():.4f} gk {r[:, 1].mean():.4f} score {r[:, 2].mean():.4f} +/- {r[:, 2].std():.4f}")
    except Exception:
        log(f"{name} FAILED"); traceback.print_exc(); sys.stdout.flush()

def feats(pkl, extra=None):
    F = pd.read_pickle(CACHE / pkl)
    if extra is not None:
        F = F.join(extra)
    return F.loc[PUB].values.astype(float), F.loc[PRIV].values.astype(float), list(F.columns)

def top_report(X, cols, prefixes):
    try:
        for t, y in (("kick", YK), ("gk", YG)):
            imp = lgbm().fit(X, y).booster_.feature_importance("gain"); top = [cols[i] for i in np.argsort(-imp)[:50]]
            new = [c for c in top if c.startswith(prefixes)]
            log(f"new features among top-50 {t} features: {len(new)} | {new[:8]}")
    except Exception:
        traceback.print_exc()

def lat_fwd(v, a):
    n = np.array([-a[1], a[0]])
    return v @ n, v @ a

def iou(a, b):
    x1 = np.maximum(a[0], b[:, 0]); y1 = np.maximum(a[1], b[:, 1]); x2 = np.minimum(a[2], b[:, 2]); y2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter + 1e-9)

def cam_cum(per):                                   # per: list of (n,4) person boxes (conf >= 0.3) per frame/step
    n = len(per); step = np.zeros((n, 2))
    for i in range(1, n):
        a, b = per[i - 1], per[i]
        if len(a) < 3 or len(b) < 3:
            continue
        ca, cb = (a[:, :2] + a[:, 2:4]) / 2, (b[:, :2] + b[:, 2:4]) / 2
        d = np.linalg.norm(ca[:, None] - cb[None], axis=2); j = d.argmin(1)
        ok = d[np.arange(len(a)), j] < 0.5 * (a[:, 3] - a[:, 1])
        if ok.sum() >= 3:
            step[i] = np.median(cb[j[ok]] - ca[ok], 0)
    return np.cumsum(step, 0)

# ------------------------------------------------------------------ ball
def ball_feats(clip):
    name = clip.replace(".mp4", ".npz")
    zd = np.load(CACHE / "dets" / name); det = zd["det"]; n = len(zd["t"])
    zp = np.load(CACHE / "pose_hq" / name)
    kp, sc, bx, fidx, W = zp["kp"].astype(float), zp["sc"].astype(float), zp["bx"].astype(float), zp["fidx"], float(zp["W"])
    cam = cam_cum([det[(det[:, 0] == i) & (det[:, 1] == 0) & (det[:, 2] >= 0.3)][:, 3:7] for i in range(n)])
    kp = kp - cam[fidx][:, None, None, :]; bx = bx - np.concatenate([cam[fidx], cam[fidx]], 1)[:, None, :]
    kp[sc < 0.3] = np.nan
    balls = det[(det[:, 1] == 32) & (det[:, 2] >= 0.15)]
    bc = np.c_[(balls[:, 3] + balls[:, 5]) / 2, (balls[:, 4] + balls[:, 6]) / 2] - cam[balls[:, 0].astype(int)]
    if bool(geo.loc[clip, "dx"] < 0):
        kp[..., 0] = W - kp[..., 0]; kp = kp[:, :, PERM]
        bx = bx[..., [2, 1, 0, 3]]; bx[..., [0, 2]] = W - bx[..., [0, 2]]; bc[:, 0] = W - bc[:, 0]
    hk = np.nanmedian(bx[:, 0, 3] - bx[:, 0, 1])
    kc, gc = (bx[:, 0, :2] + bx[:, 0, 2:]) / 2, (bx[:, 1, :2] + bx[:, 1, 2:]) / 2
    ax = gc[-1] - kc[-1]; a = ax / (np.linalg.norm(ax) + 1e-9)
    plant, kick = ((17, 19, 15), (20, 22, 16)) if FOOT.loc[clip] == 1 else ((20, 22, 16), (17, 19, 15))   # toe, heel, ankle
    feet = np.nanmean(kp[12, 0, [15, 16]], 0)
    if not np.isfinite(feet).all():
        feet = np.array([(bx[12, 0, 0] + bx[12, 0, 2]) / 2, bx[12, 0, 3]])
    f = {"ball_found": 0.0}
    if len(bc) == 0 or not np.isfinite(hk) or not np.isfinite(feet).all():
        return f
    keep = np.linalg.norm(bc - feet, axis=1) / hk < 1.2
    if not keep.any():
        return f
    B = np.median(bc[keep], 0)
    f.update(ball_found=1.0, ball_n=float(keep.sum()), ball_conf=float(balls[keep, 2].max()),
             ball_size=float(np.median(balls[keep, 6] - balls[keep, 4]) / hk),
             ball_spread=float(np.median(np.linalg.norm(bc[keep] - B, axis=1)) / hk))
    hc = (kp[:, 0, 11] + kp[:, 0, 12]) / 2
    pts = {"ptoe": plant[0], "pheel": plant[1], "pank": plant[2], "ktoe": kick[0], "kank": kick[2]}
    for t in (10, 11, 12):
        for nm, j in pts.items():
            l, fw = lat_fwd(B - kp[t, 0, j], a); f[f"ball_{nm}_lat_{t}"], f[f"ball_{nm}_fwd_{t}"] = l / hk, fw / hk
        l, fw = lat_fwd(B - hc[t], a); f[f"ball_hip_lat_{t}"], f[f"ball_hip_fwd_{t}"] = l / hk, fw / hk
    for t in (0, 4, 8):
        l, fw = lat_fwd(B - kc[t], a); f[f"ball_kc_lat_{t}"], f[f"ball_kc_fwd_{t}"] = l / hk, fw / hk
    return f

def stage_ballfeat():
    if BALL_PKL.exists():
        log("ballfeat: exists, skip"); return
    rows, nerr = {}, 0
    for i, clip in enumerate(ALL):
        try:
            rows[clip] = ball_feats(clip)
        except Exception:
            rows[clip] = {}; nerr += 1
            if nerr <= 3:
                traceback.print_exc()
        if (i + 1) % 500 == 0:
            log(f"ballfeat: {i + 1}/{len(ALL)}")
    BF = pd.DataFrame.from_dict(rows, orient="index").reindex(ALL)
    log(f"ballfeat: ball found in {int(BF['ball_found'].fillna(0).sum())}/{len(ALL)} clips | errors {nerr} | features {BF.shape}")
    BF.to_pickle(BALL_PKL)

def stage_ballmod():
    BF = pd.read_pickle(BALL_PKL)
    X, Xq, cols = feats("feats_pose_v2hq.pkl", BF)
    build_member("pose_v2hq_ball_b5", lambda b: lgbm(b), X, Xq, NB(5))
    build_member("div_et_ball", ET, X, Xq, NB(3))
    A = FOOT.to_frame().join(BF)
    build_member("ball_only", lambda b: lgbm(b), A.loc[PUB].values.astype(float), A.loc[PRIV].values.astype(float), NB(3))
    top_report(X, cols, ("ball_",))

# ------------------------------------------------------------------ run-up
def stage_rundet():
    import torch
    from ultralytics import YOLO
    model = YOLO(str(WEIGHTS / "yolo11x.pt")); dev = 0 if torch.cuda.is_available() else "cpu"
    clips = ALL[:3] if QUICK else ALL
    log("rundet: device", dev, "| clips", len(clips))
    for ci, clip in enumerate(clips):
        dest = RDIR / clip.replace(".mp4", ".npz")
        if dest.exists():
            continue
        cap = cv2.VideoCapture(str(video_path(clip))); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        k = max(1, int(round(fps * 0.05))); keep = collections.deque(maxlen=int(np.ceil((RUN_WIN + 0.3) * fps / k)) + 2)
        raws, fbs, i_f, lastfr = [], [], 0, None
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            raws.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0); fbs.append(i_f / fps); lastfr = fr
            if i_f % k == 0:
                keep.append((i_f, fr))
            i_f += 1
        cap.release()
        if lastfr is None:
            continue
        if keep[-1][0] != i_f - 1:
            keep.append((i_f - 1, lastfr))
        raw, fb = np.array(raws), np.array(fbs)
        t = raw if (np.all(np.isfinite(raw)) and (len(raw) == 1 or np.all(np.diff(raw) > 0))) else fb
        tend = float(t[-1]); kidx = np.array([ii for ii, _ in keep]); kt = t[kidx]
        frames, st = [], []
        for s in np.round(np.arange(-RUN_WIN, 1e-9, 0.1), 2):
            if tend + s < t[0] - 0.05:
                continue
            j = int(np.argmin(np.abs(kt - (tend + s)))); frames.append(keep[j][1]); st.append(kt[j])
        rows = []
        for b0 in range(0, len(frames), 16):
            res = model.predict(frames[b0:b0 + 16], imgsz=1280, conf=0.1, classes=[0], device=dev, half=(dev == 0), verbose=False)
            for j, r in enumerate(res):
                bb = r.boxes
                if len(bb):
                    rows.append(np.column_stack([np.full(len(bb), b0 + j), bb.cls.cpu().numpy(), bb.conf.cpu().numpy(), bb.xyxy.cpu().numpy()]))
        det = np.vstack(rows).astype(np.float32) if rows else np.zeros((0, 7), np.float32)
        np.savez_compressed(dest, det=det, t=np.array(st), tend=tend, W=frames[0].shape[1], H=frames[0].shape[0])
        if (ci + 1) % 100 == 0 or ci == len(clips) - 1:
            log(f"rundet: {ci + 1}/{len(clips)} clips")

def link(per, s0, box0):
    tr = {}
    if len(per[s0]) == 0:
        return tr
    c = per[s0][:, :4]; ov = iou(box0, c); j = int(np.argmax(ov))
    if ov[j] < 0.2:
        cc = (c[:, :2] + c[:, 2:]) / 2; c0 = (box0[:2] + box0[2:]) / 2
        j = int(np.argmin(np.linalg.norm(cc - c0, axis=1)))
        if np.linalg.norm(cc[j] - c0) > 0.5 * (box0[3] - box0[1]):
            return tr
    tr[s0] = c[j]
    for step in (-1, 1):
        cur, s, miss = tr[s0], s0 + step, 0
        while 0 <= s < len(per):
            c, ok_ = per[s][:, :4], False
            if len(c):
                h0 = cur[3] - cur[1]; c0 = (cur[:2] + cur[2:]) / 2
                cc = (c[:, :2] + c[:, 2:]) / 2; hh = np.maximum(c[:, 3] - c[:, 1], 1.0)
                dist = np.linalg.norm(cc - c0, axis=1) / h0; lr = np.abs(np.log(hh / h0))
                j = int(np.argmin(dist + lr))
                if dist[j] < 1.0 * (1 + miss) and lr[j] < 0.4:
                    cur, tr[s], ok_, miss = c[j], c[j], True, 0
            if not ok_:
                miss += 1
                if miss > 1:
                    break
            s += step
    return tr

def runup_feats(clip, g):
    fn = RDIR / clip.replace(".mp4", ".npz")
    if g is None or not fn.exists():
        return {}
    z = np.load(fn); det, t, W, tend = z["det"], z["t"], float(z["W"]), float(z["tend"]); n = len(t)
    if n < 3:
        return {}
    per = [det[det[:, 0] == i][:, [3, 4, 5, 6, 2]] for i in range(n)]
    tt = t - tend; s0 = int(np.argmin(np.abs(tt + 0.23)))
    def seed(role):
        r = g[g["role"] == role]; i = int(np.argmin(np.abs(r["t"].values - (tend - 0.23))))
        return r[["x1", "y1", "x2", "y2"]].values[i].astype(float)
    tk, tg = link(per, s0, seed("kicker")), link(per, s0, seed("keeper"))
    cam = cam_cum([p[p[:, 4] >= 0.3][:, :4] for p in per])
    mir = bool(geo.loc[clip, "dx"] < 0)
    def pts(trk):
        P, H = np.full((n, 2), np.nan), np.full(n, np.nan)
        for s, b in trk.items():
            P[s] = ((b[0] + b[2]) / 2 - cam[s, 0], b[3] - cam[s, 1]); H[s] = b[3] - b[1]
        if mir:
            P[:, 0] = W - P[:, 0]
        return P, H
    Pk, Hk = pts(tk); Pg, Hg = pts(tg)
    if not (np.isfinite(Pk[s0]).all() and np.isfinite(Pg[s0]).all()):
        return {"ru_ok": 0.0}
    hk, hg = np.nanmedian(Hk), np.nanmedian(Hg)
    ax = Pg[s0] - Pk[s0]; a = ax / (np.linalg.norm(ax) + 1e-9)
    def at(P, q):
        i = int(np.argmin(np.abs(tt - q)))
        return P[i] if abs(tt[i] - q) < 0.06 else np.full(2, np.nan)
    f = {"ru_ok": 1.0, "ru_clip_dur": tend, "ru_hk": hk, "ru_track_s": float(-tt[min(tk)]) if tk else np.nan}
    for t0, t1 in [(-2.0, -1.5), (-1.5, -1.0), (-1.0, -0.5), (-0.5, -0.2), (-0.2, 0.0)]:
        d = (at(Pk, t1) - at(Pk, t0)) / hk / (t1 - t0); l, fw = lat_fwd(d, a)
        f[f"ru_vlat_{t0}"], f[f"ru_vfwd_{t0}"], f[f"ru_speed_{t0}"] = l, fw, float(np.hypot(d[0], d[1]))
    ref = Pk[s0]
    for q in (-2.5, -2.0, -1.5, -1.0, -0.5):
        d = (at(Pk, q) - ref) / hk; l, fw = lat_fwd(d, a)
        f[f"ru_pos_lat_{q}"], f[f"ru_pos_fwd_{q}"] = l, fw
        ang = np.arctan2(-l, -fw); f[f"ru_ang_sin_{q}"], f[f"ru_ang_cos_{q}"] = np.sin(ang), np.cos(ang)
    dt = np.diff(tt); v = np.linalg.norm(np.diff(Pk, axis=0), axis=1) / hk / np.where(dt > 0.05, dt, np.nan)
    tm = tt[1:]; sel = (tm > -2.5) & (tm < -0.15) & np.isfinite(v)
    if sel.sum() >= 3:
        f.update(ru_vmin=v[sel].min(), ru_vmax=v[sel].max(), ru_vmean=v[sel].mean(), ru_vstd=v[sel].std(),
                 ru_t_vmin=tm[sel][np.argmin(v[sel])])
        late, early = sel & (tm > -0.8), sel & (tm <= -0.8)
        if late.any() and early.any():
            f["ru_decel"] = v[late].mean() - v[early].mean()
    for t0, t1 in [(-1.5, -0.5), (-0.5, 0.0), (-0.3, 0.0)]:
        f[f"ru_g_lat_{t0}"] = lat_fwd((at(Pg, t1) - at(Pg, t0)) / hg, a)[0]
    return f

def stage_runfeat():
    if RUN_PKL.exists():
        log("runfeat: exists, skip"); return
    tr = pd.read_csv(CACHE / "role_tracks.csv"); TR = {c: g for c, g in tr.groupby("clip")}
    rows, nerr = {}, 0
    for i, clip in enumerate(ALL):
        try:
            rows[clip] = runup_feats(clip, TR.get(clip))
        except Exception:
            rows[clip] = {}; nerr += 1
            if nerr <= 3:
                traceback.print_exc()
        if (i + 1) % 500 == 0:
            log(f"runfeat: {i + 1}/{len(ALL)}")
    RF = pd.DataFrame.from_dict(rows, orient="index").reindex(ALL)
    ok = RF["ru_ok"].fillna(0) if "ru_ok" in RF else pd.Series(0, index=ALL)
    log(f"runfeat: run-up tracked in {int(ok.sum())}/{len(ALL)} clips | errors {nerr} | features {RF.shape}")
    if "ru_track_s" in RF:
        log("runfeat: seconds tracked back:", RF["ru_track_s"].describe().round(2).to_dict())
    RF.to_pickle(RUN_PKL)

def stage_runmod():
    RF = pd.read_pickle(RUN_PKL)
    X, Xq, cols = feats("feats_pose_v2hq.pkl", RF)
    build_member("pose_v2hq_runup_b5", lambda b: lgbm(b), X, Xq, NB(5))
    build_member("div_et_runup", ET, X, Xq, NB(3))
    A = FOOT.to_frame().join(RF)
    build_member("runup_only", lambda b: lgbm(b), A.loc[PUB].values.astype(float), A.loc[PRIV].values.astype(float), NB(3))
    top_report(X, cols, ("ru_",))

def stage_combo():
    BF, RF = pd.read_pickle(BALL_PKL), pd.read_pickle(RUN_PKL)
    X, Xq, cols = feats("feats_pose_v2hq.pkl", BF.join(RF))
    build_member("pose_v2hq_ball_runup_b5", lambda b: lgbm(b), X, Xq, NB(5))
    build_member("div_et_ball_runup", ET, X, Xq, NB(3))
    top_report(X, cols, ("ball_", "ru_"))

STAGES = {"ballfeat": stage_ballfeat, "ballmod": stage_ballmod, "rundet": stage_rundet,
          "runfeat": stage_runfeat, "runmod": stage_runmod, "combo": stage_combo}
log(f"start | quick={QUICK} | threads={NJ} | stages={args.stages}")
for st in args.stages.split(","):
    log(f"========== stage {st} ==========")
    try:
        STAGES[st]()
    except Exception:
        log(f"stage {st} FAILED"); traceback.print_exc(); sys.stdout.flush()
log("ALL DONE")
