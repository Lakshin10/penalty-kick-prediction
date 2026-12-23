"""Pitch-plane geometry from broadcast camera calibration (No Bells Just Whistles, SoccerNet-pretrained). Stages:
  calib   NBJW keypoint + line HRNets -> camera P (3x4) at pose steps 0,4,8,10,11,12 of every clip      -> cache/calib/   (GPU)
  feat    ground-plane features in metres, goal-centred, mirrored like the labels: plant-foot angle vs goal,
          ball / penalty-spot offsets, kicker approach, keeper off-centre + lateral step, sanity checks      -> cache/feats_pitch.pkl
  mod     members pose_v2hq_pitch_b5, div_et_pitch, pitch_only                                          -> cache/members/
  blend   fixed blends: current_4 (+ pitch members), paired per-seed gains, submissions                  -> out/sub_pitch_*.csv
--quick: 3 clips, tiny models, members_quick/."""
import os, sys, time, pickle, argparse, traceback, collections
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb, cv2
from paths import ROOT, CACHE, DATA, OUT
from common import load, make_folds, video_path

ap = argparse.ArgumentParser()
ap.add_argument("--stages", default="calib,feat,mod,blend")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--overlay", type=int, default=0)
args = ap.parse_args()
QUICK = args.quick
NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
SEEDS = (0,) if QUICK else (0, 1, 2)
MDIR = CACHE / ("members_quick" if QUICK else "members"); MDIR.mkdir(exist_ok=True)
TAG = "_quick" if QUICK else ""
PITCH_PKL = CACHE / f"feats_pitch{TAG}.pkl"
CDIR = CACHE / "calib"; CDIR.mkdir(exist_ok=True)
NB_DIR = ROOT / "nbjw"
CAL_STEPS = [0, 4, 8, 10, 11, 12]
GOAL_X = 52.5
T0 = time.time()
def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)

SW = {"left": "right", "right": "left"}
K, G = ["left", "middle", "right"], ["left", "right", "stands in the middle"]
pub, prv, _ = load()
meta = pd.concat([pub, prv]).set_index("clip")
geo = pd.read_csv(CACHE / "geometry.csv").set_index("clip")
TMPL = pd.read_csv(DATA / "submission_template.csv")[["clip"]]
def canon(labels, m):
    return np.array([SW.get(s, s) if mm else s for s, mm in zip(labels, m)])
MP = geo.loc[pub["clip"], "dx"].values < 0
MQ = geo.loc[TMPL["clip"], "dx"].values < 0
YK, YG = canon(pub["kick_direction"], MP), canon(pub["goalkeeper_direction"], MP)
PUB, PRIV = list(pub["clip"]), list(TMPL["clip"])
ALL = list(pub["clip"]) + list(prv["clip"])
NB = lambda n: 1 if QUICK else n

# ------------------------------------------------------------------ modelling helpers (same as extras.py)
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

def build_member(name, make, X, Xq, nbag):
    if (MDIR / f"{name}.pkl").exists():
        log(f"{name}: exists, skip"); return
    try:
        oof = {}
        for s in SEEDS:
            fold = make_folds(pub, 5, s); pk, pg = np.zeros((len(X), 3)), np.zeros((len(X), 3))
            for k in range(5):
                tr, va = fold != k, fold == k
                pk[va] = np.mean([_fit(make(b), X[tr], YK[tr], X[va], K) for b in range(nbag)], 0)
                pg[va] = np.mean([_fit(make(b), X[tr], YG[tr], X[va], G) for b in range(nbag)], 0)
                log(f"[{name}] seed {s} fold {k} done")
            oof[s] = {"k": pk, "g": pg}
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

def tail_frames(clip, window=1.0):          # identical to detect_all.py / pose_extract.py (same frame indices)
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

# ------------------------------------------------------------------ calib (GPU)
def stage_calib():
    import torch, yaml
    import torchvision.transforms as T
    sys.path.insert(0, str(NB_DIR))
    import inference as nb
    from utils.utils_calib import FramebyFrameCalib
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    nb.device = dev; nb.transform2 = T.Resize((540, 960))
    cfg = yaml.safe_load(open(NB_DIR / "config/hrnetv2_w48.yaml")); cfg_l = yaml.safe_load(open(NB_DIR / "config/hrnetv2_w48_l.yaml"))
    model = nb.get_cls_net(cfg); model.load_state_dict(torch.load(str(NB_DIR / "SV_kp"), map_location=dev)); model.to(dev).eval()
    model_l = nb.get_cls_net_l(cfg_l); model_l.load_state_dict(torch.load(str(NB_DIR / "SV_lines"), map_location=dev)); model_l.to(dev).eval()
    clips = (ALL[:3] if QUICK else ALL)[args.shard::args.nshards]
    odir = OUT / "calib_overlay"; odir.mkdir(exist_ok=True)
    log(f"calib: device {dev} | shard {args.shard}/{args.nshards} | clips {len(clips)}")
    done = 0
    for ci, clip in enumerate(clips):
        name = clip.replace(".mp4", ".npz"); dest = CDIR / name
        if dest.exists() or not (CACHE / "pose_hq" / name).exists():
            continue
        fidx = np.load(CACHE / "pose_hq" / name)["fidx"]
        t, frames = tail_frames(clip)
        if not frames:
            continue
        Hh, Ww = frames[0].shape[:2]
        cam = FramebyFrameCalib(iwidth=Ww, iheight=Hh, denormalize=True)
        P = np.full((len(CAL_STEPS), 3, 4), np.nan); last_ok = None
        for i, st in enumerate(CAL_STEPS):
            f = int(fidx[st])
            if f >= len(frames):
                continue
            try:
                prm = nb.inference(cam, frames[f], model, model_l, 0.1486, 0.3880)
                if prm is not None and prm is not False:
                    P[i] = nb.projection_from_cam_params(prm); last_ok = (f, P[i])
            except Exception:
                pass
        np.savez_compressed(dest, P=P, steps=np.array(CAL_STEPS), fidx=fidx[CAL_STEPS], W=Ww, H=Hh)
        done += 1
        if last_ok is not None and ci < args.overlay:
            try:
                vis = nb.project(frames[last_ok[0]].copy(), last_ok[1])
                cv2.imwrite(str(odir / f"{clip.replace('.mp4', '')}.jpg"), vis if vis is not None else frames[last_ok[0]])
            except Exception:
                traceback.print_exc()
        if done % 50 == 0 or ci == len(clips) - 1:
            log(f"calib shard {args.shard}: {ci + 1}/{len(clips)} clips")
    log(f"calib shard {args.shard}: finished, files in cache/calib: {len(list(CDIR.glob('*.npz')))}")

# ------------------------------------------------------------------ feat (CPU)
def inv_ground(P):
    Hg = P[:, [0, 1, 3]]
    if not np.isfinite(Hg).all():
        return None
    try:
        return np.linalg.inv(Hg)
    except np.linalg.LinAlgError:
        return None

def to_xy(Hi, pts):
    pts = np.atleast_2d(np.asarray(pts, float)); p = np.c_[pts, np.ones(len(pts))] @ Hi.T
    return p[:, :2] / p[:, 2:3]

def pitch_feats(clip):
    name = clip.replace(".mp4", ".npz")
    zc = np.load(CDIR / name); P, steps = zc["P"], [int(s) for s in zc["steps"]]
    zp = np.load(CACHE / "pose_hq" / name)
    kp, sc, bx, fidx = zp["kp"].astype(float), zp["sc"].astype(float), zp["bx"].astype(float), zp["fidx"]
    kp[sc < 0.3] = np.nan
    Hi = {st: inv_ground(P[i]) for i, st in enumerate(steps)}
    Hi = {k: v for k, v in Hi.items() if v is not None}
    f = {"pc_nsteps": float(len(Hi))}
    if not Hi:
        return f
    last = max(Hi)
    foot_pt = lambda b: np.array([(b[0] + b[2]) / 2, b[3]])
    gxy = to_xy(Hi[last], foot_pt(bx[last, 1]))[0]
    if not np.isfinite(gxy).all():
        return f
    sgn = 1.0 if gxy[0] >= 0 else -1.0                       # which goal the keeper is in
    mir = -1.0 if bool(geo.loc[clip, "dx"] < 0) else 1.0      # mirror lateral like the labels
    def uv(st, pts):
        pts = np.atleast_2d(np.asarray(pts, float))
        if st not in Hi:
            return np.full((len(pts), 2), np.nan)
        xy = to_xy(Hi[st], pts)
        return np.c_[GOAL_X - sgn * xy[:, 0], mir * sgn * xy[:, 1]]   # u: metres out from goal line, v: lateral
    Kl, Gl = uv(last, foot_pt(bx[last, 0]))[0], uv(last, foot_pt(bx[last, 1]))[0]
    ok = bool(-2.5 < Gl[0] < 5.0 and 6.0 < Kl[0] < 16.0 and abs(Kl[1]) < 6.0)
    f.update(pc_ok=float(ok), pc_k_u=Kl[0], pc_k_v=Kl[1], pc_g_u=Gl[0], pc_g_v=Gl[1])
    if not ok:
        return f
    right = str(meta.loc[clip, "preferred_foot"]) == "right"
    plant, kick = ((17, 19, 15), (20, 22, 16)) if right else ((20, 22, 16), (17, 19, 15))   # toe, heel, ankle (raw keypoints)
    pa = {}
    for t in (10, 11, 12):
        if t not in Hi:
            continue
        ptoe, pheel, pank, ktoe, kheel, kank = uv(t, kp[t, 0, [plant[0], plant[1], plant[2], kick[0], kick[1], kick[2]]])
        d = ptoe - pheel; ang = np.arctan2(d[1], -d[0])
        f[f"pc_pfoot_sin_{t}"], f[f"pc_pfoot_cos_{t}"], f[f"pc_pfoot_len_{t}"] = np.sin(ang), np.cos(ang), float(np.hypot(d[0], d[1]))
        d = ktoe - kheel; ang = np.arctan2(d[1], -d[0])
        f[f"pc_kfoot_sin_{t}"], f[f"pc_kfoot_cos_{t}"] = np.sin(ang), np.cos(ang)
        f[f"pc_pank_u_{t}"], f[f"pc_pank_v_{t}"] = pank[0] - 11.0, pank[1]
        f[f"pc_sep_v_{t}"], f[f"pc_sep_u_{t}"] = ktoe[1] - pank[1], ktoe[0] - pank[0]
        pa[t] = pank
    kf = {st: uv(st, foot_pt(bx[st, 0]))[0] for st in (0, 4, 8, 12) if st in Hi}
    for a_, b_ in ((0, 8), (8, 12), (0, 12)):
        if a_ in kf and b_ in kf:
            d = kf[b_] - kf[a_]; dt = (b_ - a_) * 0.05
            f[f"pc_kvel_u_{a_}_{b_}"], f[f"pc_kvel_v_{a_}_{b_}"] = d[0] / dt, d[1] / dt
            ang = np.arctan2(d[1], -d[0]); f[f"pc_kapp_sin_{a_}_{b_}"], f[f"pc_kapp_cos_{a_}_{b_}"] = np.sin(ang), np.cos(ang)
    if 0 in kf:
        f["pc_k0_u"], f["pc_k0_v"] = kf[0][0] - 11.0, kf[0][1]
    gf = {st: uv(st, foot_pt(bx[st, 1]))[0] for st in (0, 4, 8, 10, 11, 12) if st in Hi}
    if 0 in gf:
        f["pc_g0_v"], f["pc_g0_u"] = gf[0][1], gf[0][0]
    for a_ in (0, 4, 8, 10, 11):
        if a_ in gf and 12 in gf:
            d = gf[12] - gf[a_]; f[f"pc_gdv_{a_}"], f[f"pc_gdu_{a_}"] = d[1], d[0]
    if 12 in Hi:
        ga = uv(12, kp[12, 1, [15, 16]]); f["pc_g_ank_sep"] = float(abs(ga[1, 1] - ga[0, 1]))
    det = np.load(CACHE / "dets" / name)["det"]; bp = []
    for t in (10, 11, 12):
        if t not in Hi:
            continue
        b = det[(det[:, 0] == int(fidx[t])) & (det[:, 1] == 32) & (det[:, 2] >= 0.15)]
        if not len(b):
            continue
        kfeet = foot_pt(bx[t, 0]); hk = bx[t, 0, 3] - bx[t, 0, 1]
        cen = np.c_[(b[:, 3] + b[:, 5]) / 2, b[:, 6]]
        dd = np.linalg.norm(cen - kfeet, axis=1); j = int(np.argmin(dd))
        if dd[j] < 1.2 * hk:
            bp.append(uv(t, cen[j])[0])
    if bp:
        B = np.median(np.array(bp), 0); f["pc_ball_u"], f["pc_ball_v"] = B[0] - 11.0, B[1]
        for t, p in pa.items():
            f[f"pc_pank_ball_u_{t}"], f[f"pc_pank_ball_v_{t}"] = p[0] - B[0], p[1] - B[1]
    return f

def stage_feat():
    if PITCH_PKL.exists():
        log("feat: exists, skip"); return
    rows, nerr = {}, 0
    for i, clip in enumerate(ALL):
        rows[clip] = {}
        if (CDIR / clip.replace(".mp4", ".npz")).exists():
            try:
                rows[clip] = pitch_feats(clip)
            except Exception:
                nerr += 1
                if nerr <= 3:
                    traceback.print_exc()
        if (i + 1) % 500 == 0:
            log(f"feat: {i + 1}/{len(ALL)}")
    PF = pd.DataFrame.from_dict(rows, orient="index").reindex(ALL)
    cal = PF["pc_nsteps"].fillna(0) > 0 if "pc_nsteps" in PF else pd.Series(False, index=ALL)
    okc = PF["pc_ok"].fillna(0) == 1 if "pc_ok" in PF else pd.Series(False, index=ALL)
    log(f"feat: calibrated {int(cal.sum())}/{len(ALL)} | passed sanity {int(okc.sum())} | errors {nerr} | features {PF.shape}")
    for c, expect in [("pc_k_u", "~11 m (kicker at the spot)"), ("pc_g_u", "~0-1 m (keeper on the line)"),
                      ("pc_ball_u", "~0 m (ball on the spot)"), ("pc_pfoot_len_12", "~0.2-0.3 m (foot length)"),
                      ("pc_g0_v", "~0 m, small spread (keeper off-centre)")]:
        if c in PF:
            log(f"  {c:18s} median {PF[c].median():7.3f} | IQR {PF[c].quantile(.25):7.3f} .. {PF[c].quantile(.75):7.3f} | expect {expect}")
    P_ = PF.loc[PUB]
    for c, y, lab in [("pc_gdv_8", YG, "keeper lateral step last 0.2 s by KEEPER label"),
                      ("pc_gdv_0", YG, "keeper lateral step last 0.6 s by KEEPER label"),
                      ("pc_pfoot_sin_12", YK, "plant-foot angle (sin) by KICK label"),
                      ("pc_kapp_sin_0_12", YK, "approach angle (sin) by KICK label")]:
        if c in P_:
            m = pd.Series(P_[c].values).groupby(y).mean().round(3).to_dict()
            log(f"  sanity {lab}: {m}")
    PF.to_pickle(PITCH_PKL)

def stage_mod():
    PF = pd.read_pickle(PITCH_PKL)
    X, Xq, cols = feats("feats_pose_v2hq.pkl", PF)
    build_member("pose_v2hq_pitch_b5", lambda b: lgbm(b), X, Xq, NB(5))
    build_member("div_et_pitch", ET, X, Xq, NB(3))
    A = pd.read_pickle(CACHE / "feats_pose_v2hq.pkl")[["foot_right_c"]].join(PF)
    build_member("pitch_only", lambda b: lgbm(b), A.loc[PUB].values.astype(float), A.loc[PRIV].values.astype(float), NB(3))
    try:
        for t, y in (("kick", YK), ("gk", YG)):
            imp = lgbm().fit(X, y).booster_.feature_importance("gain"); top = [cols[i] for i in np.argsort(-imp)[:50]]
            new = [c for c in top if c.startswith("pc_")]
            log(f"pitch features among top-50 {t} features: {len(new)} | {new[:10]}")
    except Exception:
        traceback.print_exc()

# ------------------------------------------------------------------ blend (fixed, pre-declared)
def stage_blend():
    M = {}
    for p in sorted(MDIR.glob("*.pkl")):
        with open(p, "rb") as f:
            M[p.stem] = pickle.load(f)
    old4 = {n: 1 for n in ["pose_v1", "pose_v1hq", "pose_v2b5", "pose_v2hqb5"]}
    cands = {"current_4": old4,
             "c4_plus_pitch": {**old4, "pose_v2hq_pitch_b5": 1},
             "c4_plus_etpitch": {**old4, "div_et_pitch": 1},
             "c4_plus_both": {**old4, "pose_v2hq_pitch_b5": 1, "div_et_pitch": 1}}
    cands = {k: w for k, w in cands.items() if all(n in M for n in w)}
    def bl(ws, s, t, src="oof"):
        tot = sum(ws.values())
        if src == "oof":
            return sum(w * M[n]["oof"][s][t] for n, w in ws.items()) / tot
        return sum(w * M[n]["priv"][t] for n, w in ws.items()) / tot
    ss = lambda ws: np.array([score(bl(ws, s, "k"), bl(ws, s, "g"))[2] for s in SEEDS])
    lines = []
    def say(s):
        log(s); lines.append(s)
    for n in ["pose_v2hq_pitch_b5", "div_et_pitch", "pitch_only", "pose_v2hqb5", "div_et"]:
        if n in M:
            r = np.array([score(M[n]["oof"][s]["k"], M[n]["oof"][s]["g"]) for s in SEEDS])
            say(f"  {n:22s} kick {r[:, 0].mean():.4f} gk {r[:, 1].mean():.4f} score {r[:, 2].mean():.4f} +/- {r[:, 2].std():.4f}")
    base = ss(old4)
    say("===== fixed blends (pre-declared; per-seed paired gain vs current_4) =====")
    for cname, w in cands.items():
        s_ = ss(w); g = s_ - base
        say(f"{cname:16s} {s_.mean():.4f} +/- {s_.std():.4f} | gain {g.mean():+.4f} (min {g.min():+.4f}, max {g.max():+.4f})")
        if cname != "current_4":
            pk, pg = bl(w, None, "k", "priv"), bl(w, None, "g", "priv")
            sub = TMPL.copy()
            sub["kick_direction"] = canon(np.array(K)[pk.argmax(1)], MQ)
            sub["goalkeeper_direction"] = canon(np.array(G)[pg[:, :2].argmax(1)], MQ)
            sub["goal_outcome"] = "goal"
            sub.to_csv(OUT / f"{TAG.strip('_') + '_' if QUICK else ''}sub_pitch_{cname}.csv", index=False)
    (OUT / f"pitch_summary{TAG}.txt").write_text("\n".join(lines) + "\n")
    log("wrote out/sub_pitch_*.csv and out/pitch_summary.txt")

STAGES = {"calib": stage_calib, "feat": stage_feat, "mod": stage_mod, "blend": stage_blend}
log(f"start | quick={QUICK} | threads={NJ} | stages={args.stages}")
for st in args.stages.split(","):
    log(f"========== stage {st} ==========")
    try:
        STAGES[st]()
    except Exception:
        log(f"stage {st} FAILED"); traceback.print_exc(); sys.stdout.flush()
log("ALL DONE")
