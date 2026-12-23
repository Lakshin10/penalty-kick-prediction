"""Plan B - TA-style run-up over the whole clip, on the role3 whole-clip tracks. Stages (resumable, finished outputs skipped):
  feat   every frame of the clip: kicker / keeper boxes (cache/role3/full) moved into the LAST frame's pixel coordinates by
         chaining the per-frame background homographies (cache/roledet Hcam, frames with < 15 inliers break the chain), mirrored
         like the labels, resampled to 20 Hz over the last 3 s. Features relative to the kicker->keeper axis, in kicker heights:
         path positions, velocities, approach angle per window, path curvature, speed profile (max / min / stutter / slowing),
         stride rhythm (box width and head bounce: frequency, strength, phase at the end), keeper lateral / forward steps, crouch,
         spread; and the same path in pitch metres where the calibration passes the sanity check.      -> cache/feats_runup2.pkl
  mod    members pose_v2hq_ru2_b5, div_et_ru2 (pose v2hq + run-up), ru2_only (foot + run-up, diagnostic) -> cache/members/
  gru    member ru2_gru: small bidirectional GRU on the 20 Hz paths (last 2.5 s), flip augmentation + flip TTA
  blend  candidates fixed in advance (C4, C4_ru2, C4_ru2_gru), same rule as step6b: mean paired gain >= +0.003, > 0 in every
         seed, nested CV above C4. Writes out/sub_B_C4.csv and out/sub_B_<winner>.csv only if one passes.
--quick: 30 clips / tiny models into members_quick/ (test mode)."""
import os, sys, time, pickle, argparse, traceback
import numpy as np, pandas as pd, lightgbm as lgb
from paths import CACHE, DATA, OUT
from common import load, make_folds

ap = argparse.ArgumentParser()
ap.add_argument("--stages", default="feat,mod,gru,blend")
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
QUICK = args.quick
NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
SEEDS = (0,) if QUICK else (0, 1, 2)
MDIR = CACHE / ("members_quick" if QUICK else "members"); MDIR.mkdir(exist_ok=True)
TAG = "_quick" if QUICK else ""
RU2 = CACHE / f"feats_runup2{TAG}.pkl"; SEQF = CACHE / f"seq_runup2{TAG}.npz"
FULL, RD, CAL = CACHE / "role3" / "full", CACHE / "roledet", CACHE / "calib"
GRID = np.round(np.arange(-3.0, 1e-9, 0.05), 2)            # 61 steps, 20 Hz
MIN_GAIN = 0.003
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
MQ = geo.loc[TMPL["clip"], "dx"].values < 0
YK, YG = canon(pub["kick_direction"], MP), canon(pub["goalkeeper_direction"], MP)
PUB, PRIV = list(pub["clip"]), list(TMPL["clip"])
ALL = list(pub["clip"]) + list(prv["clip"])
FOOT = pd.read_pickle(CACHE / "feats_pose_v2hq.pkl")["foot_right_c"]
NB = lambda n: 1 if QUICK else n


# ------------------------------------------------------------------------------------------------ modelling helpers (as extras.py)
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

def score(pk, pg, msk=slice(None)):
    ak = float(np.mean((np.array(K)[pk.argmax(1)] == YK)[msk])); ag = float(np.mean((np.array(G)[pg[:, :2].argmax(1)] == YG)[msk]))
    return ak, ag, 0.7 * ak + 0.3 * ag

def save_member(name, oof, priv):
    with open(MDIR / f"{name}.pkl", "wb") as f:
        pickle.dump({"oof": oof, "priv": priv}, f)
    r = np.array([score(oof[s]["k"], oof[s]["g"]) for s in SEEDS])
    log(f"RESULT {name:22s} kick {r[:, 0].mean():.4f} gk {r[:, 1].mean():.4f} score {r[:, 2].mean():.4f} +/- {r[:, 2].std():.4f}")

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
        save_member(name, oof, priv)
    except Exception:
        log(f"{name} FAILED"); traceback.print_exc(); sys.stdout.flush()


# ------------------------------------------------------------------------------------------------ geometry
def to_last(Hc, hin, N):
    """C[f] maps pixel points of frame f into the last frame (N-1); ok[f] False where the chain passes a weak camera fit."""
    C = np.zeros((N, 3, 3)); C[N - 1] = np.eye(3); ok = np.ones(N, bool)
    for f in range(N - 2, -1, -1):
        C[f] = C[f + 1] @ Hc[f]; C[f] /= C[f][2, 2] if abs(C[f][2, 2]) > 1e-12 else 1.0
        ok[f] = ok[f + 1] and hin[f] >= 15
    return C, ok

def apply(C, pts):
    p = np.einsum("nij,nj->ni", C, np.c_[pts, np.ones(len(pts))])
    return p[:, :2] / np.where(np.abs(p[:, 2:3]) < 1e-9, 1e-9, p[:, 2:3])

def resample(tt, val, good, max_gap=0.3):
    """Linear interpolation of good samples onto GRID; NaN outside the tracked span or inside gaps > max_gap s."""
    out = np.full((len(GRID),) + val.shape[1:], np.nan)
    ti, vi = tt[good], val[good]
    if len(ti) < 2:
        return out
    j = np.searchsorted(ti, GRID)
    inside = (j > 0) & (j < len(ti))
    jj = np.clip(j, 1, len(ti) - 1)
    gap = ti[jj] - ti[jj - 1]; inside &= gap <= max_gap
    w = np.clip((GRID - ti[jj - 1]) / np.where(gap > 0, gap, 1), 0, 1)
    v = vi[jj - 1] * (1 - w[:, None] if vi.ndim > 1 else 1 - w) + vi[jj] * (w[:, None] if vi.ndim > 1 else w)
    exact = np.isin(GRID, ti)
    out[inside | exact] = v[inside | exact] if vi.ndim > 1 else v[inside | exact]
    return out

def gi(q):
    return int(np.argmin(np.abs(GRID - q)))

def lat_fwd(v, a):
    n = np.array([-a[1], a[0]])
    return v @ n, v @ a

def rhythm(sig, lo=-2.0, hi=-0.2):
    """Detrended oscillation of a 20 Hz signal: dominant frequency (0.8-4 Hz), its share of the power, phase at the end."""
    s = sig[gi(lo):gi(hi) + 1]
    if np.isnan(s).mean() > 0.2 or len(s) < 16:
        return np.nan, np.nan, np.nan
    s = pd.Series(s).interpolate(limit_direction="both").values
    trend = np.convolve(np.pad(s, 5, mode="edge"), np.ones(11) / 11, "valid"); d = s - trend
    F = np.fft.rfft(d * np.hanning(len(d))); fr = np.fft.rfftfreq(len(d), 0.05); P = np.abs(F) ** 2
    band = (fr >= 0.8) & (fr <= 4.0)
    if not band.any() or P.sum() <= 0:
        return np.nan, np.nan, np.nan
    k = np.argmax(np.where(band, P, -1)); f0 = fr[k]
    t_end = (len(d) - 1) * 0.05; ph = np.angle(F[k] * np.exp(2j * np.pi * f0 * t_end))
    return float(f0), float(P[k] / P[band].sum()), float(ph)


def clip_runup(clip):
    name = clip.replace(".mp4", ".npz")
    z, r = np.load(FULL / name), np.load(RD / name)
    box, st, t = z["box"].astype(float), z["st"], z["t"].astype(float); N = len(t); fa = int(z["anchor_full"])
    Hc, hin = r["Hcam"].astype(float), r["hin"]
    if len(Hc) < N - 1:
        return {}, None
    C, cok = to_last(Hc, hin, N)
    tt = t - t[-1]
    mir = bool(geo.loc[clip, "dx"] < 0)
    P, hgt, wdt, good = {}, {}, {}, {}
    for ri, rn in ((0, "k"), (1, "g")):
        b = box[:, ri]; det = (st[:, ri] == 1) & np.isfinite(b).all(1) & cok
        foot = apply(C, np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]); top = apply(C, np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 1]])
        if mir:
            foot[:, 0] *= -1; top[:, 0] *= -1
        P[rn] = resample(tt, np.c_[foot, top], det)                    # (61, 4): foot xy, top xy in last-frame pixels
        hgt[rn] = resample(tt, b[:, 3] - b[:, 1], det); wdt[rn] = resample(tt, b[:, 2] - b[:, 0], det)
        good[rn] = det
    ia = gi(tt[fa]) if 0 <= fa < N else gi(-0.23)
    hk = np.nanmedian(hgt["k"][max(ia - 4, 0):ia + 5]); hg = np.nanmedian(hgt["g"][max(ia - 4, 0):ia + 5])
    Ka, Ga = P["k"][ia, :2], P["g"][ia, :2]
    f = {"ru2_ok": 0.0}
    if not (np.isfinite(hk) and np.isfinite(hg) and np.isfinite(Ka).all() and np.isfinite(Ga).all()):
        return f, None
    ax = Ga - Ka; a = ax / (np.linalg.norm(ax) + 1e-9)
    kl, kf = lat_fwd(P["k"][:, :2] - Ka, a); kl, kf = kl / hk, kf / hk
    gl, gf = lat_fwd(P["g"][:, :2] - Ga, a); gl, gf = gl / hg, gf / hg
    span = np.isfinite(kl); f.update(ru2_ok=1.0, ru2_span=float(-GRID[span].min()) if span.any() else 0.0,
                                     ru2_cam_ok=float(cok[:fa + 1].mean()), ru2_det_k=float(good["k"][:fa + 1].mean()))
    for q in (-2.5, -2.0, -1.5, -1.0, -0.7, -0.5, -0.3, -0.1, 0.0):
        f[f"ru2_pl_{q}"], f[f"ru2_pf_{q}"] = kl[gi(q)], kf[gi(q)]
    vl, vf = np.gradient(kl, 0.05), np.gradient(kf, 0.05)
    vl = pd.Series(vl).rolling(3, center=True, min_periods=2).mean().values; vf = pd.Series(vf).rolling(3, center=True, min_periods=2).mean().values
    sp = np.hypot(vl, vf)
    for q in (-1.5, -1.0, -0.7, -0.5, -0.3, -0.15):
        f[f"ru2_vl_{q}"], f[f"ru2_vf_{q}"], f[f"ru2_sp_{q}"] = vl[gi(q)], vf[gi(q)], sp[gi(q)]
    angs = {}
    for w0, w1 in ((-2.0, -1.0), (-1.0, -0.5), (-0.5, -0.2), (-0.3, 0.0)):
        dl, df = kl[gi(w1)] - kl[gi(w0)], kf[gi(w1)] - kf[gi(w0)]
        an = np.arctan2(dl, df); angs[(w0, w1)] = an
        f[f"ru2_ang_sin_{w0}"], f[f"ru2_ang_cos_{w0}"] = np.sin(an), np.cos(an)
    f["ru2_turn_1"] = float(np.angle(np.exp(1j * (angs[(-0.5, -0.2)] - angs[(-1.0, -0.5)]))))
    f["ru2_turn_2"] = float(np.angle(np.exp(1j * (angs[(-0.3, 0.0)] - angs[(-2.0, -1.0)]))))
    sel = np.isfinite(kl)
    if sel.sum() >= 6:                                  # signed deviation of the path from the straight start -> anchor line
        i0 = np.where(sel)[0][0]; p0 = np.array([kl[i0], kf[i0]]); d = -p0; L = np.linalg.norm(d)
        if L > 0.3:
            n_ = np.array([-d[1], d[0]]) / L; dev = (np.c_[kl[:ia + 1], kf[:ia + 1]] - p0) @ n_
            f["ru2_dev_max"], f["ru2_dev_mean"] = float(np.nanmax(np.abs(dev))) * np.sign(np.nanmean(dev)), float(np.nanmean(dev))
    m = (GRID > -2.5) & (GRID < -0.2) & np.isfinite(sp)
    if m.sum() >= 6:
        s_ = sp[m]; tm = GRID[m]
        f.update(ru2_vmax=s_.max(), ru2_vmin=s_.min(), ru2_vmean=s_.mean(), ru2_vstd=s_.std(), ru2_t_vmax=tm[np.argmax(s_)],
                 ru2_t_vmin=tm[np.argmin(s_)], ru2_slow=float((s_ < 0.3 * s_.max()).mean()),
                 ru2_nmin=float(((s_[1:-1] < s_[:-2]) & (s_[1:-1] < s_[2:]) & (s_[1:-1] < 0.6 * s_.max())).sum()))
        late, early = tm > -0.8, tm <= -0.8
        if late.any() and early.any():
            f["ru2_decel"] = s_[late].mean() - s_[early].mean()
    f["ru2_wf"], f["ru2_wp"], f["ru2_wph"] = rhythm(wdt["k"] / hk)                       # leg spread (box width)
    f["ru2_bf"], f["ru2_bp"], f["ru2_bph"] = rhythm(P["k"][:, 3] / hk)                   # head bounce (box top)
    f["ru2_wh_end"] = wdt["k"][gi(0.0)] / hk if np.isfinite(wdt["k"][gi(0.0)]) else np.nan
    for w0, w1 in ((-1.0, -0.5), (-0.5, -0.2), (-0.2, 0.0), (-0.1, 0.0), (-0.5, 0.0)):
        f[f"ru2_gl_{w0}_{w1}"] = gl[gi(w1)] - gl[gi(w0)]; f[f"ru2_gf_{w0}_{w1}"] = gf[gi(w1)] - gf[gi(w0)]
    f["ru2_g_crouch"] = hgt["g"][gi(0.0)] / hgt["g"][gi(-0.5)] if np.isfinite(hgt["g"][[gi(0.0), gi(-0.5)]]).all() else np.nan
    f["ru2_g_spread"] = (wdt["g"][gi(0.0)] - wdt["g"][gi(-0.3)]) / hg
    f["ru2_g_dip"] = (P["g"][gi(0.0), 3] - P["g"][gi(-0.3), 3]) / hg
    f["ru2_g_vl_end"] = (gl[gi(0.0)] - gl[gi(-0.1)]) / 0.1
    # ----- pitch metres (only if the nearest calibration passes the same sanity check as pitch.py)
    cf = CAL / name
    if cf.exists():
        zc = np.load(cf); n_t = int(z["n_tail"])
        best = None
        for Pm, fi in zip(zc["P"], zc["fidx"]):
            Hg_ = Pm[:, [0, 1, 3]]
            if np.isfinite(Hg_).all():
                fr = N - n_t + int(fi)
                if best is None or fr > best[0]:
                    best = (fr, Hg_)
        if best is not None and cok[best[0]:].all():
            fr, Hg_ = best
            try:
                Hi = np.linalg.inv(Hg_)
                Cinv = np.linalg.inv(C[fr])                                   # last-frame pixels -> frame fr pixels
                def to_pitch(pts):
                    p = pts.copy()
                    if mir:
                        p[:, 0] *= -1
                    q = np.c_[p, np.ones(len(p))] @ Cinv.T; q = q[:, :2] / q[:, 2:3]
                    q = np.c_[q, np.ones(len(q))] @ Hi.T; return q[:, :2] / q[:, 2:3]
                KX, GX = to_pitch(P["k"][:, :2]), to_pitch(P["g"][:, :2])
                sgn = 1.0 if GX[ia, 0] >= 0 else -1.0; mv = -1.0 if mir else 1.0
                ku, kv = 52.5 - sgn * KX[:, 0], mv * sgn * KX[:, 1]; gu, gv = 52.5 - sgn * GX[:, 0], mv * sgn * GX[:, 1]
                ok = bool(-2.5 < gu[ia] < 5.0 and 6.0 < ku[ia] < 16.0 and abs(kv[ia]) < 6.0)
                f["ru2_pc_ok"] = float(ok)
                if ok:
                    for q in (-2.0, -1.5, -1.0, -0.5, -0.3):
                        f[f"ru2_pc_du_{q}"], f[f"ru2_pc_dv_{q}"] = ku[gi(q)] - ku[ia], kv[gi(q)] - kv[ia]
                    for w0, w1 in ((-1.5, -0.5), (-0.5, -0.2)):
                        du, dv = ku[gi(w1)] - ku[gi(w0)], kv[gi(w1)] - kv[gi(w0)]; an = np.arctan2(dv, -du)
                        f[f"ru2_pc_ang_sin_{w0}"], f[f"ru2_pc_ang_cos_{w0}"] = np.sin(an), np.cos(an)
                        f[f"ru2_pc_speed_{w0}"] = float(np.hypot(du, dv) / (w1 - w0))
                    f["ru2_pc_k0_v"], f["ru2_pc_k0_u"] = kv[ia], ku[ia]
                    for w0 in (-0.5, -0.2, -0.1):
                        f[f"ru2_pc_gdv_{w0}"] = gv[gi(0.0)] - gv[gi(w0)]
                    f["ru2_pc_g_u"], f["ru2_pc_g_v"] = gu[gi(0.0)], gv[gi(0.0)]
            except np.linalg.LinAlgError:
                pass
    # ----- sequence for the GRU: last 2.5 s (51 steps)
    sl = slice(gi(-2.5), None)
    S = np.stack([kl, kf, vl, vf, wdt["k"] / hk, gl, gf, wdt["g"] / hg, (hgt["g"] / hg) - 1.0,
                  np.isfinite(kl).astype(float), np.isfinite(gl).astype(float)], 1)[sl]
    return f, np.nan_to_num(S, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def stage_feat():
    if RU2.exists() and SEQF.exists():
        log("feat: exists, skip"); return
    clips = ALL[:30] if QUICK else ALL
    rows, seqs, nerr = {}, {}, 0
    for i, clip in enumerate(clips):
        try:
            rows[clip], s = clip_runup(clip)
            if s is not None:
                seqs[clip] = s
        except Exception:
            rows[clip] = {}; nerr += 1
            if nerr <= 3:
                traceback.print_exc()
        if (i + 1) % 250 == 0 or i == len(clips) - 1:
            log(f"feat: {i + 1}/{len(clips)}")
    RF = pd.DataFrame.from_dict(rows, orient="index").reindex(ALL)
    log(f"feat: run-up ok {int(RF['ru2_ok'].fillna(0).sum())}/{len(ALL)} | pitch ok {int(RF.get('ru2_pc_ok', pd.Series(0)).fillna(0).sum())} | errors {nerr} | features {RF.shape}")
    log("feat: seconds tracked back", RF["ru2_span"].describe().round(2).to_dict() if "ru2_span" in RF else {})
    P_ = RF.reindex(PUB)
    for c, y, lab in [("ru2_ang_sin_-0.5", YK, "approach angle -0.5..-0.2 s (sin) by KICK label"),
                      ("ru2_ang_sin_-1.0", YK, "approach angle -1.0..-0.5 s (sin) by KICK label"),
                      ("ru2_pc_ang_sin_-1.5", YK, "approach angle in metres (sin) by KICK label"),
                      ("ru2_dev_mean", YK, "path bend (+ = curves to the keeper's left of the axis) by KICK label"),
                      ("ru2_gl_-0.2_0.0", YG, "keeper lateral step last 0.2 s by KEEPER label"),
                      ("ru2_pc_gdv_-0.2", YG, "keeper lateral step last 0.2 s in metres by KEEPER label")]:
        if c in P_:
            log(f"  sanity {lab}: " + str(pd.Series(P_[c].values).groupby(y).agg(["mean", "count"]).round(3).to_dict("index")))
    RF.to_pickle(RU2)
    D = 11; X = np.zeros((len(ALL), 51, D), np.float32)
    for i, c in enumerate(ALL):
        if c in seqs:
            X[i] = seqs[c]
    np.savez_compressed(SEQF, X=X, clips=np.array(ALL))


def stage_mod():
    RF = pd.read_pickle(RU2)
    F = pd.read_pickle(CACHE / "feats_pose_v2hq.pkl").join(RF)
    X, Xq = F.loc[PUB].values.astype(float), F.loc[PRIV].values.astype(float)
    build_member("pose_v2hq_ru2_b5", lambda b: lgbm(b), X, Xq, NB(5))
    build_member("div_et_ru2", ET, X, Xq, NB(3))
    A = FOOT.to_frame().join(RF)
    build_member("ru2_only", lambda b: lgbm(b), A.loc[PUB].values.astype(float), A.loc[PRIV].values.astype(float), NB(3))
    try:
        cols = list(F.columns)
        for t, y in (("kick", YK), ("gk", YG)):
            imp = lgbm().fit(X, y).booster_.feature_importance("gain"); top = [cols[i] for i in np.argsort(-imp)[:50]]
            log(f"run-up features among top-50 {t} features: {sum(c.startswith('ru2_') for c in top)} | {[c for c in top if c.startswith('ru2_')][:10]}")
    except Exception:
        traceback.print_exc()


# ------------------------------------------------------------------------------------------------ GRU
def stage_gru():
    name = "ru2_gru"
    if (MDIR / f"{name}.pkl").exists():
        log(f"{name}: exists, skip"); return
    import torch, torch.nn as nn, torch.nn.functional as Fn
    torch.set_num_threads(NJ)
    z = np.load(SEQF); idx = {c: i for i, c in enumerate(z["clips"])}; XA = z["X"]
    X, Xq = XA[[idx[c] for c in PUB]], XA[[idx[c] for c in PRIV]]
    fp, fq = FOOT.loc[PUB].values.astype(np.float32), FOOT.loc[PRIV].values.astype(np.float32)
    YKi, YGi = np.array([K.index(s) for s in YK]), np.array([G.index(s) for s in YG])
    KSW, GSW = np.array([2, 1, 0]), np.array([1, 0, 2])
    LAT = [0, 2, 5]                                                     # lateral channels: negate when mirrored
    EPOCHS, NBAG = (3, 1) if QUICK else (60, 3)
    D = X.shape[2]

    def flip(x):
        x = x.copy(); x[:, :, LAT] *= -1; return x

    class Net(nn.Module):
        def __init__(self, H=32):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Dropout(0.2))
            self.rnn = nn.GRU(H, H, batch_first=True, bidirectional=True)
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * H + 1, 6))
        def forward(self, x, foot):
            h, _ = self.rnn(self.inp(x)); o = self.head(torch.cat([h[:, -1], h.mean(1), foot[:, None]], 1)); return o[:, :3], o[:, 3:]

    def train_predict(Xtr, ktr, gtr, ftr, Xte, fte, seed):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        both = np.concatenate([Xtr, flip(Xtr)]).reshape(-1, D); mu, sd = both.mean(0), both.std(0) + 1e-3
        norm = lambda a: torch.from_numpy(((a - mu) / sd).astype(np.float32))
        net = Net(); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
        bs = 64; steps = EPOCHS * int(np.ceil(len(Xtr) / bs))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.15)
        for ep in range(EPOCHS):
            net.train(); perm = rng.permutation(len(Xtr))
            for s in range(0, len(perm), bs):
                b = perm[s:s + bs]; xb = Xtr[b].copy(); fl = rng.random(len(b)) < 0.5
                if fl.any():
                    xb[fl] = flip(xb[fl])
                xb = xb + rng.normal(0, 0.02, xb.shape).astype(np.float32)
                kb = np.where(fl, KSW[ktr[b]], ktr[b]); gb = np.where(fl, GSW[gtr[b]], gtr[b]); fb = np.where(fl, 1 - ftr[b], ftr[b])
                lk, lg = net(norm(xb), torch.tensor(fb, dtype=torch.float32))
                loss = 0.7 * Fn.cross_entropy(lk, torch.tensor(kb), label_smoothing=0.05) + 0.3 * Fn.cross_entropy(lg, torch.tensor(gb), label_smoothing=0.05)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        net.eval()
        with torch.no_grad():
            ft = torch.tensor(fte, dtype=torch.float32)
            k1, g1 = net(norm(Xte), ft); k2, g2 = net(norm(flip(Xte)), 1 - ft)
            pk = (k1.softmax(1).numpy() + k2.softmax(1).numpy()[:, KSW]) / 2
            pg = (g1.softmax(1).numpy() + g2.softmax(1).numpy()[:, GSW]) / 2
        return pk, pg

    try:
        oof = {}
        for s in SEEDS:
            fold = make_folds(pub, 5, s); pk, pg = np.zeros((len(X), 3)), np.zeros((len(X), 3))
            for k in range(5):
                tr, va = np.where(fold != k)[0], np.where(fold == k)[0]
                res = [train_predict(X[tr], YKi[tr], YGi[tr], fp[tr], X[va], fp[va], 100 * s + 10 * k + b) for b in range(NBAG)]
                pk[va] = np.mean([r[0] for r in res], 0); pg[va] = np.mean([r[1] for r in res], 0)
                log(f"[{name}] seed {s} fold {k} done")
            oof[s] = {"k": pk, "g": pg}
        res = [train_predict(X, YKi, YGi, fp, Xq, fq, 1000 + b) for b in range(NBAG)]
        save_member(name, oof, {"k": np.mean([r[0] for r in res], 0), "g": np.mean([r[1] for r in res], 0)})
    except Exception:
        log(f"{name} FAILED"); traceback.print_exc(); sys.stdout.flush()


# ------------------------------------------------------------------------------------------------ blend (rule fixed in advance)
C4 = ["pose_v1", "pose_v1hq", "pose_v2b5", "pose_v2hqb5"]
CANDS = {"C4": C4, "C4_ru2": C4 + ["pose_v2hq_ru2_b5", "div_et_ru2"], "C4_ru2_gru": C4 + ["pose_v2hq_ru2_b5", "div_et_ru2", "ru2_gru"]}

def stage_blend():
    M = {}
    for n in sorted({m for v in CANDS.values() for m in v} | {"ru2_only"}):
        p = MDIR / f"{n}.pkl"
        if p.exists():
            with open(p, "rb") as f:
                M[n] = pickle.load(f)
    lines = []
    def say(s=""):
        log(s); lines.append(s)
    cands = {c: ms for c, ms in CANDS.items() if all(m in M for m in ms)}
    for c in CANDS:
        if c not in cands:
            say(f"candidate {c}: SKIPPED (missing members)")
    assert "C4" in cands
    def hits(ms, s):
        pk = np.mean([M[m]["oof"][s]["k"] for m in ms], 0); pg = np.mean([M[m]["oof"][s]["g"] for m in ms], 0)
        return np.array(K)[pk.argmax(1)] == YK, np.array(G)[pg[:, :2].argmax(1)] == YG
    sc = lambda h, msk=slice(None): 0.7 * h[0][msk].mean() + 0.3 * h[1][msk].mean()
    for m in ("ru2_only", "pose_v2hq_ru2_b5", "div_et_ru2", "ru2_gru", "pose_v2hqb5"):
        if m in M:
            r = [sc(hits([m], s)) for s in SEEDS]; kk = [hits([m], s)[0].mean() for s in SEEDS]; gg = [hits([m], s)[1].mean() for s in SEEDS]
            say(f"  {m:18s} {np.mean(r):.4f} +/- {np.std(r):.4f} | kick {np.mean(kk):.4f} gk {np.mean(gg):.4f}")
    H = {c: {s: hits(ms, s) for s in SEEDS} for c, ms in cands.items()}
    base = np.array([sc(H["C4"][s]) for s in SEEDS]); passed = {}
    say("===== candidates fixed in advance, paired per seed vs C4 =====")
    for c in cands:
        v = np.array([sc(H[c][s]) for s in SEEDS]); g = v - base
        ok = c != "C4" and g.mean() >= MIN_GAIN and g.min() > 0
        if ok:
            passed[c] = g.mean()
        say(f"  {c:11s} {v.mean():.4f} +/- {v.std():.4f} | gain {g.mean():+.4f} (seeds {' '.join(f'{x:+.4f}' for x in g)}){'  <- passes rules 1+2' if ok else ''}")
    nest, picks = [], []
    for s in SEEDS:
        fold = make_folds(pub, 5, s); ck, cg = np.zeros(len(pub), bool), np.zeros(len(pub), bool)
        for k in range(5):
            inn, out = fold != k, fold == k
            b = sc(H["C4"][s], inn); best, bg = "C4", 0.0
            for c in cands:
                g = sc(H[c][s], inn) - b
                if c != "C4" and g >= MIN_GAIN and g > bg:
                    best, bg = c, g
            picks.append(best); ck[out], cg[out] = H[best][s][0][out], H[best][s][1][out]
        nest.append(0.7 * ck.mean() + 0.3 * cg.mean())
    gn = np.array(nest) - base
    say(f"nested CV of the choice: {np.mean(nest):.4f} vs C4 {base.mean():.4f} | gain {gn.mean():+.4f} (seeds {' '.join(f'{x:+.4f}' for x in gn)}) | inner picks {pd.Series(picks).value_counts().to_dict()}")
    winner = max(passed, key=passed.get) if (passed and gn.mean() > 0) else "C4"
    say(f"DECISION: {winner}" + ("" if winner != "C4" else "  (no candidate passed all three rules - keep C4)"))
    def write(ms, path):
        pk = np.mean([M[m]["priv"]["k"] for m in ms], 0); pg = np.mean([M[m]["priv"]["g"] for m in ms], 0)
        sub = TMPL.copy(); sub["kick_direction"] = canon(np.array(K)[pk.argmax(1)], MQ)
        sub["goalkeeper_direction"] = canon(np.array(G)[pg[:, :2].argmax(1)], MQ); sub["goal_outcome"] = "goal"
        assert len(sub) == 900 and sub.notna().all().all(); sub.to_csv(path, index=False); return sub
    a = write(cands["C4"], OUT / f"{'quick_' if QUICK else ''}sub_B_C4.csv")
    if winner != "C4":
        w = write(cands[winner], OUT / f"{'quick_' if QUICK else ''}sub_B_{winner}.csv")
        say(f"wrote out/sub_B_{winner}.csv | vs C4: kick differs {int((w['kick_direction'] != a['kick_direction']).sum())}/900, "
            f"keeper differs {int((w['goalkeeper_direction'] != a['goalkeeper_direction']).sum())}/900")
    (OUT / f"runup2_summary{TAG}.txt").write_text("\n".join(lines) + "\n")


STAGES = {"feat": stage_feat, "mod": stage_mod, "gru": stage_gru, "blend": stage_blend}
log(f"start | quick={QUICK} | threads={NJ} | stages={args.stages}")
for st_ in args.stages.split(","):
    log(f"========== stage {st_} ==========")
    try:
        STAGES[st_]()
    except Exception:
        log(f"stage {st_} FAILED"); traceback.print_exc(); sys.stdout.flush()
log("ALL DONE")
