"""Pose + motion features (camera-compensated, mirrored so the keeper is right of the kicker),
source-grouped CV vs the foot rule, then a submission from the best model fit on all public clips."""
import sys, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from paths import CACHE, OUT, DATA
from common import load, make_folds
warnings.filterwarnings("ignore")

pub, prv, _ = load()
geo = pd.read_csv(CACHE / "geometry.csv").set_index("clip")
meta = pd.concat([pub, prv])[["clip", "preferred_foot", "gender", "fps", "resolution"]].set_index("clip")
SW = {"left": "right", "right": "left"}
K, G = ["left", "middle", "right"], ["left", "right", "stands in the middle"]
PERM = np.arange(133)
for a, b in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]:
    PERM[a], PERM[b] = b, a
TV = [0, 4, 8, 10, 11, 12]                       # time steps used for vector features (-0.6 ... 0 s)

def camera_shift(clip, fidx):
    z = np.load(CACHE / "dets" / clip.replace(".mp4", ".npz")); det = z["det"]; n = len(z["t"])
    per = [det[(det[:, 0] == i) & (det[:, 1] == 0) & (det[:, 2] >= 0.3)][:, 3:7] for i in range(n)]
    step = np.zeros((n, 2))
    for i in range(1, n):
        a, b = per[i - 1], per[i]
        if len(a) < 3 or len(b) < 3:
            continue
        ca, cb = (a[:, :2] + a[:, 2:]) / 2, (b[:, :2] + b[:, 2:]) / 2
        d = np.linalg.norm(ca[:, None] - cb[None], axis=2); j = d.argmin(1)
        ok = d[np.arange(len(a)), j] < 0.5 * (a[:, 3] - a[:, 1])
        if ok.sum() >= 3:
            step[i] = np.median(cb[j[ok]] - ca[ok], 0)
    return np.cumsum(step, 0)[fidx]

def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0, n, np.nan)

def role_feats(kp, sc, h, p, n_raw):
    hc = (kp[:, 11] + kp[:, 12]) / 2; sh = (kp[:, 5] + kp[:, 6]) / 2
    vecs = {"hip": kp[:, 12] - kp[:, 11], "sho": kp[:, 6] - kp[:, 5], "torso": sh - hc,
            "lfoot": kp[:, 17] - kp[:, 19], "rfoot": kp[:, 20] - kp[:, 22],
            "lshin": kp[:, 15] - kp[:, 13], "rshin": kp[:, 16] - kp[:, 14],
            "larm": kp[:, 9] - kp[:, 5], "rarm": kp[:, 10] - kp[:, 6], "head": kp[:, 0] - sh}
    out = {}
    for name, v in vecs.items():
        u, L = unit(v), np.linalg.norm(v, axis=-1) / h
        for t in TV:
            out[f"{p}_{name}_ux_{t}"], out[f"{p}_{name}_uy_{t}"], out[f"{p}_{name}_len_{t}"] = u[t, 0], u[t, 1], L[t]
    move = (hc - np.nanmedian(hc[:3], 0)) / h
    for t in range(len(kp)):
        out[f"{p}_mx_{t}"], out[f"{p}_my_{t}"] = move[t, 0], move[t, 1]
    P = (kp[:, :23] - hc[:, None]) / h
    for t in range(len(kp) - n_raw, len(kp)):
        for j in range(23):
            out[f"{p}_k{j}x_{t}"], out[f"{p}_k{j}y_{t}"] = P[t, j, 0], P[t, j, 1]
    out[f"{p}_qbody"], out[f"{p}_qfeet"] = float(np.nanmean(sc[:, :17])), float(np.nanmean(sc[:, 17:23]))
    return out

def clip_feats(clip):
    m = bool(geo.loc[clip, "dx"] < 0)
    f = {"mirrored": float(m)}
    pf = CACHE / "pose_hq" / clip.replace(".mp4", ".npz")
    if not pf.exists():
        return f
    z = np.load(pf)
    kp, sc, bx, fidx, Wd = z["kp"].astype(float), z["sc"].astype(float), z["bx"].astype(float), z["fidx"], float(z["W"])
    cam = camera_shift(clip, fidx)
    kp = kp - cam[:, None, None, :]; bx = bx - np.concatenate([cam, cam], 1)[:, None, :]
    kp[sc < 0.3] = np.nan
    if m:
        kp[..., 0] = Wd - kp[..., 0]; kp = kp[:, :, PERM]; sc = sc[:, :, PERM]
        bx = bx[..., [2, 1, 0, 3]]; bx[..., [0, 2]] = Wd - bx[..., [0, 2]]
    hk = np.nanmedian(bx[:, 0, 3] - bx[:, 0, 1]); hg = np.nanmedian(bx[:, 1, 3] - bx[:, 1, 1])
    f.update(role_feats(kp[:, 0], sc[:, 0], hk, "k", 2)); f.update(role_feats(kp[:, 1], sc[:, 1], hg, "g", 1))
    kc, gc = (bx[:, 0, :2] + bx[:, 0, 2:]) / 2, (bx[:, 1, :2] + bx[:, 1, 2:]) / 2
    ax, run = (gc[-1] - kc[-1]) / hk, (kc[-1] - kc[6]) / hk
    f.update(axis_x=ax[0], axis_y=ax[1], run_x=run[0], run_y=run[1],
             run_cross=(ax[0] * run[1] - ax[1] * run[0]) / (np.linalg.norm(ax) * np.linalg.norm(run) + 1e-6),
             g_shift_x=(gc[-1, 0] - gc[0, 0]) / hg, g_shift_y=(gc[-1, 1] - gc[0, 1]) / hg,
             g_shift_x_late=(gc[-1, 0] - gc[8, 0]) / hg, kicker_px=hk, keeper_px=hg, size_ratio=hg / hk)
    return f

clips = list(pub["clip"]) + list(prv["clip"])
F = pd.DataFrame.from_dict({c: clip_feats(c) for c in tqdm(clips, file=sys.stderr)}, orient="index")
mir = (geo.loc[F.index, "dx"].values < 0)
F["foot_right_c"] = ((meta.loc[F.index, "preferred_foot"].values == "right") != mir).astype(float)
F["female"] = (meta.loc[F.index, "gender"].values == "F").astype(float)
F["fps"] = meta.loc[F.index, "fps"].values.astype(float)
F["height_px"] = [float(str(r).split("x")[1]) for r in meta.loc[F.index, "resolution"]]
F.to_pickle(CACHE / "feats_pose_v1hq.pkl")
print("features:", F.shape, "| clips without pose:", int(F["k_qbody"].isna().sum()))

mp = geo.loc[pub["clip"], "dx"].values < 0
canon = lambda labels, m: np.array([SW.get(s, s) if mm else s for s, mm in zip(labels, m)])
yk, yg = canon(pub["kick_direction"], mp), canon(pub["goalkeeper_direction"], mp)
goal_acc = float((pub["goal_outcome"] == "goal").mean())
X = F.loc[pub["clip"]].values.astype(float)

def lgbm():
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=25,
                              colsample_bytree=0.3, subsample=0.8, subsample_freq=1, reg_lambda=5.0, verbose=-1)
def logreg():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.02, max_iter=5000))
MODELS = {"lgbm": lgbm, "logreg": logreg}

def proba(model, Xtr, ytr, Xva, classes):
    m = model().fit(Xtr, ytr); p = m.predict_proba(Xva)
    out = np.zeros((len(Xva), len(classes))); out[:, [classes.index(c) for c in m.classes_]] = p
    return out

def evaluate(Pk, Pg):
    ak = float(np.mean(np.array(K)[Pk.argmax(1)] == yk)); ag = float(np.mean(np.array(G)[Pg[:, :2].argmax(1)] == yg))
    return ak, ag, 0.7 * ak + 0.3 * ag

foot_c = F.loc[pub["clip"], "foot_right_c"].values == 1
prior_k = np.where(foot_c, "left", "right")
ak0, ag0 = float(np.mean(prior_k == yk)), float(np.mean(prior_k == yg))
print(f"\nfoot rule (canonical frame): kick {ak0:.3f} gk {ag0:.3f} score {0.7 * ak0 + 0.3 * ag0:.4f}")

res, oof = [], {}
for seed in (0, 1, 2):
    fold = make_folds(pub, 5, seed)
    P = {n: {"k": np.zeros((len(X), 3)), "g": np.zeros((len(X), 3))} for n in MODELS}
    for k in range(5):
        tr, va = fold != k, fold == k
        for n, mk in MODELS.items():
            P[n]["k"][va] = proba(mk, X[tr], yk[tr], X[va], K)
            P[n]["g"][va] = proba(mk, X[tr], yg[tr], X[va], G)
    P["blend"] = {t: (P["lgbm"][t] + P["logreg"][t]) / 2 for t in ("k", "g")}
    for n in P:
        ak, ag, s = evaluate(P[n]["k"], P[n]["g"]); res.append(dict(seed=seed, model=n, kick=ak, gk=ag, score=s))
    oof[seed] = P
    print(f"seed {seed} done", flush=True)
R = pd.DataFrame(res)
print("\n===== source-grouped 5-fold x 3 seeds =====")
print(R.groupby("model")[["kick", "gk", "score"]].agg(["mean", "std"]).round(4).to_string())
best = R.groupby("model").score.mean().idxmax(); print("best:", best)
print("\nkick confusion (best, seed 0; rows true, cols pred):")
print(pd.crosstab(pd.Series(yk, name="true"), pd.Series(np.array(K)[oof[0][best]["k"].argmax(1)], name="pred")).to_string())
pd.to_pickle(oof, CACHE / "oof_pose_v1hq.pkl")

imp = lgbm().fit(X, yk).booster_.feature_importance("gain")
print("\ntop kick features:", list(F.columns[np.argsort(-imp)[:20]]))
imp = lgbm().fit(X, yg).booster_.feature_importance("gain")
print("top gk features:", list(F.columns[np.argsort(-imp)[:15]]))

tmpl = pd.read_csv(DATA / "submission_template.csv")[["clip"]]
Xq = F.loc[tmpl["clip"]].values.astype(float); mq = geo.loc[tmpl["clip"], "dx"].values < 0
def final(y, C):
    if best == "blend":
        return (proba(lgbm, X, y, Xq, C) + proba(logreg, X, y, Xq, C)) / 2
    return proba(MODELS[best], X, y, Xq, C)
pk_c, pg_c = np.array(K)[final(yk, K).argmax(1)], np.array(G)[final(yg, G)[:, :2].argmax(1)]
tmpl["kick_direction"] = canon(pk_c, mq); tmpl["goalkeeper_direction"] = canon(pg_c, mq); tmpl["goal_outcome"] = "goal"
assert len(tmpl) == 900 and tmpl.notna().all().all()
tmpl.to_csv(OUT / "sub_pose_v1hq.csv", index=False)
print("\nwrote out/sub_pose_v1hq.csv |", tmpl["kick_direction"].value_counts().to_dict(), tmpl["goalkeeper_direction"].value_counts().to_dict())
