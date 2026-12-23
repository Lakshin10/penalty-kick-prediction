"""Track A v2: v1 features + angles relative to the kicker->keeper axis (plant / kicking foot), end-of-clip
velocities, more raw keypoint steps, keypoint confidences, role-selection confidence, keeper lateral shift.
Same source-grouped CV (3 seeds): v1 vs v2 vs v2 bagged over 5 LightGBM seeds; goal-outcome check; error analysis."""
import sys, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from tqdm import tqdm
from paths import CACHE, OUT, DATA
from common import load, make_folds
warnings.filterwarnings("ignore")

pub, prv, _ = load()
geo = pd.read_csv(CACHE / "geometry.csv").set_index("clip")
RS = pd.read_csv(CACHE / "role_summary.csv").set_index("clip")
F1 = pd.read_pickle(CACHE / "feats_pose_v1hq.pkl")
SW = {"left": "right", "right": "left"}
K, G, O = ["left", "middle", "right"], ["left", "right", "stands in the middle"], ["goal", "no_goal"]
PERM = np.arange(133)
for a_, b_ in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]:
    PERM[a_], PERM[b_] = b_, a_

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

def lat_fwd(v, a):
    n = np.array([-a[1], a[0]])
    return v @ n, v @ a

def clip_extra(clip):
    m = bool(geo.loc[clip, "dx"] < 0)
    z = np.load(CACHE / "pose_hq" / clip.replace(".mp4", ".npz"))
    kp, sc, bx, fidx, Wd = z["kp"].astype(float), z["sc"].astype(float), z["bx"].astype(float), z["fidx"], float(z["W"])
    cam = camera_shift(clip, fidx)
    kp = kp - cam[:, None, None, :]; bx = bx - np.concatenate([cam, cam], 1)[:, None, :]
    kp[sc < 0.3] = np.nan
    if m:
        kp[..., 0] = Wd - kp[..., 0]; kp = kp[:, :, PERM]; sc = sc[:, :, PERM]
        bx = bx[..., [2, 1, 0, 3]]; bx[..., [0, 2]] = Wd - bx[..., [0, 2]]
    hk = np.nanmedian(bx[:, 0, 3] - bx[:, 0, 1]); hg = np.nanmedian(bx[:, 1, 3] - bx[:, 1, 1])
    kc, gc = (bx[:, 0, :2] + bx[:, 0, 2:]) / 2, (bx[:, 1, :2] + bx[:, 1, 2:]) / 2
    ax = gc[-1] - kc[-1]; a = ax / (np.linalg.norm(ax) + 1e-9)
    right_c = F1.loc[clip, "foot_right_c"] == 1
    plant, kick = ((17, 19, 15, 13), (20, 22, 16, 14)) if right_c else ((20, 22, 16, 14), (17, 19, 15, 13))  # toe, heel, ankle, knee
    Kp, Gp = kp[:, 0], kp[:, 1]
    hc = (Kp[:, 11] + Kp[:, 12]) / 2; shc = (Kp[:, 5] + Kp[:, 6]) / 2
    f = {}
    vec = {"hip": Kp[:, 12] - Kp[:, 11], "sho": Kp[:, 6] - Kp[:, 5], "torso": shc - hc, "head": Kp[:, 0] - shc,
           "plant_foot": Kp[:, plant[0]] - Kp[:, plant[1]], "kick_foot": Kp[:, kick[0]] - Kp[:, kick[1]],
           "plant_shin": Kp[:, plant[2]] - Kp[:, plant[3]], "kick_shin": Kp[:, kick[2]] - Kp[:, kick[3]]}
    for name, v in vec.items():
        l, fw = lat_fwd(v, a); ang = np.arctan2(l, fw)
        for t in (9, 10, 11, 12):
            f[f"x_{name}_sin_{t}"], f[f"x_{name}_cos_{t}"] = np.sin(ang[t]), np.cos(ang[t])
        f[f"x_{name}_dang"] = float(np.angle(np.exp(1j * (ang[12] - ang[10]))))
    pts = {"hipc": hc, "plant_ank": Kp[:, plant[2]], "kick_ank": Kp[:, kick[2]], "kick_toe": Kp[:, kick[0]],
           "plant_toe": Kp[:, plant[0]], "lwri": Kp[:, 9], "rwri": Kp[:, 10], "nose": Kp[:, 0]}
    for name, p in pts.items():
        if name != "hipc":
            l, fw = lat_fwd(p[12] - hc[12], a); f[f"x_{name}_lat"], f[f"x_{name}_fwd"] = l / hk, fw / hk
        l2, f2 = lat_fwd(p[12] - p[10], a); l1, f1 = lat_fwd(p[12] - p[11], a)
        f[f"x_{name}_vlat2"], f[f"x_{name}_vfwd2"], f[f"x_{name}_vlat1"], f[f"x_{name}_vfwd1"] = l2 / hk, f2 / hk, l1 / hk, f1 / hk
    for t in (11, 12):
        for j in range(17, 23):
            f[f"x_kconf{j}_{t}"] = sc[t, 0, j]
    f["x_kconf_body"], f["x_gconf_body"] = sc[12, 0, :17].mean(), sc[12, 1, :17].mean()
    for r, ts, pre, h in ((0, (9, 10), "k", hk), (1, (10, 11), "g", hg)):
        hcr = (kp[:, r, 11] + kp[:, r, 12]) / 2; P = (kp[:, r, :23] - hcr[:, None]) / h
        for t in ts:
            for j in range(23):
                f[f"x_{pre}{j}x_{t}"], f[f"x_{pre}{j}y_{t}"] = P[t, j, 0], P[t, j, 1]
    gh = (Gp[:, 11] + Gp[:, 12]) / 2
    for name, p in (("g_hipc", gh), ("g_lank", Gp[:, 15]), ("g_rank", Gp[:, 16]), ("g_lwri", Gp[:, 9]), ("g_rwri", Gp[:, 10])):
        for t0 in (4, 8, 10):
            f[f"x_{name}_dlat_{t0}"] = lat_fwd(p[12] - p[t0], a)[0] / hg
    l, fw = lat_fwd(Gp[:, 12] - Gp[:, 11], a); ang = np.arctan2(l, fw)
    f["x_g_hip_sin"], f["x_g_hip_cos"] = np.sin(ang[12]), np.cos(ang[12])
    f["x_g_ank_sep_lat"] = lat_fwd(Gp[12, 16] - Gp[12, 15], a)[0] / hg
    f["x_kicker_p"], f["x_keeper_p"] = RS.loc[clip, "kicker_p"], RS.loc[clip, "keeper_p"]
    return f

clips = list(pub["clip"]) + list(prv["clip"])
X2 = pd.DataFrame.from_dict({c: clip_extra(c) for c in tqdm(clips, file=sys.stderr)}, orient="index")
F2 = F1.join(X2); F2.to_pickle(CACHE / "feats_pose_v2hq.pkl")
print("features v1", F1.shape, "-> v2", F2.shape, flush=True)

canon = lambda labels, m: np.array([SW.get(s, s) if mm else s for s, mm in zip(labels, m)])
mp = geo.loc[pub["clip"], "dx"].values < 0
yk, yg = canon(pub["kick_direction"], mp), canon(pub["goalkeeper_direction"], mp)
yo = pub["goal_outcome"].values.astype(str); goal_acc = float(np.mean(yo == "goal"))
X1, X2p = F1.loc[pub["clip"]].values.astype(float), F2.loc[pub["clip"]].values.astype(float)

def lgbm(seed=0):
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=25, colsample_bytree=0.3,
                              subsample=0.8, subsample_freq=1, reg_lambda=5.0, random_state=seed, verbose=-1)
def fitp(X, y, Xv, C, seed=0):
    m = lgbm(seed).fit(X, y); p = m.predict_proba(Xv)
    out = np.zeros((len(Xv), len(C))); out[:, [C.index(c) for c in m.classes_]] = p; return out

res, keep = [], {}
for seed in (0, 1, 2):
    fold = make_folds(pub, 5, seed)
    P = {n: {"k": np.zeros((len(X1), 3)), "g": np.zeros((len(X1), 3))} for n in ("v1", "v2", "v2_bag5")}
    Po = np.zeros((len(X1), 2))
    for k in range(5):
        tr, va = fold != k, fold == k
        P["v1"]["k"][va], P["v1"]["g"][va] = fitp(X1[tr], yk[tr], X1[va], K), fitp(X1[tr], yg[tr], X1[va], G)
        bk = [fitp(X2p[tr], yk[tr], X2p[va], K, s) for s in range(5)]
        bg = [fitp(X2p[tr], yg[tr], X2p[va], G, s) for s in range(5)]
        P["v2"]["k"][va], P["v2"]["g"][va] = bk[0], bg[0]
        P["v2_bag5"]["k"][va], P["v2_bag5"]["g"][va] = np.mean(bk, 0), np.mean(bg, 0)
        Po[va] = fitp(X2p[tr], yo[tr], X2p[va], O)
        print(f"seed {seed} fold {k} done", flush=True)
    for n, p in P.items():
        ak = float(np.mean(np.array(K)[p["k"].argmax(1)] == yk)); ag = float(np.mean(np.array(G)[p["g"][:, :2].argmax(1)] == yg))
        res.append(dict(seed=seed, model=n, kick=ak, gk=ag, score=0.7 * ak + 0.3 * ag))
    res.append(dict(seed=seed, model="goal_model_acc", kick=np.nan, gk=np.nan, score=float(np.mean(np.array(O)[Po.argmax(1)] == yo))))
    keep[seed] = P
    print(f"seed {seed} done", flush=True)
R = pd.DataFrame(res).groupby("model")[["kick", "gk", "score"]].agg(["mean", "std"]).round(4)
print(f"\n===== source-grouped 5-fold x 3 seeds (always-goal accuracy {goal_acc:.4f}) =====\n", R.to_string())
pd.to_pickle(keep, CACHE / "oof_pose_v2hq.pkl")

P0 = keep[0]["v2_bag5"]; ok = np.array(K)[P0["k"].argmax(1)] == yk
E = F2.loc[pub["clip"]].assign(kick_ok=ok, gk_ok=np.array(G)[P0["g"][:, :2].argmax(1)] == yg)
print("\n===== error analysis (v2_bag5, seed 0) =====")
for col, bins in [("kicker_px", [0, 60, 80, 100, 130, 1000]), ("x_kicker_p", [0, 0.9, 0.98, 0.993, 1.01]),
                  ("x_kconf_body", [0, 0.4, 0.6, 0.8, 5])]:
    print(E.groupby(pd.cut(E[col], bins), observed=True)[["kick_ok", "gk_ok"]].agg(["mean", "size"]).round(3).to_string(), "\n")
for col in ["height_px", "female", "fps"]:
    print(E.groupby(col)[["kick_ok", "gk_ok"]].agg(["mean", "size"]).round(3).to_string(), "\n")

imp = lgbm().fit(X2p, yk).booster_.feature_importance("gain")
print("top kick features v2:", list(F2.columns[np.argsort(-imp)[:25]]))

sc_ = R[("score", "mean")]
if sc_["v2_bag5"] - sc_["v1"] > 0.005:
    tmpl = pd.read_csv(DATA / "submission_template.csv")[["clip"]]
    Xq = F2.loc[tmpl["clip"]].values.astype(float); mq = geo.loc[tmpl["clip"], "dx"].values < 0
    pk = np.mean([fitp(X2p, yk, Xq, K, s) for s in range(5)], 0); pg = np.mean([fitp(X2p, yg, Xq, G, s) for s in range(5)], 0)
    tmpl["kick_direction"] = canon(np.array(K)[pk.argmax(1)], mq)
    tmpl["goalkeeper_direction"] = canon(np.array(G)[pg[:, :2].argmax(1)], mq)
    tmpl["goal_outcome"] = "goal"
    tmpl.to_csv(OUT / "sub_pose_v2hq.csv", index=False)
    print("\nwrote out/sub_pose_v2hq.csv", tmpl["kick_direction"].value_counts().to_dict())
else:
    print("\nv2 does not beat v1 by > 0.005: no submission written")
