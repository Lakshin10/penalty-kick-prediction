"""Score averages of saved OOF probabilities (v1 / v1hq / v2 / v2hq, same folds, 3 seeds) on the new metric
(0.7 kick + 0.3 keeper), then refit the best combination on all public clips and write out/sub_ens.csv."""
import warnings
import numpy as np, pandas as pd, lightgbm as lgb
from paths import CACHE, OUT, DATA
from common import load
warnings.filterwarnings("ignore")

pub, prv, _ = load()
geo = pd.read_csv(CACHE / "geometry.csv").set_index("clip")
SW = {"left": "right", "right": "left"}
K, G = ["left", "middle", "right"], ["left", "right", "stands in the middle"]
canon = lambda labels, m: np.array([SW.get(s, s) if mm else s for s, mm in zip(labels, m)])
mp = geo.loc[pub["clip"], "dx"].values < 0
yk, yg = canon(pub["kick_direction"], mp), canon(pub["goalkeeper_direction"], mp)

o = {n: pd.read_pickle(CACHE / f) for n, f in [("v1", "oof_pose_v1.pkl"), ("v1hq", "oof_pose_v1hq.pkl"),
                                                ("v2", "oof_pose_v2.pkl"), ("v2hq", "oof_pose_v2hq.pkl")]}
MEMBERS = {"v1": lambda s: o["v1"][s]["lgbm"], "v1hq": lambda s: o["v1hq"][s]["lgbm"],
           "v2b": lambda s: o["v2"][s]["v2_bag5"], "v2hqb": lambda s: o["v2hq"][s]["v2_bag5"]}
COMBOS = [["v1"], ["v1hq"], ["v2b"], ["v2hqb"], ["v2b", "v2hqb"], ["v1hq", "v2hqb"],
          ["v1", "v1hq", "v2b", "v2hqb"]]

def score(pk, pg):
    ak = float(np.mean(np.array(K)[pk.argmax(1)] == yk)); ag = float(np.mean(np.array(G)[pg[:, :2].argmax(1)] == yg))
    return ak, ag, 0.7 * ak + 0.3 * ag

rows = []
for c in COMBOS:
    for s in (0, 1, 2):
        pk = np.mean([MEMBERS[m](s)["k"] for m in c], 0); pg = np.mean([MEMBERS[m](s)["g"] for m in c], 0)
        ak, ag, sc = score(pk, pg); rows.append(dict(combo="+".join(c), seed=s, kick=ak, gk=ag, score=sc))
R = pd.DataFrame(rows)
base = R[R.combo == "v1"].set_index("seed").score
R["gain_vs_v1"] = R.apply(lambda r: r.score - base[r.seed], axis=1)
T = R.groupby("combo")[["kick", "gk", "score", "gain_vs_v1"]].agg(["mean", "std"]).round(4).sort_values(("score", "mean"))
print("===== OOF averages, new metric (foot rule 0.5205) =====\n", T.to_string(), flush=True)
best = T[("score", "mean")].idxmax().split("+"); print("best combo:", best, flush=True)

FEATS = {"v1": "feats_pose_v1.pkl", "v1hq": "feats_pose_v1hq.pkl", "v2b": "feats_pose_v2.pkl", "v2hqb": "feats_pose_v2hq.pkl"}
NBAG = {"v1": 1, "v1hq": 1, "v2b": 5, "v2hqb": 5}
def lgbm(seed):
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=25, colsample_bytree=0.3,
                              subsample=0.8, subsample_freq=1, reg_lambda=5.0, random_state=seed, verbose=-1)
def fitp(X, y, Xq, C, seed):
    m = lgbm(seed).fit(X, y); p = m.predict_proba(Xq)
    out = np.zeros((len(Xq), len(C))); out[:, [C.index(c) for c in m.classes_]] = p; return out

tmpl = pd.read_csv(DATA / "submission_template.csv")[["clip"]]
mq = geo.loc[tmpl["clip"], "dx"].values < 0
PK, PG = [], []
for m in best:
    F = pd.read_pickle(CACHE / FEATS[m]); X = F.loc[pub["clip"]].values.astype(float); Xq = F.loc[tmpl["clip"]].values.astype(float)
    PK.append(np.mean([fitp(X, yk, Xq, K, s) for s in range(NBAG[m])], 0))
    PG.append(np.mean([fitp(X, yg, Xq, G, s) for s in range(NBAG[m])], 0))
    print("fitted", m, flush=True)
pk, pg = np.mean(PK, 0), np.mean(PG, 0)
tmpl["kick_direction"] = canon(np.array(K)[pk.argmax(1)], mq)
tmpl["goalkeeper_direction"] = canon(np.array(G)[pg[:, :2].argmax(1)], mq)
tmpl["goal_outcome"] = "goal"
tmpl.to_csv(OUT / "sub_ens.csv", index=False)
np.savez(CACHE / "priv_ens.npz", pk=pk, pg=pg, clips=np.array(tmpl["clip"]), mirrored=mq)
print("wrote out/sub_ens.csv |", tmpl["kick_direction"].value_counts().to_dict(), tmpl["goalkeeper_direction"].value_counts().to_dict())
