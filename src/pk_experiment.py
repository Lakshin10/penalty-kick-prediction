"""Helpers to continue the experiments the same way we did, without overfitting.

A *member* = out-of-fold (OOF) probabilities for the 1300 public clips on the fixed source-grouped folds
(make_folds(pub, 5, seed), seeds 0, 1, 2) + probabilities for the 900 private clips, saved as cache/members/<name>.pkl:
    {"oof": {seed: {"k": (1300, 3), "g": (1300, 3)}}, "priv": {"k": (900, 3), "g": (900, 3)}}
Kick classes ["left", "middle", "right"], keeper classes ["left", "right", "stands in the middle"], all in the
CANONICAL (mirrored) frame: clips with geometry dx < 0 are mirrored so the keeper is right of the kicker.

The current best (LB 0.77222, CV 0.7504) is C4 = equal average of pose_v1, pose_v1hq, pose_v2b5, pose_v2hqb5.

RULE (fix the candidate list BEFORE looking at results): an equal-weight candidate replaces C4 only if
  (1) mean paired gain over the 3 seeds >= +0.003, (2) gain > 0 in every seed,
  (3) nested CV of the whole choice (picked on 4 folds' labels, scored on the 5th) beats C4.
No weight tuning, no stacking, no choosing by leaderboard."""
import pickle
import numpy as np, pandas as pd, lightgbm as lgb
from paths import CACHE, OUT, DATA
from common import load, make_folds

SEEDS = (0, 1, 2)
MIN_GAIN = 0.003
SW = {"left": "right", "right": "left"}
K, G = ["left", "middle", "right"], ["left", "right", "stands in the middle"]
C4 = ["pose_v1", "pose_v1hq", "pose_v2b5", "pose_v2hqb5"]
MDIR = CACHE / "members"

pub, prv, _ = load()
geo = pd.read_csv(CACHE / "geometry.csv").set_index("clip")
TMPL = pd.read_csv(DATA / "submission_template.csv")[["clip"]]
PUB, PRIV = list(pub["clip"]), list(TMPL["clip"])
MP, MQ = geo.loc[PUB, "dx"].values < 0, geo.loc[PRIV, "dx"].values < 0


def canon(labels, m):
    return np.array([SW.get(s, s) if mm else s for s, mm in zip(labels, m)])


YK, YG = canon(pub["kick_direction"], MP), canon(pub["goalkeeper_direction"], MP)


def lgbm(seed=0, **kw):
    """The LightGBM settings used by every pose member."""
    p = dict(n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=25, colsample_bytree=0.3,
             subsample=0.8, subsample_freq=1, reg_lambda=5.0, random_state=seed, verbose=-1)
    p.update(kw)
    return lgb.LGBMClassifier(**p)


def extra_trees(seed=0):
    return lgbm(seed, extra_trees=True, colsample_bytree=0.5, n_estimators=900, learning_rate=0.03)


def features(*pickles, extra=None):
    """Join feature pickles from cache/ (e.g. 'feats_pose_v2hq.pkl') and an optional extra DataFrame (index = clip).
    Returns X (public, 1300 rows in label order), Xq (private, template order), column names."""
    F = pd.read_pickle(CACHE / pickles[0])
    for p in pickles[1:]:
        F = F.join(pd.read_pickle(CACHE / p), rsuffix="_dup")
    if extra is not None:
        F = F.join(extra)
    return F.loc[PUB].values.astype(float), F.loc[PRIV].values.astype(float), list(F.columns)


def _fit(model, X, y, Xv, C):
    model.fit(X, y); p = model.predict_proba(Xv)
    out = np.zeros((len(Xv), len(C))); out[:, [C.index(c) for c in model.classes_]] = p
    return out


def score(pk, pg, msk=slice(None)):
    ak = float(np.mean((np.array(K)[pk.argmax(1)] == YK)[msk])); ag = float(np.mean((np.array(G)[pg[:, :2].argmax(1)] == YG)[msk]))
    return ak, ag, 0.7 * ak + 0.3 * ag


def build_member(name, make, X, Xq, nbag=3, overwrite=False, verbose=True):
    """make(b) -> an sklearn-style classifier (b = bag index, use it as the seed). Same folds/seeds as every member."""
    dest = MDIR / f"{name}.pkl"
    if dest.exists() and not overwrite:
        print(f"{name}: exists (overwrite=True to rebuild)"); return
    oof = {}
    for s in SEEDS:
        fold = make_folds(pub, 5, s); pk, pg = np.zeros((len(X), 3)), np.zeros((len(X), 3))
        for k in range(5):
            tr, va = fold != k, fold == k
            pk[va] = np.mean([_fit(make(b), X[tr], YK[tr], X[va], K) for b in range(nbag)], 0)
            pg[va] = np.mean([_fit(make(b), X[tr], YG[tr], X[va], G) for b in range(nbag)], 0)
        oof[s] = {"k": pk, "g": pg}
        if verbose:
            print(f"  [{name}] seed {s} done")
    priv = {"k": np.mean([_fit(make(b), X, YK, Xq, K) for b in range(nbag)], 0),
            "g": np.mean([_fit(make(b), X, YG, Xq, G) for b in range(nbag)], 0)}
    MDIR.mkdir(exist_ok=True)
    with open(dest, "wb") as f:
        pickle.dump({"oof": oof, "priv": priv}, f)
    r = np.array([score(oof[s]["k"], oof[s]["g"]) for s in SEEDS])
    print(f"RESULT {name}: kick {r[:, 0].mean():.4f} gk {r[:, 1].mean():.4f} score {r[:, 2].mean():.4f} +/- {r[:, 2].std():.4f}")


def load_members(names=None):
    M = {}
    for p in sorted(MDIR.glob("*.pkl")):
        if names is None or p.stem in names:
            with open(p, "rb") as f:
                M[p.stem] = pickle.load(f)
    return M


def member_table():
    rows = []
    for n, m in load_members().items():
        r = np.array([score(m["oof"][s]["k"], m["oof"][s]["g"]) for s in SEEDS])
        rows.append(dict(member=n, kick=r[:, 0].mean(), keeper=r[:, 1].mean(), score=r[:, 2].mean(), sd=r[:, 2].std()))
    return pd.DataFrame(rows).sort_values("score", ascending=False).round(4).reset_index(drop=True)


def evaluate(cands, write=True, tag="X"):
    """cands: {name: [member names]} - MUST contain "C4". Equal-weight blends, the fixed rule, nested CV.
    Returns the name of the winner ("C4" unless a candidate passes all three rules)."""
    assert "C4" in cands
    M = load_members({m for v in cands.values() for m in v})
    miss = {c: [m for m in ms if m not in M] for c, ms in cands.items()}
    cands = {c: ms for c, ms in cands.items() if not miss[c]}
    for c, mm in miss.items():
        if mm:
            print(f"candidate {c}: SKIPPED, missing members {mm}")

    def hits(ms, s):
        pk = np.mean([M[m]["oof"][s]["k"] for m in ms], 0); pg = np.mean([M[m]["oof"][s]["g"] for m in ms], 0)
        return np.array(K)[pk.argmax(1)] == YK, np.array(G)[pg[:, :2].argmax(1)] == YG
    sc = lambda h, msk=slice(None): 0.7 * h[0][msk].mean() + 0.3 * h[1][msk].mean()
    H = {c: {s: hits(ms, s) for s in SEEDS} for c, ms in cands.items()}
    base = np.array([sc(H["C4"][s]) for s in SEEDS]); passed = {}
    for c in cands:
        v = np.array([sc(H[c][s]) for s in SEEDS]); g = v - base
        ok = c != "C4" and g.mean() >= MIN_GAIN and g.min() > 0
        if ok:
            passed[c] = g.mean()
        print(f"  {c:16s} {v.mean():.4f} +/- {v.std():.4f} | gain {g.mean():+.4f} (seeds {' '.join(f'{x:+.4f}' for x in g)})"
              f"{'  <- passes rules 1+2' if ok else ''}")
    nest, picks = [], []
    for s in SEEDS:
        fold = make_folds(pub, 5, s); ck, cg = np.zeros(len(PUB), bool), np.zeros(len(PUB), bool)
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
    print(f"  nested CV of the choice: {np.mean(nest):.4f} vs C4 {base.mean():.4f} | gain {gn.mean():+.4f} "
          f"(seeds {' '.join(f'{x:+.4f}' for x in gn)}) | inner picks {pd.Series(picks).value_counts().to_dict()}")
    winner = max(passed, key=passed.get) if (passed and gn.mean() > 0) else "C4"
    print(f"DECISION: {winner}" + ("" if winner != "C4" else "  (keep C4)"))
    if write and winner != "C4":
        p = write_submission(cands[winner], OUT / f"sub_{tag}_{winner}.csv", M)
        print(f"wrote {p}")
    return winner


def write_submission(member_names, path, M=None):
    M = M or load_members(set(member_names))
    pk = np.mean([M[m]["priv"]["k"] for m in member_names], 0); pg = np.mean([M[m]["priv"]["g"] for m in member_names], 0)
    sub = TMPL.copy()
    sub["kick_direction"] = canon(np.array(K)[pk.argmax(1)], MQ)
    sub["goalkeeper_direction"] = canon(np.array(G)[pg[:, :2].argmax(1)], MQ)
    sub["goal_outcome"] = "goal"
    assert len(sub) == 900 and sub.notna().all().all()
    sub.to_csv(path, index=False)
    return path
