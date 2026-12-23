import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from paths import DATA

TARGETS = ["kick_direction", "goalkeeper_direction", "goal_outcome"]
W = dict(zip(TARGETS, [0.70, 0.30, 0.0]))
CLASSES = {
    "kick_direction": ["left", "middle", "right"],
    "goalkeeper_direction": ["left", "stands in the middle", "right"],
    "goal_outcome": ["goal", "no_goal"],
}

def load():
    pub = pd.read_csv(DATA / "public_ground_truth.csv")
    prv = pd.read_csv(DATA / "private_metadata.csv")
    clk = pd.read_csv(DATA / "public_position_clicks.csv")
    return pub, prv, clk

def video_path(clip):
    return DATA / ("public" if "_public" in clip else "private") / clip

def acc(a, b):
    return float(np.mean(np.asarray(a).astype(str) == np.asarray(b).astype(str)))

def score(true, pred):
    r = {t: acc(true[t], pred[t]) for t in TARGETS}
    r["score"] = sum(W[t] * r[t] for t in TARGETS)
    return r

def make_folds(df, n=5, seed=0):
    sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1)
    for k, (_, va) in enumerate(sgkf.split(df, df["kick_direction"], groups=df["source_id"])):
        fold[va] = k
    return fold

def cv_eval(df, fit_predict, seeds=(0, 1, 2, 3, 4), n=5):
    """fit_predict(train_df, val_df) -> DataFrame with TARGETS columns aligned to val_df.
    One full out-of-fold pass per seed; returns one score row per seed."""
    rows = []
    for s in seeds:
        fold = make_folds(df, n, s)
        oof = pd.DataFrame(index=df.index, columns=TARGETS, dtype=object)
        for k in range(n):
            tr, va = df[fold != k], df[fold == k]
            oof.loc[va.index, TARGETS] = np.asarray(fit_predict(tr, va)[TARGETS], dtype=object)
        rows.append(score(df, oof))
    return pd.DataFrame(rows)

def cond_majority(keys):
    """Predict the most common label within each group of `keys` (e.g. preferred_foot)."""
    def fp(tr, va):
        out = pd.DataFrame(index=va.index)
        for t in TARGETS:
            glob = tr[t].value_counts().idxmax()
            if not keys:
                out[t] = glob
                continue
            m = tr.groupby(keys)[t].agg(lambda s: s.value_counts().idxmax()).rename("p").reset_index()
            out[t] = va[keys].merge(m, on=keys, how="left")["p"].fillna(glob).values
        return out
    return fp
