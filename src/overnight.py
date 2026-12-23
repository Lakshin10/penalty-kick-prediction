"""Overnight pipeline (Track A extensions), one file, resumable. Stages (default order):
  flow      RAFT-large optical flow on kicker/keeper crops, last 0.2 s           -> cache/flow.npz         (GPU)
  export    current 4 pose models -> ensemble members                            -> cache/members/pose_*
  div       5 diversity models (LightGBM variants, HistGradientBoosting)          -> cache/members/div_*
  flowmod   flow-only model + sharper-pose v2 + flow model                       -> cache/members/*flow*
  ensemble  blends (current 4 / all equal / greedy) + 'middle' scaling           -> out/sub_ens2_*.csv, out/overnight_summary.txt
Finished outputs are skipped, so a resubmit resumes. --quick runs everything tiny into members_quick/ (test mode).
Every member = OOF probabilities on the same source-grouped folds (3 seeds x 5 folds) + private probabilities."""
import os, sys, time, pickle, argparse, traceback
import numpy as np, pandas as pd, lightgbm as lgb
from paths import CACHE, DATA, OUT
from common import load, make_folds

ap = argparse.ArgumentParser()
ap.add_argument("--stages", default="flow,export,div,flowmod,ensemble")
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
QUICK = args.quick
NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
SEEDS = (0,) if QUICK else (0, 1, 2)
MDIR = CACHE / ("members_quick" if QUICK else "members"); MDIR.mkdir(exist_ok=True)
FLOW_FILE = CACHE / ("flow_quick.npz" if QUICK else "flow.npz")
PFX = "quick_" if QUICK else ""
T0 = time.time()
def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)

# ---------------------------------------------------------------- shared setup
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
NB = lambda n: 1 if QUICK else n

def lgbm(seed=0, **kw):
    p = dict(n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=25, colsample_bytree=0.3,
             subsample=0.8, subsample_freq=1, reg_lambda=5.0, random_state=seed, n_jobs=NJ, verbose=-1)
    p.update(kw)
    if QUICK:
        p["n_estimators"] = 40
    return lgb.LGBMClassifier(**p)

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

def fit_private(make, X, Xq, nbag):
    return {"k": np.mean([_fit(make(b), X, YK, Xq, K) for b in range(nbag)], 0),
            "g": np.mean([_fit(make(b), X, YG, Xq, G) for b in range(nbag)], 0)}

def report(name, oof):
    r = np.array([score(oof[s]["k"], oof[s]["g"]) for s in SEEDS])
    log(f"RESULT {name:24s} kick {r[:, 0].mean():.4f} gk {r[:, 1].mean():.4f} score {r[:, 2].mean():.4f} +/- {r[:, 2].std():.4f}")

def has_member(name):
    return (MDIR / f"{name}.pkl").exists()

def save_member(name, oof, priv):
    with open(MDIR / f"{name}.pkl", "wb") as f:
        pickle.dump({"oof": oof, "priv": priv}, f)

def load_members():
    out = {}
    for p in sorted(MDIR.glob("*.pkl")):
        with open(p, "rb") as f:
            out[p.stem] = pickle.load(f)
    return out

def feats(pkl, extra=None):
    F = pd.read_pickle(CACHE / pkl)
    if extra is not None:
        F = F.join(extra)
    return F.loc[PUB].values.astype(float), F.loc[PRIV].values.astype(float), list(F.columns)

def build_member(name, make, X, Xq, nbag):
    if has_member(name):
        log(f"{name}: exists, skip"); return
    try:
        oof = cv_member(make, X, nbag, name)
        save_member(name, oof, fit_private(make, X, Xq, nbag)); report(name, oof)
    except Exception:
        log(f"{name} FAILED"); traceback.print_exc(); sys.stdout.flush()

def write_sub(pk, pg, path):
    sub = TMPL.copy()
    sub["kick_direction"] = canon(np.array(K)[pk.argmax(1)], MQ)
    sub["goalkeeper_direction"] = canon(np.array(G)[pg[:, :2].argmax(1)], MQ)
    sub["goal_outcome"] = "goal"
    assert len(sub) == 900 and sub.notna().all().all()
    sub.to_csv(path, index=False)
    log("wrote", path, sub["kick_direction"].value_counts().to_dict(), sub["goalkeeper_direction"].value_counts().to_dict())

# ---------------------------------------------------------------- stages
def stage_weights():
    from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
    raft_large(weights=Raft_Large_Weights.DEFAULT); log("RAFT-large weights ready")

def stage_flow():
    if FLOW_FILE.exists():
        log("flow: exists, skip"); return
    import torch, torch.nn.functional as Fn
    from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = raft_large(weights=Raft_Large_Weights.DEFAULT).to(dev).eval()
    clips = ALL[:3] if QUICK else ALL
    PAIRS = [(11, 12), (12, 13), (13, 14), (14, 15)]           # crop steps: -0.20 -> -0.15 ... -0.05 -> 0 s
    A, B = [p[0] for p in PAIRS], [p[1] for p in PAIRS]
    norm = lambda a: torch.from_numpy(a).to(dev).permute(0, 3, 1, 2).float().div(127.5).sub(1.0)
    out = np.zeros((len(clips), 2, len(PAIRS), 2, 56, 56), np.float16)
    log("flow: device", dev, "| clips", len(clips))
    with torch.no_grad():
        for i, c in enumerate(clips):
            z = np.load(CACHE / "crops" / c.replace(".mp4", ".npz"))
            a = np.concatenate([z["kicker"][A], z["keeper"][A]]); b = np.concatenate([z["kicker"][B], z["keeper"][B]])
            fl = model(norm(a), norm(b), num_flow_updates=12)[-1]
            out[i] = Fn.avg_pool2d(fl, 4).cpu().numpy().astype(np.float16).reshape(2, len(PAIRS), 2, 56, 56)
            if (i + 1) % 100 == 0 or i == len(clips) - 1:
                log(f"flow: {i + 1}/{len(clips)} clips")
    mag = np.hypot(out[:, :, :, 0].astype(float), out[:, :, :, 1].astype(float)).mean((0, 3, 4))
    log("flow: mean |flow| per pair  kicker", mag[0].round(2), " keeper", mag[1].round(2))
    np.savez(FLOW_FILE, flow=out, clips=np.array(clips)); log("flow: saved", FLOW_FILE, out.shape)

def stage_export():
    OLD = {"pose_v1": ("oof_pose_v1.pkl", "lgbm", "feats_pose_v1.pkl", 1),
           "pose_v1hq": ("oof_pose_v1hq.pkl", "lgbm", "feats_pose_v1hq.pkl", 1),
           "pose_v2b5": ("oof_pose_v2.pkl", "v2_bag5", "feats_pose_v2.pkl", 5),
           "pose_v2hqb5": ("oof_pose_v2hq.pkl", "v2_bag5", "feats_pose_v2hq.pkl", 5)}
    for name, (oo, key, fp, nb) in OLD.items():
        if has_member(name):
            log(f"{name}: exists, skip"); continue
        try:
            o = pd.read_pickle(CACHE / oo)
            oof = {s: {"k": o[s][key]["k"], "g": o[s][key]["g"]} for s in SEEDS}
            X, Xq, _ = feats(fp)
            save_member(name, oof, fit_private(lambda b: lgbm(b), X, Xq, NB(nb))); report(name, oof)
        except Exception:
            log(f"{name} FAILED"); traceback.print_exc(); sys.stdout.flush()

def stage_div():
    from sklearn.ensemble import HistGradientBoostingClassifier
    X, Xq, _ = feats("feats_pose_v2hq.pkl"); X2, Xq2, _ = feats("feats_pose_v2.pkl")
    hgb_iter = 20 if QUICK else 300
    DIV = {
        "div_l7":    (X, Xq, lambda b: lgbm(b, num_leaves=7, min_child_samples=40, n_estimators=700), 3),
        "div_l31":   (X, Xq, lambda b: lgbm(b, num_leaves=31, min_child_samples=15, colsample_bytree=0.2, n_estimators=300), 3),
        "div_et":    (X, Xq, lambda b: lgbm(b, extra_trees=True, colsample_bytree=0.5, n_estimators=900, learning_rate=0.03), 3),
        "div_hgb":   (X, Xq, lambda b: HistGradientBoostingClassifier(max_iter=hgb_iter, learning_rate=0.04, max_leaf_nodes=15,
                                                                       l2_regularization=5.0, random_state=b), 1),
        "div_et_v2": (X2, Xq2, lambda b: lgbm(b, extra_trees=True, colsample_bytree=0.5, n_estimators=900, learning_rate=0.03), 3),
    }
    for name, (A, Aq, mk, nb) in DIV.items():
        build_member(name, mk, A, Aq, NB(nb))

def flow_feats(fl):                                         # fl: (2 roles, 4 pairs, 2 [u,v], 56, 56)
    f = {}
    for r, rn in enumerate(("k", "g")):
        for p in range(fl.shape[1]):
            u, v = fl[r, p, 0], fl[r, p, 1]
            gu, gv = u.reshape(4, 14, 4, 14).mean((1, 3)), v.reshape(4, 14, 4, 14).mean((1, 3))
            for i in range(4):
                for j in range(4):
                    f[f"fl_{rn}{p}_u{i}{j}"], f[f"fl_{rn}{p}_v{i}{j}"] = gu[i, j], gv[i, j]
            mag, ang = np.hypot(u, v), np.arctan2(v, u)
            bins = ((ang + np.pi) / (2 * np.pi) * 8).astype(int) % 8
            for half, sl in (("up", slice(0, 28)), ("lo", slice(28, 56))):
                h = np.bincount(bins[sl].ravel(), weights=mag[sl].ravel(), minlength=8) / (28 * 56)
                for b in range(8):
                    f[f"fl_{rn}{p}_{half}h{b}"] = h[b]
                f[f"fl_{rn}{p}_{half}mag"] = float(mag[sl].mean())
        tot = fl[r].sum(0)
        gu, gv = tot[0].reshape(4, 14, 4, 14).mean((1, 3)), tot[1].reshape(4, 14, 4, 14).mean((1, 3))
        for i in range(4):
            for j in range(4):
                f[f"fl_{rn}T_u{i}{j}"], f[f"fl_{rn}T_v{i}{j}"] = gu[i, j], gv[i, j]
    return f

def stage_flowmod():
    if not FLOW_FILE.exists():
        log("flowmod: no flow file, skip"); return
    z = np.load(FLOW_FILE); FL = z["flow"].astype(np.float32); fclips = z["clips"]
    FF = pd.DataFrame([flow_feats(FL[i]) for i in range(len(fclips))], index=fclips)
    log("flowmod: flow features", FF.shape)
    A = pd.read_pickle(CACHE / "feats_pose_v2hq.pkl")[["foot_right_c"]].join(FF)
    Xf, Xqf = A.loc[PUB].values.astype(float), A.loc[PRIV].values.astype(float)
    X, Xq, cols = feats("feats_pose_v2hq.pkl", FF)
    build_member("flow_only", lambda b: lgbm(b), Xf, Xqf, NB(3))
    build_member("pose_v2hq_flow_b5", lambda b: lgbm(b), X, Xq, NB(5))
    try:
        for t, y in (("kick", YK), ("gk", YG)):
            imp = lgbm().fit(X, y).booster_.feature_importance("gain"); top = [cols[i] for i in np.argsort(-imp)[:50]]
            log(f"flowmod: flow features among top-50 {t} features: {sum(c.startswith('fl_') for c in top)}",
                [c for c in top if c.startswith("fl_")][:8])
    except Exception:
        traceback.print_exc()

def stage_ensemble():
    M = load_members(); names = sorted(M)
    if not M:
        log("ensemble: no members"); return
    lines = []
    def say(s):
        log(s); lines.append(s)
    say(f"members ({len(names)}): {names}")
    indiv = {}
    for n in names:
        r = np.array([score(M[n]["oof"][s]["k"], M[n]["oof"][s]["g"]) for s in SEEDS]); indiv[n] = r[:, 2].mean()
        say(f"  {n:24s} kick {r[:, 0].mean():.4f} gk {r[:, 1].mean():.4f} score {r[:, 2].mean():.4f} +/- {r[:, 2].std():.4f}")

    def blend(ws, s, t, src="oof"):
        tot = sum(ws.values())
        if src == "oof":
            return sum(w * M[n]["oof"][s][t] for n, w in ws.items()) / tot
        return sum(w * M[n]["priv"][t] for n, w in ws.items()) / tot
    def seed_scores(ws, alpha=1.0):
        out = []
        for s in SEEDS:
            pk = blend(ws, s, "k").copy(); pk[:, 1] *= alpha
            out.append(score(pk, blend(ws, s, "g"))[2])
        return np.array(out)

    old4 = {n: 1 for n in ["pose_v1", "pose_v1hq", "pose_v2b5", "pose_v2hqb5"] if n in M}
    cands = {}
    if old4:
        cands["current_4"] = old4
    cands["all_equal"] = {n: 1 for n in names}
    start = max(indiv, key=indiv.get); ws = {start: 1}; cur = seed_scores(ws).mean()
    say(f"greedy start: {start} {cur:.4f}")
    for _ in range(15):
        trial = []
        for n in names:
            w2 = dict(ws); w2[n] = w2.get(n, 0) + 1; trial.append((seed_scores(w2).mean(), n))
        sc_, n = max(trial)
        if sc_ <= cur + 1e-4:
            break
        ws[n] = ws.get(n, 0) + 1; cur = sc_; say(f"  + {n:24s} -> {cur:.4f}")
    cands["greedy"] = ws

    base_v1 = seed_scores({"pose_v1": 1}) if "pose_v1" in M else None
    base_c4 = seed_scores(old4) if old4 else None
    say("===== blends (new metric 0.7 kick + 0.3 keeper; gains are per-seed paired) =====")
    res = {}
    for cname, w in cands.items():
        s_ = seed_scores(w); res[cname] = s_.mean(); msg = f"{cname:10s} {s_.mean():.4f} +/- {s_.std():.4f}"
        if base_v1 is not None:
            g = s_ - base_v1; msg += f" | vs v1 {g.mean():+.4f} (min {g.min():+.4f})"
        if base_c4 is not None:
            g = s_ - base_c4; msg += f" | vs current {g.mean():+.4f} (min {g.min():+.4f})"
        say(msg + f" | {w}")
    choice = max(res, key=res.get)
    if choice == "greedy" and res["greedy"] - res["all_equal"] < 0.003:
        choice = max(["all_equal", "current_4"] if old4 else ["all_equal"], key=lambda c: res[c])
    W = cands[choice]; say(f"chosen blend: {choice} {W}")

    s1, best_a = seed_scores(W), 1.0
    for a in np.round(np.arange(1.1, 2.01, 0.1), 2):
        sa = seed_scores(W, a); d = sa - s1
        say(f"  middle x{a}: {sa.mean():.4f} (gain {d.mean():+.4f}, min {d.min():+.4f})")
        if d.mean() > 0.003 and d.min() > 0 and sa.mean() > seed_scores(W, best_a).mean():
            best_a = float(a)
    say(f"middle scale used for 'best': {best_a}")

    for cname in ("all_equal", "greedy"):
        write_sub(blend(cands[cname], None, "k", "priv"), blend(cands[cname], None, "g", "priv"), OUT / f"{PFX}sub_ens2_{cname}.csv")
    pk = blend(W, None, "k", "priv").copy(); pk[:, 1] *= best_a
    write_sub(pk, blend(W, None, "g", "priv"), OUT / f"{PFX}sub_ens2_best.csv")
    say(f"files: {PFX}sub_ens2_best.csv (= {choice}, middle x{best_a}), {PFX}sub_ens2_all_equal.csv, {PFX}sub_ens2_greedy.csv")
    (OUT / f"{PFX}overnight_summary.txt").write_text("\n".join(lines) + "\n")

STAGES = {"weights": stage_weights, "flow": stage_flow, "export": stage_export, "div": stage_div,
          "flowmod": stage_flowmod, "ensemble": stage_ensemble}
log(f"start | quick={QUICK} | threads={NJ} | stages={args.stages}")
for st in args.stages.split(","):
    log(f"========== stage {st} ==========")
    try:
        STAGES[st]()
    except Exception:
        log(f"stage {st} FAILED"); traceback.print_exc(); sys.stdout.flush()
log("ALL DONE")
