"""Tip 7: sequence models (GRU / 1D-CNN) on per-frame keypoint arrays, kicker + keeper, 13 steps (-0.6 .. 0 s).
Stages:  build  arrays (camera-compensated, mirrored like the labels)          -> cache/seq_{pose_hq,pose}.npz
         train  members seq_gru_hq, seq_cnn_hq, seq_gru_std (same folds)       -> cache/members/
         blend  fixed blends current_4 (+ seq members), per-seed paired gains -> out/sub_seq_*.csv, out/seq_summary.txt
--quick: 3 epochs, 1 seed, members_quick/."""
import os, sys, time, pickle, argparse, traceback
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from paths import CACHE, DATA, OUT
from common import load, make_folds

ap = argparse.ArgumentParser()
ap.add_argument("--stages", default="build,train,blend")
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
QUICK = args.quick
NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", "8")); torch.set_num_threads(NJ)
SEEDS = (0,) if QUICK else (0, 1, 2)
NBAG = 1 if QUICK else 3
EPOCHS = 3 if QUICK else 60
MDIR = CACHE / ("members_quick" if QUICK else "members"); MDIR.mkdir(exist_ok=True)
TAG = "_quick" if QUICK else ""
T0 = time.time()
def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)

SW = {"left": "right", "right": "left"}
K, G = ["left", "middle", "right"], ["left", "right", "stands in the middle"]
KSW, GSW = np.array([2, 1, 0]), np.array([1, 0, 2])
pub, prv, _ = load()
geo = pd.read_csv(CACHE / "geometry.csv").set_index("clip")
TMPL = pd.read_csv(DATA / "submission_template.csv")[["clip"]]
def canon(labels, m):
    return np.array([SW.get(s, s) if mm else s for s, mm in zip(labels, m)])
MP = geo.loc[pub["clip"], "dx"].values < 0
MQ = geo.loc[TMPL["clip"], "dx"].values < 0
YK, YG = canon(pub["kick_direction"], MP), canon(pub["goalkeeper_direction"], MP)
YKi, YGi = np.array([K.index(s) for s in YK]), np.array([G.index(s) for s in YG])
PUB, PRIV = list(pub["clip"]), list(TMPL["clip"])
ALL = list(pub["clip"]) + list(prv["clip"])
FOOT = pd.read_pickle(CACHE / "feats_pose_v2hq.pkl")["foot_right_c"]
PERM = np.arange(133)
for a_, b_ in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]:
    PERM[a_], PERM[b_] = b_, a_
P23 = PERM[:23]
NBLK = 23 * 2 + 23 + 2 + 2 + 1                       # per player per step: kp xy, conf, pos, wh, seen = 74
D = 2 * NBLK

def score(pk, pg):
    ak = float(np.mean(np.array(K)[pk.argmax(1)] == YK)); ag = float(np.mean(np.array(G)[pg[:, :2].argmax(1)] == YG))
    return ak, ag, 0.7 * ak + 0.3 * ag

def cam_cum(det, n):
    step = np.zeros((n, 2))
    per = [det[(det[:, 0] == i) & (det[:, 1] == 0) & (det[:, 2] >= 0.3)][:, 3:7] for i in range(n)]
    for i in range(1, n):
        a, b = per[i - 1], per[i]
        if len(a) < 3 or len(b) < 3:
            continue
        ca, cb = (a[:, :2] + a[:, 2:]) / 2, (b[:, :2] + b[:, 2:]) / 2
        d = np.linalg.norm(ca[:, None] - cb[None], axis=2); j = d.argmin(1)
        ok = d[np.arange(len(a)), j] < 0.5 * (a[:, 3] - a[:, 1])
        if ok.sum() >= 3:
            step[i] = np.median(cb[j[ok]] - ca[ok], 0)
    return np.cumsum(step, 0)

# ------------------------------------------------------------------ build
def clip_array(clip, src):
    name = clip.replace(".mp4", ".npz")
    z = np.load(CACHE / src / name)
    kp, sc, bx, fidx, Wd = z["kp"].astype(float), z["sc"].astype(float), z["bx"].astype(float), z["fidx"], float(z["W"])
    zd = np.load(CACHE / "dets" / name); cam = cam_cum(zd["det"], len(zd["t"]))[fidx]
    kp = kp - cam[:, None, None, :]; bx = bx - np.concatenate([cam, cam], 1)[:, None, :]
    kp[sc < 0.3] = np.nan
    if bool(geo.loc[clip, "dx"] < 0):
        kp[..., 0] = Wd - kp[..., 0]; kp = kp[:, :, PERM]; sc = sc[:, :, PERM]
        bx = bx[..., [2, 1, 0, 3]]; bx[..., [0, 2]] = Wd - bx[..., [0, 2]]
    T = kp.shape[0]
    hk = np.nanmedian(bx[:, 0, 3] - bx[:, 0, 1])
    cen = (bx[:, :, :2] + bx[:, :, 2:]) / 2
    ref = cen[-1, 0] if np.isfinite(cen[-1, 0]).all() else np.nanmean(cen[:, 0], 0)
    out = np.zeros((T, D), np.float32)
    for r in range(2):
        h = np.nanmedian(bx[:, r, 3] - bx[:, r, 1])
        hc = (kp[:, r, 11] + kp[:, r, 12]) / 2
        bad = ~np.isfinite(hc).all(1); hc[bad] = cen[bad, r]
        P = (kp[:, r, :23] - hc[:, None]) / h
        blk = np.concatenate([P.reshape(T, 46), sc[:, r, :23], (cen[:, r] - ref) / hk,
                              (bx[:, r, 2:] - bx[:, r, :2]) / hk, np.isfinite(bx[:, r, :1]).astype(float)], 1)
        out[:, r * NBLK:(r + 1) * NBLK] = np.nan_to_num(blk, nan=0.0, posinf=0.0, neginf=0.0)
    return out

def stage_build():
    for src in ("pose_hq", "pose"):
        dest = CACHE / f"seq_{src}.npz"
        if dest.exists():
            log(f"build {src}: exists, skip"); continue
        X = np.zeros((len(ALL), 13, D), np.float32); nerr = 0
        for i, clip in enumerate(ALL):
            try:
                X[i] = clip_array(clip, src)
            except Exception:
                nerr += 1
                if nerr <= 3:
                    traceback.print_exc()
            if (i + 1) % 500 == 0:
                log(f"build {src}: {i + 1}/{len(ALL)}")
        np.savez_compressed(dest, X=X, clips=np.array(ALL)); log(f"build {src}: saved {X.shape}, errors {nerr}")

# ------------------------------------------------------------------ models
def flip_np(x):
    """Mirror a batch (B, T, D): negate x of keypoints/positions, swap left/right joints, per player block."""
    x = x.copy()
    for r in range(2):
        o = r * NBLK
        kpb = x[:, :, o:o + 46].reshape(len(x), -1, 23, 2)[:, :, P23].copy(); kpb[..., 0] *= -1
        x[:, :, o:o + 46] = kpb.reshape(len(x), -1, 46)
        x[:, :, o + 46:o + 69] = x[:, :, o + 46:o + 69][:, :, P23]
        x[:, :, o + 69] *= -1
    return x

class GRUNet(nn.Module):
    def __init__(self, H=64):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Dropout(0.2))
        self.rnn = nn.GRU(H, H, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * H + 1, 6))
    def forward(self, x, foot):
        h, _ = self.rnn(self.inp(x))
        o = self.head(torch.cat([h[:, -1], h.mean(1), foot[:, None]], 1)); return o[:, :3], o[:, 3:]

class CNNNet(nn.Module):
    def __init__(self, H=64):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(D, H, 3, padding=1), nn.GELU(), nn.Dropout(0.2), nn.Conv1d(H, H, 3, padding=1), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * H + 1, 6))
    def forward(self, x, foot):
        c = self.conv(x.transpose(1, 2))
        o = self.head(torch.cat([c[:, :, -1], c.mean(2), foot[:, None]], 1)); return o[:, :3], o[:, 3:]

def train_predict(kind, Xtr, ktr, gtr, ftr, Xte, fte, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    both = np.concatenate([Xtr, flip_np(Xtr)]).reshape(-1, D)
    mu, sd = both.mean(0), both.std(0) + 1e-3
    norm = lambda a: torch.from_numpy(((a - mu) / sd).astype(np.float32))
    net = GRUNet() if kind == "gru" else CNNNet()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    bs = 64; steps = EPOCHS * int(np.ceil(len(Xtr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.15)
    for ep in range(EPOCHS):
        net.train(); perm = rng.permutation(len(Xtr))
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]; xb = Xtr[b].copy(); fl = rng.random(len(b)) < 0.5
            if fl.any():
                xb[fl] = flip_np(xb[fl])
            xb = xb + rng.normal(0, 0.02, xb.shape).astype(np.float32)
            kb = np.where(fl, KSW[ktr[b]], ktr[b]); gb = np.where(fl, GSW[gtr[b]], gtr[b]); fb = np.where(fl, 1 - ftr[b], ftr[b])
            lk, lg = net(norm(xb), torch.tensor(fb, dtype=torch.float32))
            loss = 0.7 * Fn.cross_entropy(lk, torch.tensor(kb), label_smoothing=0.05) + 0.3 * Fn.cross_entropy(lg, torch.tensor(gb), label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    net.eval()
    with torch.no_grad():
        ft = torch.tensor(fte, dtype=torch.float32)
        k1, g1 = net(norm(Xte), ft); k2, g2 = net(norm(flip_np(Xte)), 1 - ft)
        pk = (k1.softmax(1).numpy() + k2.softmax(1).numpy()[:, KSW]) / 2
        pg = (g1.softmax(1).numpy() + g2.softmax(1).numpy()[:, GSW]) / 2
    return pk, pg

def build_member(name, kind, src):
    if (MDIR / f"{name}.pkl").exists():
        log(f"{name}: exists, skip"); return
    try:
        z = np.load(CACHE / f"seq_{src}.npz"); idx = {c: i for i, c in enumerate(z["clips"])}
        XA = z["X"]; X = XA[[idx[c] for c in PUB]]; Xq = XA[[idx[c] for c in PRIV]]
        fp, fq = FOOT.loc[PUB].values.astype(np.float32), FOOT.loc[PRIV].values.astype(np.float32)
        oof = {}
        for s in SEEDS:
            fold = make_folds(pub, 5, s); pk, pg = np.zeros((len(X), 3)), np.zeros((len(X), 3))
            for k in range(5):
                tr, va = np.where(fold != k)[0], np.where(fold == k)[0]
                res = [train_predict(kind, X[tr], YKi[tr], YGi[tr], fp[tr], X[va], fp[va], 100 * s + 10 * k + b) for b in range(NBAG)]
                pk[va] = np.mean([r[0] for r in res], 0); pg[va] = np.mean([r[1] for r in res], 0)
                log(f"[{name}] seed {s} fold {k} done")
            oof[s] = {"k": pk, "g": pg}
        res = [train_predict(kind, X, YKi, YGi, fp, Xq, fq, 1000 + b) for b in range(NBAG)]
        priv = {"k": np.mean([r[0] for r in res], 0), "g": np.mean([r[1] for r in res], 0)}
        with open(MDIR / f"{name}.pkl", "wb") as f:
            pickle.dump({"oof": oof, "priv": priv}, f)
        r = np.array([score(oof[s]["k"], oof[s]["g"]) for s in SEEDS])
        log(f"RESULT {name:16s} kick {r[:, 0].mean():.4f} gk {r[:, 1].mean():.4f} score {r[:, 2].mean():.4f} +/- {r[:, 2].std():.4f}")
    except Exception:
        log(f"{name} FAILED"); traceback.print_exc(); sys.stdout.flush()

def stage_train():
    build_member("seq_gru_hq", "gru", "pose_hq")
    build_member("seq_cnn_hq", "cnn", "pose_hq")
    build_member("seq_gru_std", "gru", "pose")

# ------------------------------------------------------------------ blend (fixed, pre-declared)
def stage_blend():
    M = {}
    for p in sorted(MDIR.glob("*.pkl")):
        with open(p, "rb") as f:
            M[p.stem] = pickle.load(f)
    old4 = {n: 1 for n in ["pose_v1", "pose_v1hq", "pose_v2b5", "pose_v2hqb5"]}
    seqs = [n for n in ["seq_gru_hq", "seq_cnn_hq", "seq_gru_std"] if n in M]
    cands = {"current_4": old4, **{f"c4_plus_{n}": {**old4, n: 1} for n in seqs}, "c4_plus_all_seq": {**old4, **{n: 1 for n in seqs}}}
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
    for n in seqs + ["pose_v2hqb5", "pose_v1"]:
        if n in M:
            r = np.array([score(M[n]["oof"][s]["k"], M[n]["oof"][s]["g"]) for s in SEEDS])
            say(f"  {n:16s} kick {r[:, 0].mean():.4f} gk {r[:, 1].mean():.4f} score {r[:, 2].mean():.4f} +/- {r[:, 2].std():.4f}")
    base = ss(old4)
    say("===== fixed blends (pre-declared; per-seed paired gain vs current_4) =====")
    for cname, w in cands.items():
        s_ = ss(w); g = s_ - base
        say(f"{cname:22s} {s_.mean():.4f} +/- {s_.std():.4f} | gain {g.mean():+.4f} (min {g.min():+.4f}, max {g.max():+.4f})")
        if cname != "current_4":
            pk, pg = bl(w, None, "k", "priv"), bl(w, None, "g", "priv")
            sub = TMPL.copy()
            sub["kick_direction"] = canon(np.array(K)[pk.argmax(1)], MQ)
            sub["goalkeeper_direction"] = canon(np.array(G)[pg[:, :2].argmax(1)], MQ)
            sub["goal_outcome"] = "goal"
            sub.to_csv(OUT / f"{'quick_' if QUICK else ''}sub_seq_{cname}.csv", index=False)
    (OUT / f"seq_summary{TAG}.txt").write_text("\n".join(lines) + "\n")
    log("wrote out/sub_seq_*.csv and out/seq_summary.txt")

STAGES = {"build": stage_build, "train": stage_train, "blend": stage_blend}
log(f"start | quick={QUICK} | threads={NJ} | epochs={EPOCHS} | stages={args.stages}")
for st in args.stages.split(","):
    log(f"========== stage {st} ==========")
    try:
        STAGES[st]()
    except Exception:
        log(f"stage {st} FAILED"); traceback.print_exc(); sys.stdout.flush()
log("ALL DONE")
