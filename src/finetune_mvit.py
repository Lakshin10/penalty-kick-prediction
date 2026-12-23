"""Track B: fine-tune torchvision MViTv2-S (Kinetics-400) on mirrored kicker + keeper crops.
Shared backbone (last blocks unfrozen), heads for kick and keeper direction, flip augmentation + flip TTA.
Source-grouped 5-fold CV on the same folds as Track A (seed 0). Saves per-epoch OOF probabilities,
picks the best epoch by OOF score, predicts private with the 5 fold models averaged."""
import sys, time, argparse, random
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from tqdm import tqdm
from torchvision.models.video import mvit_v2_s, MViT_V2_S_Weights
from paths import CACHE, OUT, DATA
from common import load, make_folds

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--unfreeze", type=int, default=4)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--folds", default="0,1,2,3,4")
ap.add_argument("--tag", default="mvit_v1")
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
if args.smoke:
    args.epochs, args.bs, args.tag = 1, 4, args.tag + "_smoke"
print("device", dev, "| args", vars(args), flush=True)

SW = {"left": "right", "right": "left"}
K, G = ["left", "middle", "right"], ["left", "right", "stands in the middle"]
KSW, GSW = [2, 1, 0], [1, 0, 2]                     # class permutation under a horizontal flip
pub, prv, _ = load()
geo = pd.read_csv(CACHE / "geometry.csv").set_index("clip")
prv_t = pd.read_csv(DATA / "submission_template.csv")[["clip"]].merge(prv, on="clip", how="left")
if args.smoke:
    pub, prv_t = pub.iloc[:40].reset_index(drop=True), prv_t.iloc[:8].reset_index(drop=True)
canon = lambda labels, m: np.array([SW.get(s, s) if mm else s for s, mm in zip(labels, m)])
mp = geo.loc[pub["clip"], "dx"].values < 0; mq = geo.loc[prv_t["clip"], "dx"].values < 0
yk = np.array([K.index(s) for s in canon(pub["kick_direction"], mp)])
yg = np.array([G.index(s) for s in canon(pub["goalkeeper_direction"], mp)])
footc = lambda df, m: ((df["preferred_foot"].values == "right") != m).astype(np.float32)
fp, fq = footc(pub, mp), footc(prv_t, mq)
goal_acc = float((pub["goal_outcome"] == "goal").mean())

def load_crops(clips):
    arr = np.zeros((len(clips), 2, 16, 224, 224, 3), np.uint8); ok = np.zeros(len(clips), bool)
    for i, c in enumerate(tqdm(clips, file=sys.stderr, desc="load crops")):
        f = CACHE / "crops" / c.replace(".mp4", ".npz")
        if f.exists():
            z = np.load(f); arr[i, 0], arr[i, 1] = z["kicker"], z["keeper"]; ok[i] = True
    return arr, ok
Xp, okp = load_crops(list(pub["clip"])); Xq, okq = load_crops(list(prv_t["clip"]))
print(f"crops loaded: public {okp.sum()}/{len(okp)} | private {okq.sum()}/{len(okq)}", flush=True)

M6 = torch.tensor([0.45] * 3, device=dev).view(1, 1, 3, 1, 1, 1)
S6 = torch.tensor([0.225] * 3, device=dev).view(1, 1, 3, 1, 1, 1)
def batch(a, flip=None, train=False):
    x = torch.from_numpy(a).to(dev).permute(0, 1, 5, 2, 3, 4).float().div_(255)      # B,2,3,T,H,W
    if train:
        out = torch.empty_like(x)
        for i in range(len(x)):
            cs = int(224 * np.random.uniform(0.8, 1.0)); oy, ox = np.random.randint(0, 224 - cs + 1, 2)
            v = x[i, :, :, :, oy:oy + cs, ox:ox + cs].permute(0, 2, 1, 3, 4).reshape(-1, 3, cs, cs)
            v = Fn.interpolate(v, size=(224, 224), mode="bilinear", align_corners=False)
            v = v.reshape(2, -1, 3, 224, 224).permute(0, 2, 1, 3, 4)
            out[i] = (v * np.random.uniform(0.85, 1.15) + np.random.uniform(-0.05, 0.05)).clamp(0, 1)
        x = out
    if flip is not None and flip.any():
        fm = torch.as_tensor(flip, device=dev); x[fm] = x[fm].flip(-1)
    return (x - M6) / S6

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.bb = mvit_v2_s(weights=MViT_V2_S_Weights.KINETICS400_V1); self.bb.head = nn.Identity()
        for p in self.bb.parameters():
            p.requires_grad = False
        for blk in self.bb.blocks[-args.unfreeze:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.bb.norm.parameters():
            p.requires_grad = True
        self.drop = nn.Dropout(0.3); self.hk = nn.Linear(2 * 768 + 1, 3); self.hg = nn.Linear(2 * 768 + 1, 3)
    def forward(self, x, foot):
        B = x.shape[0]
        f = self.bb(x.flatten(0, 1)).reshape(B, -1)
        z = self.drop(torch.cat([f, foot[:, None].to(f.dtype)], 1))
        return self.hk(z), self.hg(z)

@torch.no_grad()
def predict(net, X, idx, foot):
    net.eval(); outk, outg = [], []
    for s in range(0, len(idx), 16):
        b = idx[s:s + 16]; ft = torch.tensor(foot[b], device=dev)
        with torch.autocast(dev, dtype=torch.bfloat16):
            k1, g1 = net(batch(X[b]), ft)
            k2, g2 = net(batch(X[b], np.ones(len(b), bool)), 1 - ft)
        outk.append(((k1.float().softmax(1) + k2.float().softmax(1)[:, KSW]) / 2).cpu().numpy())
        outg.append(((g1.float().softmax(1) + g2.float().softmax(1)[:, GSW]) / 2).cpu().numpy())
    return np.concatenate(outk), np.concatenate(outg)

def score(pk, pg, idx):
    ak = float((pk.argmax(1) == yk[idx]).mean()); ag = float((pg[:, :2].argmax(1) == yg[idx]).mean())
    return ak, ag, 0.7 * ak + 0.3 * ag

if args.smoke:
    sel = np.arange(len(pub)); folds = [(0, sel[:28], sel[28:])]
else:
    fold = make_folds(pub, 5, 0)
    folds = [(k, np.where(fold != k)[0], np.where(fold == k)[0]) for k in map(int, args.folds.split(","))]
ck_dir = CACHE / "ckpt" / args.tag; ck_dir.mkdir(parents=True, exist_ok=True)
E = args.epochs
oof_k, oof_g = np.zeros((E, len(pub), 3)), np.zeros((E, len(pub), 3)); covered = np.zeros(len(pub), bool)

for k, tr_idx, va_idx in folds:
    torch.manual_seed(k); np.random.seed(k); random.seed(k)
    net = Net().to(dev)
    groups = [{"params": [p for p in net.bb.parameters() if p.requires_grad], "lr": args.lr},
              {"params": list(net.hk.parameters()) + list(net.hg.parameters()), "lr": args.lr * 10}]
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    steps = E * int(np.ceil(len(tr_idx) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.lr * 10], total_steps=steps, pct_start=0.1)
    for ep in range(E):
        t0 = time.time(); net.train(); perm = np.random.permutation(tr_idx); tl = 0.0
        for s in range(0, len(perm), args.bs):
            b = perm[s:s + args.bs]; flip = np.random.rand(len(b)) < 0.5
            ykb = torch.tensor(np.where(flip, np.array(KSW)[yk[b]], yk[b]), device=dev)
            ygb = torch.tensor(np.where(flip, np.array(GSW)[yg[b]], yg[b]), device=dev)
            ftb = torch.tensor(np.where(flip, 1 - fp[b], fp[b]), device=dev)
            with torch.autocast(dev, dtype=torch.bfloat16):
                lk, lg = net(batch(Xp[b], flip, train=True), ftb)
            loss = 0.7 * Fn.cross_entropy(lk.float(), ykb, label_smoothing=0.1) + 0.3 * Fn.cross_entropy(lg.float(), ygb, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); tl += loss.item() * len(b)
        pk_, pg_ = predict(net, Xp, va_idx, fp); oof_k[ep, va_idx], oof_g[ep, va_idx] = pk_, pg_
        ak, ag, sc = score(pk_, pg_, va_idx)
        torch.save({n: p.detach().half().cpu() for n, p in net.named_parameters() if p.requires_grad}, ck_dir / f"fold{k}_ep{ep}.pt")
        print(f"fold {k} ep {ep + 1}/{E} loss {tl / len(tr_idx):.4f} | val kick {ak:.3f} gk {ag:.3f} score {sc:.4f} | {time.time() - t0:.0f}s", flush=True)
    covered[va_idx] = True
    del net, opt; torch.cuda.empty_cache() if dev == "cuda" else None

idx = np.where(covered)[0]
rows = [dict(epoch=e + 1, **dict(zip(["kick", "gk", "score"], score(oof_k[e, idx], oof_g[e, idx], idx)))) for e in range(E)]
R = pd.DataFrame(rows); print("\n===== out-of-fold by epoch (", len(idx), "clips ) =====\n", R.round(4).to_string(index=False))
best = int(R.score.idxmax()); print("best epoch:", best + 1, "| score", round(R.score.max(), 4), "| foot rule ref 0.5209")
np.savez(CACHE / f"oof_{args.tag}.npz", oof_k=oof_k[best], oof_g=oof_g[best], covered=covered, best=best,
         clips=np.array(pub["clip"]))

pq_k, pq_g = np.zeros((len(Xq), 3)), np.zeros((len(Xq), 3))
for k, _, _ in folds:
    net = Net().to(dev); net.load_state_dict(torch.load(ck_dir / f"fold{k}_ep{best}.pt"), strict=False)
    a, b = predict(net, Xq, np.arange(len(Xq)), fq); pq_k += a / len(folds); pq_g += b / len(folds)
np.savez(CACHE / f"priv_{args.tag}.npz", pk=pq_k, pg=pq_g, clips=np.array(prv_t["clip"]))
if not args.smoke and len(folds) == 5:
    sub = prv_t[["clip"]].copy()
    sub["kick_direction"] = canon(np.array(K)[pq_k.argmax(1)], mq)
    sub["goalkeeper_direction"] = canon(np.array(G)[pq_g[:, :2].argmax(1)], mq)
    sub["goal_outcome"] = "goal"
    sub.to_csv(OUT / f"sub_{args.tag}.csv", index=False)
    print("wrote", OUT / f"sub_{args.tag}.csv", sub["kick_direction"].value_counts().to_dict())
print("done")
