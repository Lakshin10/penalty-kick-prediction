"""Step 6b (plan A) - test the extra members on the role3 roles with blends and a rule FIXED IN ADVANCE.

  --stage fix_t   role3 writes role_tracks.csv 't' as time relative to the clip end; check which convention the OLD
                  file used (extras.py runfeat seeds the run-up with it) and rewrite cache/role_tracks.csv to match.
                  Only the 't' column changes; frames and boxes are untouched.
  --stage blend   pre-declared equal-weight candidates vs C4 (= sub_ens_role3 recipe). A candidate replaces C4 only if
                    (1) mean paired gain over the 3 seeds >= +0.003,  (2) gain > 0 in every seed,
                    (3) nested CV of the whole "pick among the candidates" procedure (choice made on 4 folds' labels,
                        scored on the 5th) beats C4 on average.
                  No weight tuning, no stacking, no middle scaling. Writes out/sub_A_C4.csv and, only if a candidate
                  passes, out/sub_A_<name>.csv; summary in out/step6b_summary.txt."""
import argparse, pickle
import numpy as np, pandas as pd
from paths import CACHE, OUT, DATA
from common import load, make_folds

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["fix_t", "blend"])
args = ap.parse_args()
SEEDS = (0, 1, 2)
MIN_GAIN = 0.003

# ------------------------------------------------------------------------------------------------ fix_t
def fix_t():
    old = pd.read_csv(CACHE / "roles_v1" / "role_tracks.csv")
    new = pd.read_csv(CACHE / "role_tracks.csv")
    tt = {}
    def dets_t(clip):
        if clip not in tt:
            tt[clip] = np.load(CACHE / "dets" / clip.replace(".mp4", ".npz"))["t"]
        return tt[clip]
    s = old.sample(min(3000, len(old)), random_state=0)
    ab = np.array([dets_t(c)[int(f)] for c, f in zip(s["clip"], s["frame"])])
    rel = np.array([dets_t(c)[int(f)] - dets_t(c)[-1] for c, f in zip(s["clip"], s["frame"])])
    m_abs, m_rel = float(np.mean(np.abs(s["t"].values - ab) < 1e-3)), float(np.mean(np.abs(s["t"].values - rel) < 1e-3))
    print(f"old role_tracks 't': matches absolute clip time {m_abs:.3f} | matches time-to-end {m_rel:.3f}")
    if m_abs > 0.99:
        conv = "absolute"
    elif m_rel > 0.99:
        conv = "relative"
    else:
        raise SystemExit("old 't' matches neither convention - send me this output, nothing was changed")
    t_new = np.array([dets_t(c)[int(f)] - (0.0 if conv == "absolute" else dets_t(c)[-1]) for c, f in zip(new["clip"], new["frame"])])
    d = np.abs(new["t"].values - t_new).max()
    if d < 1e-3:
        print(f"new file already uses the {conv} convention - nothing to do"); return
    new["t"] = t_new; new.to_csv(CACHE / "role_tracks.csv", index=False)
    print(f"rewrote cache/role_tracks.csv 't' to the {conv} convention (max change {d:.2f} s); cache/role3/role_tracks.csv untouched")

# ------------------------------------------------------------------------------------------------ blend
SW = {"left": "right", "right": "left"}
K, G = ["left", "middle", "right"], ["left", "right", "stands in the middle"]
C4 = ["pose_v1", "pose_v1hq", "pose_v2b5", "pose_v2hqb5"]
CANDS = {                                                     # declared before any result was seen - do not edit
    "C4": C4,
    "C4_pitch": C4 + ["pose_v2hq_pitch_b5", "div_et_pitch"],
    "C4_ball": C4 + ["pose_v2hq_ball_b5", "div_et_ball"],
    "C4_runup": C4 + ["pose_v2hq_runup_b5", "div_et_runup"],
    "C4_seq": C4 + ["seq_gru_hq", "seq_cnn_hq", "seq_gru_std"],
    "C4_div": C4 + ["div_l7", "div_l31", "div_et", "div_hgb", "div_et_v2"],
    "all_equal": None,                                        # every member in cache/members
}


def blend_stage():
    pub, prv, _ = load()
    geo = pd.read_csv(CACHE / "geometry.csv").set_index("clip")
    tmpl = pd.read_csv(DATA / "submission_template.csv")[["clip"]]
    canon = lambda lab, m: np.array([SW.get(s, s) if mm else s for s, mm in zip(lab, m)])
    mp, mq = geo.loc[pub["clip"], "dx"].values < 0, geo.loc[tmpl["clip"], "dx"].values < 0
    yk, yg = canon(pub["kick_direction"], mp), canon(pub["goalkeeper_direction"], mp)
    M = {}
    for p in sorted((CACHE / "members").glob("*.pkl")):
        with open(p, "rb") as f:
            M[p.stem] = pickle.load(f)
    lines = []
    def say(s=""):
        print(s, flush=True); lines.append(s)
    say(f"members found ({len(M)}): {sorted(M)}")
    cands = {}
    for c, ms in CANDS.items():
        ms = sorted(M) if ms is None else ms
        miss = [m for m in ms if m not in M]
        if miss:
            say(f"  candidate {c}: SKIPPED, missing {miss}")
        else:
            cands[c] = ms
    assert "C4" in cands, "the four pose members are missing - run overnight.py --stages export"

    def hits(ms, s):                                         # per-clip correct kick / keeper for an equal-weight blend
        pk = np.mean([M[m]["oof"][s]["k"] for m in ms], 0); pg = np.mean([M[m]["oof"][s]["g"] for m in ms], 0)
        return np.array(K)[pk.argmax(1)] == yk, np.array(G)[pg[:, :2].argmax(1)] == yg
    sc = lambda h, msk=slice(None): 0.7 * h[0][msk].mean() + 0.3 * h[1][msk].mean()
    H = {c: {s: hits(ms, s) for s in SEEDS} for c, ms in cands.items()}

    say("\n===== single members (mean of 3 seeds) =====")
    for m in sorted(M):
        r = [sc(hits([m], s)) for s in SEEDS]
        say(f"  {m:26s} {np.mean(r):.4f} +/- {np.std(r):.4f}")

    say("\n===== pre-declared equal-weight candidates, paired per seed vs C4 =====")
    base = np.array([sc(H["C4"][s]) for s in SEEDS]); passed = {}
    for c in cands:
        v = np.array([sc(H[c][s]) for s in SEEDS]); g = v - base
        ok = c != "C4" and g.mean() >= MIN_GAIN and g.min() > 0
        if ok:
            passed[c] = g.mean()
        say(f"  {c:10s} {v.mean():.4f} +/- {v.std():.4f} | gain {g.mean():+.4f} (seeds {' '.join(f'{x:+.4f}' for x in g)})"
            f" | kick {np.mean([H[c][s][0].mean() for s in SEEDS]):.4f} gk {np.mean([H[c][s][1].mean() for s in SEEDS]):.4f}"
            f"{'  <- passes rules 1+2' if ok else ''}  [{len(cands[c])} members]")

    # nested CV of the selection procedure itself: for each outer fold, choose with the same rule on the other 4 folds only
    say("\n===== nested CV of the selection procedure (choice made without the outer fold's labels) =====")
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
    nest = np.array(nest); gn = nest - base
    say(f"  nested score {nest.mean():.4f} vs C4 {base.mean():.4f} | gain {gn.mean():+.4f} (seeds {' '.join(f'{x:+.4f}' for x in gn)})")
    say(f"  inner choices over 15 outer folds: {pd.Series(picks).value_counts().to_dict()}")

    winner = "C4"
    if passed and gn.mean() > 0:
        winner = max(passed, key=passed.get)
    say(f"\nDECISION: {winner}" + ("" if winner != "C4" else "  (no candidate passed all three rules - keep C4)"))

    def write(ms, path):
        pk = np.mean([M[m]["priv"]["k"] for m in ms], 0); pg = np.mean([M[m]["priv"]["g"] for m in ms], 0)
        sub = tmpl.copy()
        sub["kick_direction"] = canon(np.array(K)[pk.argmax(1)], mq)
        sub["goalkeeper_direction"] = canon(np.array(G)[pg[:, :2].argmax(1)], mq)
        sub["goal_outcome"] = "goal"
        assert len(sub) == 900 and sub.notna().all().all()
        sub.to_csv(path, index=False); return sub
    a = write(cands["C4"], OUT / "sub_A_C4.csv")
    ref = OUT / "sub_ens_role3.csv"
    if ref.exists():
        r = pd.read_csv(ref)
        say(f"sub_A_C4.csv vs sub_ens_role3.csv (should be ~identical): kick differs {int((r['kick_direction'] != a['kick_direction']).sum())}, "
            f"keeper differs {int((r['goalkeeper_direction'] != a['goalkeeper_direction']).sum())}")
    if winner != "C4":
        w = write(cands[winner], OUT / f"sub_A_{winner}.csv")
        say(f"wrote out/sub_A_{winner}.csv | vs C4: kick differs {int((w['kick_direction'] != a['kick_direction']).sum())}/900, "
            f"keeper differs {int((w['goalkeeper_direction'] != a['goalkeeper_direction']).sum())}/900")
    (OUT / "step6b_summary.txt").write_text("\n".join(lines) + "\n")
    say("summary: out/step6b_summary.txt")


{"fix_t": fix_t, "blend": blend_stage}[args.stage]()
