"""Checks the active Python environment, the data folder and the shipped files. Run from the notebook (or: python check_env.py).
Nothing is installed or changed."""
import json, importlib, platform, sys
from pathlib import Path
from paths import ROOT, DATA, CACHE, WEIGHTS

ok = True
def bad(msg):
    global ok
    ok = False; print("  PROBLEM:", msg)

print(f"python {sys.version.split()[0]} | {platform.platform()}")
ref = {}
f = Path(__file__).parent / "cluster_versions.json"
if f.exists():
    ref = json.loads(f.read_text())
need = {"numpy": True, "pandas": True, "sklearn": True, "lightgbm": True, "cv2": True, "tqdm": True,
        "torch": False, "ultralytics": False, "rtmlib": False, "onnxruntime": False}   # False = only for the full mode
print(f"\n{'package':12s} {'yours':16s} {'cluster (best run)':18s} needed for")
for m, core in need.items():
    try:
        v = getattr(importlib.import_module(m), "__version__", "?")
    except Exception as e:
        v = f"MISSING"
        if core:
            bad(f"{m} is missing (needed for the fast mode)")
    print(f"{m:12s} {str(v):16s} {str(ref.get(m, '-')):18s} {'fast + full' if core else 'full mode only'}")
try:
    import numpy as np
    if int(np.__version__.split(".")[0]) < 2:
        bad("numpy < 2: the shipped .pkl files were written with numpy 2 and will not load")
except Exception:
    pass
try:
    import lightgbm as lgb, numpy as np
    lgb.LGBMClassifier(n_estimators=5, verbose=-1).fit(np.random.rand(60, 3), np.arange(60) % 3)
    print("\nlightgbm: trains fine (OpenMP present)")
except Exception as e:
    bad(f"lightgbm cannot train ({e}). On a Mac: brew install libomp")
try:
    import torch
    print(f"torch device: cuda {torch.cuda.is_available()} | mps {torch.backends.mps.is_available()}")
except Exception:
    pass

print(f"\ndata folder: {DATA}")
for n in ["public_ground_truth.csv", "private_metadata.csv", "public_position_clicks.csv", "submission_template.csv"]:
    if not (DATA / n).exists():
        bad(f"missing {DATA / n}")
for part, want in (("public", 1300), ("private", 900)):
    n = len(list((DATA / part).glob("*.mp4"))) if (DATA / part).exists() else 0
    print(f"  {part}/: {n} videos (expect {want})")
    if n != want:
        print(f"  note: {part} video count differs - only matters for the full mode")
print(f"\nshipped files under {ROOT}:")
for p, n_exp in [(CACHE / "pose", 2200), (CACHE / "pose_hq", 2200), (CACHE / "dets", 2200), (CACHE / "roledet", 2200),
                 (CACHE / "calib", None), (CACHE / "role3" / "full", None), (CACHE / "members", None)]:
    n = len(list(p.glob("*.npz" if "members" not in str(p) else "*.pkl"))) if p.exists() else 0
    print(f"  {str(p.relative_to(ROOT)):20s} {n} files" + (f" (expect {n_exp})" if n_exp else ""))
    if n_exp and n < n_exp:
        bad(f"{p} incomplete")
for p in [CACHE / "role_tracks.csv", CACHE / "role_summary.csv", CACHE / "geometry.csv", WEIGHTS / "yolo11x.pt"] + \
         [CACHE / "yolo_runs" / f"fold{k}" / "weights" / "best.pt" for k in range(3)]:
    if not p.exists():
        bad(f"missing {p}")
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED - see PROBLEM lines above")
sys.exit(0 if ok else 1)
