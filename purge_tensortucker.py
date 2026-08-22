"""
Remove ALL TensorTucker rows from the results CSV so they re-run under the
corrected faithful (shared-embedding) TuckER. Run once, from the project root
(or wherever your authoritative CSV lives).

Why ALL datasets, not just wn18rr: the fix changes the model implementation, and
every TensorTucker number must come from ONE consistent implementation. The buggy
separate-embedding version depressed fb15k_237 (0.217 vs lit ~0.358) as well as
wn18rr (0.050 vs lit ~0.47); umls (0.927) may barely change but must still be
produced by the same code for the comparison to be internally consistent.
"""
import pandas as pd
from pathlib import Path
import os

# Point at your authoritative CSV (local dir if you set RIMC_LOCAL_DIR).
candidates = [
    Path(os.environ.get("RIMC_LOCAL_DIR", "/tmp/rimc_local")) / "all_results.csv",
    Path("results/all_results.csv"),
]
csv = next((c for c in candidates if c.exists()), None)
if csv is None:
    print("Could not find all_results.csv. Edit `candidates` to your path.")
    raise SystemExit(1)

df = pd.read_csv(csv)
before = len(df)
tt = df[df["model"] == "TensorTucker"]
print(f"Found {len(tt)} TensorTucker rows across datasets: "
      f"{sorted(tt['dataset'].unique())}")

# keep a backup, then drop all TensorTucker rows
df.to_csv(str(csv) + ".pre_tt_purge.bak", index=False)
df = df[df["model"] != "TensorTucker"]
df.to_csv(csv, index=False)
print(f"Removed {before - len(df)} TensorTucker rows. {len(df)} rows remain.")
print(f"Backup: {csv}.pre_tt_purge.bak")
print("\nNext:")
print("  1. Delete TensorTucker entries from sweep_ledger.json (or delete the file)")
print("  2. python run_sweep.py --models TensorTucker --datasets umls fb15k_237 wn18rr")
