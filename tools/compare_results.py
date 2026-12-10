"""Compare two results folders table by table.

    python tools/compare_results.py OLD_RESULTS_DIR NEW_RESULTS_DIR

Every CSV and JSON file present in both folders is compared cell by cell. Exits with
status 1 if any table differs or is missing, so it can be used to confirm that a code
change leaves the results unchanged.
"""
import json
import sys
from pathlib import Path

import pandas as pd


def compare(old_dir, new_dir):
    old_dir, new_dir = Path(old_dir), Path(new_dir)
    old = {p.relative_to(old_dir) for p in old_dir.rglob("*") if p.suffix in (".csv", ".json")}
    new = {p.relative_to(new_dir) for p in new_dir.rglob("*") if p.suffix in (".csv", ".json")}
    problems = 0
    for rel in sorted(old - new):
        print(f"MISSING in new: {rel}"); problems += 1
    for rel in sorted(new - old):
        print(f"only in new:    {rel}")
    for rel in sorted(old & new):
        a, b = old_dir / rel, new_dir / rel
        if rel.suffix == ".json":
            same = json.loads(a.read_text()) == json.loads(b.read_text())
        else:
            da, db = pd.read_csv(a), pd.read_csv(b)
            same = da.shape == db.shape and list(da.columns) == list(db.columns) and da.equals(db)
        if not same:
            print(f"DIFFERENT:      {rel}"); problems += 1
    print(f"\n{len(old & new)} shared files compared, {problems} problem(s)")
    return problems


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(1 if compare(sys.argv[1], sys.argv[2]) else 0)
