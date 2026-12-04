"""
Replay check: the gate for every code change.

Rebuilds the digest from the data files in data/ with the code as it is now, and compares
the last four weeks and every numbers check with the approved baseline in tests/baseline.json.
If any number moves, the check fails and the change cannot be merged.

Usage (from the project folder, with the virtual environment active):
    python scripts/replay_check.py                  # compare with the approved baseline
    python scripts/replay_check.py --save-baseline  # after the COO approves a run, record it as the baseline

No database and no secrets are needed, so it runs on every pull request. Output is counts and
pass or fail only: no customer names or amounts are printed.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from digest_engine import SERIES, build_all, weekly_numbers  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
BASELINE = ROOT / "tests" / "baseline.json"
WEEKS = 4
TABLES = ["contracts", "customers", "invoices", "payments", "ar_aging", "arr_movements_monthly",
          "leads", "opportunities", "tickets", "tickets_monthly"]


def load():
    raw = {}
    for t in TABLES:
        files = list(DATA.rglob(f"{t}.csv"))
        if not files:
            sys.exit(f"Missing data/{t}.csv")
        raw[t] = pd.read_csv(files[0], low_memory=False)
    return raw


def snapshot():
    weeks, checks = build_all(load())
    rows = weekly_numbers(weeks)[-WEEKS:]
    flags = {w["week_start"]: len(w["flags"]) for w in weeks[-WEEKS:]}
    return {
        "weeks": rows,
        "flag_counts": flags,
        "checks": [{"check": c["check"], "period": c["period"], "ok": c["ok"], "digest": c["digest"]} for c in checks],
    }


def same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return bool(np.isclose(float(a), float(b), rtol=0, atol=0.005))


def main():
    current = snapshot()
    if "--save-baseline" in sys.argv:
        BASELINE.parent.mkdir(exist_ok=True)
        BASELINE.write_text(json.dumps(current, indent=1, default=str))
        print(f"Baseline saved: {len(current['weeks'])} weeks, {len(current['checks'])} checks.")
        return
    if not BASELINE.exists():
        sys.exit("No baseline yet. Run with --save-baseline after an approved run.")
    base = json.loads(BASELINE.read_text())

    problems = 0
    by_week = {r["week_start"]: r for r in current["weeks"]}
    for old in base["weeks"]:
        new = by_week.get(old["week_start"])
        if new is None:
            print(f"FAIL week {old['week_start']}: missing from the rebuild")
            problems += 1
            continue
        moved = [k for k in SERIES if k in old and not same(old[k], new.get(k))]
        if moved:
            print(f"FAIL week {old['week_start']}: {len(moved)} number(s) changed ({', '.join(moved)})")
            problems += len(moved)
        else:
            print(f"ok   week {old['week_start']}: all {len(SERIES)} numbers match")
    for wk, n in base["flag_counts"].items():
        if current["flag_counts"].get(wk) != n:
            print(f"FAIL week {wk}: flags went from {n} to {current['flag_counts'].get(wk)}")
            problems += 1
    old_checks = {(c["check"], c["period"]): c for c in base["checks"]}
    new_checks = {(c["check"], c["period"]): c for c in current["checks"]}
    changed = [k for k in old_checks if k not in new_checks or old_checks[k]["ok"] != new_checks[k]["ok"]
               or old_checks[k]["digest"] != new_checks[k]["digest"]]
    if changed:
        print(f"FAIL numbers checks: {len(changed)} of {len(old_checks)} changed")
        problems += len(changed)
    else:
        print(f"ok   numbers checks: all {len(old_checks)} unchanged")

    if problems:
        print(f"\nREPLAY FAILED: {problems} difference(s). Do not merge this change.")
        sys.exit(1)
    print("\nREPLAY PASSED: the change reproduces the approved numbers exactly. Safe to merge.")


if __name__ == "__main__":
    main()
