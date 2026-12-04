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
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from digest_engine import SERIES, build_all, weekly_numbers  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
BASELINE = ROOT / "tests" / "baseline.json"
CHANGES = ROOT / "definitions" / "changes.csv"
IMPACT = ROOT / "definitions" / "impact"
COLUMNS = ["id", "effective_date", "metrics", "change_type", "before", "after", "old_source", "new_source", "why",
           "history", "history_from", "approver", "approver_role", "approved_on", "status"]
REQUIRED = ["effective_date", "metrics", "change_type", "before", "after", "why", "history",
            "approver", "approver_role", "approved_on"]
TYPES = {"calculation", "data source", "both"}
HISTORY = {"backfilled", "forward only"}
# Numbers worked out from another number move with it, so the record only needs the main one.
FOLLOWS = {"arr": ["arr_change"]}
WEEKS = 4
TABLES = ["contracts", "customers", "invoices", "payments", "ar_aging", "arr_movements_monthly",
          "leads", "opportunities", "tickets", "tickets_monthly", "help_center_articles"]


def load():
    raw = {}
    for t in TABLES:
        files = list(DATA.rglob(f"{t}.csv"))
        if not files:
            sys.exit(f"Missing data/{t}.csv")
        raw[t] = pd.read_csv(files[0], low_memory=False)
    if (ROOT / "config" / "releases.csv").exists():
        raw["releases"] = pd.read_csv(ROOT / "config" / "releases.csv")
    return raw


def snapshot():
    raw = load()
    raw["approved_definitions"] = approved_changes()[0].id.tolist()
    weeks, checks = build_all(raw)
    rows = weekly_numbers(weeks)[-WEEKS:]
    flags = {w["week_start"]: len(w["flags"]) for w in weeks[-WEEKS:]}
    return {
        "weeks": rows,
        "flag_counts": flags,
        "checks": [{"check": c["check"], "period": c["period"], "ok": c["ok"], "digest": c["digest"]} for c in checks],
    }


def monday(day):
    d = pd.Timestamp(day)
    return (d - pd.Timedelta(days=d.weekday())).strftime("%Y-%m-%d")


def approved_changes():
    """Approved rows with every field the digest needs to explain the change, and a list of incomplete ones."""
    if not CHANGES.exists():
        return pd.DataFrame(columns=COLUMNS), []
    df = pd.read_csv(CHANGES, dtype=str).fillna("")
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = ""
    df = df[df.status.str.strip().str.lower() == "approved"]
    ok, incomplete = [], []
    for r in df.to_dict("records"):
        missing = [c for c in REQUIRED if not str(r[c]).strip()]
        if r["change_type"].strip().lower() not in TYPES:
            missing.append("change_type (calculation, data source or both)")
        if r["history"].strip().lower() not in HISTORY:
            missing.append("history (backfilled or forward only)")
        if r["history"].strip().lower() == "backfilled" and not r["history_from"].strip():
            missing.append("history_from")
        if r["change_type"].strip().lower() in ("data source", "both") and not r["new_source"].strip():
            missing.append("new_source")
        (incomplete if missing else ok).append((r, missing))
    good = pd.DataFrame([r for r, _ in ok], columns=COLUMNS)
    return good, [f"'{r['id']}' is marked approved but is missing: {', '.join(m)}" for r, m in incomplete]


def same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return bool(np.isclose(float(a), float(b), rtol=0, atol=0.005))


def main():
    current = snapshot()
    ok_changes, incomplete = approved_changes()
    if "--save-baseline" in sys.argv:
        BASELINE.parent.mkdir(exist_ok=True)
        current["changes_included"] = sorted(ok_changes.id.tolist())
        BASELINE.write_text(json.dumps(current, indent=1, default=str))
        print(f"Baseline saved: {len(current['weeks'])} weeks, {len(current['checks'])} checks.")
        return
    if not BASELINE.exists():
        sys.exit("No baseline yet. Run with --save-baseline after an approved run.")
    base = json.loads(BASELINE.read_text())

    # Signed-off definition changes not yet in the baseline: their metrics may move, nothing else may.
    # A forward-only change (new data with no history) may move its metrics only from its effective week on;
    # earlier weeks keep the old definition and must match the baseline exactly.
    pending = ok_changes[~ok_changes.id.isin(base.get("changes_included", []))]
    rules = []
    for r in pending.itertuples():
        mets = set(m.strip() for m in r.metrics.split(";") if m.strip())
        mets |= {f for m in list(mets) for f in FOLLOWS.get(m, [])}
        start = monday(r.effective_date) if r.history.strip().lower() == "forward only" else ""
        rules.append((mets, start))
        print(f"note signed-off definition change '{r.id}' ({r.approver}, {r.approved_on}, {r.history}) allows: {r.metrics}")
    allowed = set().union(*[m for m, _ in rules]) if rules else set()

    def allowed_in(week):
        return set().union(*[m for m, start in rules if not start or week >= start]) if rules else set()

    problems = 0
    expected = 0
    for msg in incomplete:
        print(f"FAIL definition change {msg}")
        problems += 1
    by_week = {r["week_start"]: r for r in current["weeks"]}
    for old in base["weeks"]:
        new = by_week.get(old["week_start"])
        if new is None:
            print(f"FAIL week {old['week_start']}: missing from the rebuild")
            problems += 1
            continue
        moved = [k for k in SERIES if k in old and not same(old[k], new.get(k))]
        surprise = [k for k in moved if k not in allowed_in(old["week_start"])]
        if surprise:
            print(f"FAIL week {old['week_start']}: {len(surprise)} number(s) changed with no signed-off definition change ({', '.join(surprise)})")
            problems += len(surprise)
        elif moved:
            print(f"exp  week {old['week_start']}: {len(moved)} number(s) changed as signed off ({', '.join(moved)})")
            expected += len(moved)
        else:
            print(f"ok   week {old['week_start']}: all {len(SERIES)} numbers match")
    for wk, n in base["flag_counts"].items():
        if current["flag_counts"].get(wk) != n:
            if allowed:
                print(f"exp  week {wk}: flags went from {n} to {current['flag_counts'].get(wk)} (follows the signed-off change)")
                expected += 1
            else:
                print(f"FAIL week {wk}: flags went from {n} to {current['flag_counts'].get(wk)}")
                problems += 1
    old_checks = {(c["check"], c["period"]): c for c in base["checks"]}
    new_checks = {(c["check"], c["period"]): c for c in current["checks"]}
    changed = [k for k in old_checks if k not in new_checks or old_checks[k]["ok"] != new_checks[k]["ok"]
               or old_checks[k]["digest"] != new_checks[k]["digest"]]
    if changed and "numbers_checks" in allowed:
        print(f"exp  numbers checks: {len(changed)} of {len(old_checks)} changed as signed off")
        expected += len(changed)
    elif changed:
        print(f"FAIL numbers checks: {len(changed)} of {len(old_checks)} changed")
        problems += len(changed)
    else:
        print(f"ok   numbers checks: all {len(old_checks)} unchanged")

    # Record the impact of each signed-off change: the latest week's number the old way and the new way.
    # The digest shows it to readers. In GitHub the file must already be committed and match.
    if len(pending) and base["weeks"]:
        last = base["weeks"][-1]
        rebuilt = by_week.get(last["week_start"], {})
        IMPACT.mkdir(parents=True, exist_ok=True)
        for r in pending.itertuples():
            mets = [m.strip() for m in r.metrics.split(";") if m.strip() in SERIES]
            impact = {"week": last["week_start"], "metrics": {
                m: {"old": None if last.get(m) is None else round(float(last[m]), 2),
                    "new": None if rebuilt.get(m) is None else round(float(rebuilt[m]), 2)} for m in mets}}
            f = IMPACT / f"{r.id}.json"
            saved = json.loads(f.read_text()) if f.exists() else None
            if saved == impact:
                print(f"ok   impact for '{r.id}' recorded and current")
            elif os.getenv("GITHUB_ACTIONS"):
                print(f"FAIL impact for '{r.id}' is not recorded. Run the replay check on your computer and commit definitions/impact/{r.id}.json")
                problems += 1
            else:
                f.write_text(json.dumps(impact, indent=1))
                print(f"note impact for '{r.id}' written to definitions/impact/{r.id}.json: commit this file with the change")

    if problems:
        print(f"\nREPLAY FAILED: {problems} difference(s). Do not merge this change.")
        sys.exit(1)
    if expected:
        print(f"\nREPLAY PASSED WITH SIGNED-OFF CHANGES: {expected} expected difference(s), nothing else moved. "
              f"Merge, then run --save-baseline.")
        return
    print("\nREPLAY PASSED: the change reproduces the approved numbers exactly. Safe to merge.")


if __name__ == "__main__":
    main()
