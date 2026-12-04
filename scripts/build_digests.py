"""
Build every weekly digest from the data in Supabase and save them back to Supabase.

Usage (from the project folder, with the virtual environment active):
    python scripts/build_digests.py

Safe to rerun: numbers are rebuilt, but any summary, edits or approval
already saved for a week are kept.
"""

import json
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from digest_engine import build_all, weekly_numbers  # noqa: E402
from load_csvs import get_engine  # noqa: E402

TABLES = ["contracts", "customers", "invoices", "payments", "ar_aging", "arr_movements_monthly",
          "leads", "opportunities", "tickets", "tickets_monthly"]

SCHEMA = """
create table if not exists public.digests (
    week_start date primary key,
    week_end date,
    payload jsonb,
    generated_at timestamptz,
    summary jsonb,
    summary_model text,
    summary_written_at timestamptz,
    status text default 'draft',
    edited_summary text,
    reviewer_note text,
    reviewed_at timestamptz
);
create table if not exists public.numbers_checks (
    id serial primary key,
    check_name text, period text, source_value text, digest_value text,
    ok boolean, level text, note text, checked_at timestamptz
);
create table if not exists public.weekly_numbers (
    week_start date primary key,
    arr numeric, arr_change numeric, cash numeric, overdue numeric, leads numeric, lead_reply numeric,
    pipeline numeric, won_value numeric, tickets numeric, sla numeric, csat numeric, ent_missed numeric,
    nrr numeric, demo_within_hour numeric, backlog numeric
);
alter table public.weekly_numbers enable row level security;
drop policy if exists "public read" on public.weekly_numbers;
create policy "public read" on public.weekly_numbers for select to anon, authenticated using (true);
grant select on public.weekly_numbers to anon, authenticated;
create table if not exists public.digest_feedback (
    id bigserial primary key,
    week_start date,
    item text,
    verdict text check (verdict in ('right', 'wrong')),
    note text,
    created_at timestamptz default now()
);

alter table public.digests enable row level security;
alter table public.numbers_checks enable row level security;
alter table public.digest_feedback enable row level security;

drop policy if exists "public read" on public.digests;
create policy "public read" on public.digests for select to anon, authenticated using (true);
drop policy if exists "review update" on public.digests;
create policy "review update" on public.digests for update to anon, authenticated using (true) with check (true);
grant select on public.digests to anon, authenticated;
revoke update on public.digests from anon, authenticated;
grant update (status, edited_summary, reviewer_note, reviewed_at) on public.digests to anon, authenticated;

drop policy if exists "public read" on public.numbers_checks;
create policy "public read" on public.numbers_checks for select to anon, authenticated using (true);
grant select on public.numbers_checks to anon, authenticated;

drop policy if exists "public read" on public.digest_feedback;
create policy "public read" on public.digest_feedback for select to anon, authenticated using (true);
drop policy if exists "public insert" on public.digest_feedback;
create policy "public insert" on public.digest_feedback for insert to anon, authenticated with check (true);
grant select, insert on public.digest_feedback to anon, authenticated;
grant usage, select on sequence public.digest_feedback_id_seq to anon, authenticated;
"""


def main():
    engine = get_engine()
    raw = {t: pd.read_sql(f'select * from public."{t}"', engine) for t in TABLES}
    weeks, checks = build_all(raw)

    now = pd.Timestamp.now(tz="UTC")
    with engine.begin() as conn:
        for stmt in [s for s in SCHEMA.split(";") if s.strip()]:
            conn.execute(text(stmt))
        for w in weeks:
            conn.execute(text("""
                insert into public.digests (week_start, week_end, payload, generated_at)
                values (:ws, :we, cast(:p as jsonb), :g)
                on conflict (week_start) do update
                  set week_end = excluded.week_end, payload = excluded.payload, generated_at = excluded.generated_at
            """), {"ws": w["week_start"], "we": w["week_end"], "p": json.dumps(w, default=str), "g": now})
        conn.execute(text("delete from public.weekly_numbers"))
        rows = weekly_numbers(weeks)
        cols = [c for c in rows[0] if c != "week_start"]
        conn.execute(text(f"insert into public.weekly_numbers (week_start, {', '.join(cols)}) "
                          f"values (:week_start, {', '.join(':' + c for c in cols)})"), rows)
        conn.execute(text("delete from public.numbers_checks"))
        for c in checks:
            conn.execute(text("""
                insert into public.numbers_checks (check_name, period, source_value, digest_value, ok, level, note, checked_at)
                values (:c, :p, :s, :d, :ok, :lv, :n, :t)
            """), {"c": c["check"], "p": c["period"], "s": c["source"], "d": c["digest"], "ok": c["ok"],
                   "lv": c.get("level", "ok" if c["ok"] else "fail"), "n": c["note"], "t": now})

    passed = sum(1 for c in checks if c["ok"])
    print(f"Built {len(weeks)} weekly digests ({weeks[0]['week_start']} to {weeks[-1]['week_start']}).")
    print(f"Numbers checks: {passed} of {len(checks)} pass.")
    for c in checks:
        if not c["ok"]:
            print(f"  Check: {c['check']} ({c['period']}): {c['digest']}. {c['note']}")


if __name__ == "__main__":
    main()
