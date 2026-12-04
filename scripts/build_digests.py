"""
Build every weekly digest from the data in Supabase and save them back to Supabase.

Usage (from the project folder, with the virtual environment active):
    python scripts/build_digests.py

Safe to rerun: numbers are rebuilt, but any summary, edits or approval
already saved for a week are kept.
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from digest_engine import SERIES, build_all, weekly_numbers  # noqa: E402
from load_csvs import ensure_access, get_engine, secure_read_only  # noqa: E402
from digest_engine import AS_OF  # noqa: E402

# Production system each dataset comes from. For the challenge they are loaded from data room exports.
SOURCES = [
    ("Finance ARR sheet (master)", "contracts", "contracts", "term_start", "ARR, retention, new and lost customers",
     "Finance updates the sheet; signed order forms in DocuSign are the backup. If stale, ask Dana Ruiz for the latest sheet."),
    ("Finance ARR sheet (master)", "customers", "customers", "signup_date", "Customer names, plans, account managers",
     "Same sheet as contracts. New customers missing here show as unmapped."),
    ("QuickBooks Online", "invoices", "invoices", "issue_date", "Overdue invoices, collections",
     "Reconnect: QuickBooks app in the Intuit developer portal, sign in as a company admin, authorize. The refresh token lasts 100 days of inactivity."),
    ("QuickBooks Online", "AR aging report", "ar_aging", "issue_date", "Overdue check (must tie)",
     "Same connection as invoices."),
    ("Stripe and bank", "payments", "payments", "received_date", "Cash collected, unmatched payments",
     "Stripe: create a new restricted read-only key and update the STRIPE_RESTRICTED_KEY secret. Bank receipts arrive through the QuickBooks bank feed."),
    ("HubSpot", "leads", "leads", "created_at", "Leads, demo response time",
     "A super admin opens the Monday Digest private app, copies the token from the Auth tab, updates HUBSPOT_TOKEN."),
    ("HubSpot", "deals", "opportunities", "created_date", "Pipeline, bookings, losses", "Same connection as leads."),
    ("Zendesk", "tickets (no ticket text)", "tickets", "created_at", "Tickets, response target, satisfaction, topic tags",
     "Admin Center, Apps and integrations, APIs, Zendesk API: add a new token, update ZENDESK_TOKEN. Topics, escalation flags and the invoice numbers a ticket names come from Zendesk tags; ticket text is never pulled."),
    ("Zendesk", "monthly support report", "tickets_monthly", "month", "Support check (must tie), history before July 2026",
     "Same connection as tickets."),
    ("Finance", "monthly ARR bridge", "arr_movements_monthly", "month", "ARR and retention check (must tie)",
     "Updated by finance after month-end close."),
    ("Zendesk", "help centre articles (titles and dates)", "help_center_articles", "last_updated", "Whether a topic surge has out-of-date help articles",
     "Same connection as tickets. Article text is not stored."),
]
DAILY = {"payments", "leads", "tickets"}

TABLES = ["contracts", "customers", "invoices", "payments", "ar_aging", "arr_movements_monthly",
          "leads", "opportunities", "tickets", "tickets_monthly", "help_center_articles"]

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
drop table if exists public.weekly_numbers;
create table public.weekly_numbers (week_start date primary key, __COLS__);
create table if not exists public.sources (
    id serial primary key, system text, dataset text, used_for text, records integer,
    oldest_record text, newest_record text, refreshed_at timestamptz, status text
);
alter table public.sources enable row level security;
drop policy if exists "public read" on public.sources;
create policy "public read" on public.sources for select to authenticated using (public.is_allowed());
grant select on public.sources to authenticated;
create table if not exists public.pipeline_runs (
    id bigserial primary key, run_at timestamptz, trigger text, weeks_built integer,
    checks_passed integer, checks_total integer, data_as_of text
);
alter table public.pipeline_runs enable row level security;
drop policy if exists "public read" on public.pipeline_runs;
create policy "public read" on public.pipeline_runs for select to authenticated using (public.is_allowed());
grant select on public.pipeline_runs to authenticated;
alter table public.weekly_numbers enable row level security;
drop policy if exists "public read" on public.weekly_numbers;
create policy "public read" on public.weekly_numbers for select to authenticated using (public.is_allowed());
grant select on public.weekly_numbers to authenticated;
create table if not exists public.dispute_tracking (
    id bigserial primary key, customer_id text, customer text, owner text, due_date date, status text,
    note text, set_by text, created_at timestamptz default now()
);
alter table public.dispute_tracking enable row level security;
drop policy if exists "approved read" on public.dispute_tracking;
create policy "approved read" on public.dispute_tracking for select to authenticated using (public.is_allowed());
drop policy if exists "approved insert" on public.dispute_tracking;
create policy "approved insert" on public.dispute_tracking for insert to authenticated with check (public.is_allowed());
grant select, insert on public.dispute_tracking to authenticated;
grant usage, select on sequence public.dispute_tracking_id_seq to authenticated;
revoke all on public.dispute_tracking from anon;
create table if not exists public.match_overrides (
    id bigserial primary key, payment_id text, invoice_id text, decided_by text, note text,
    created_at timestamptz default now()
);
alter table public.match_overrides enable row level security;
drop policy if exists "public read" on public.match_overrides;
create policy "public read" on public.match_overrides for select to authenticated using (public.is_allowed());
drop policy if exists "public insert" on public.match_overrides;
create policy "public insert" on public.match_overrides for insert to authenticated with check (public.is_allowed());
grant select, insert on public.match_overrides to authenticated;
grant usage, select on sequence public.match_overrides_id_seq to authenticated;
drop table if exists public.definition_changes;
create table public.definition_changes (
    id text primary key, effective_date date, metrics text, change_type text, before text, after text,
    old_source text, new_source text, why text, history text, history_from text,
    approver text, approver_role text, approved_on text, status text, impact jsonb
);
alter table public.definition_changes enable row level security;
drop policy if exists "approved read" on public.definition_changes;
create policy "approved read" on public.definition_changes for select to authenticated using (public.is_allowed());
grant select on public.definition_changes to authenticated;
create table if not exists public.app_settings (key text primary key, value text, updated_at timestamptz);
alter table public.app_settings enable row level security;
drop policy if exists "public read" on public.app_settings;
create policy "public read" on public.app_settings for select to authenticated using (public.is_allowed());
grant select on public.app_settings to authenticated;
alter table public.sources add column if not exists fix text;
revoke all on all tables in schema public from anon;
revoke all on all sequences in schema public from anon;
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
-- What the reviewer decided about a line, and who fixes it going forward
alter table public.digest_feedback add column if not exists line_text text;
alter table public.digest_feedback add column if not exists area text;
alter table public.digest_feedback add column if not exists owner text;
alter table public.digest_feedback add column if not exists reason text;
alter table public.digest_feedback add column if not exists action text;
alter table public.digest_feedback add column if not exists corrected_text text;
alter table public.digest_feedback add column if not exists fixer text;
alter table public.digest_feedback add column if not exists reviewer text;
alter table public.digest_feedback add column if not exists status text default 'open';
alter table public.digest_feedback add column if not exists resolved_note text;
alter table public.digest_feedback add column if not exists resolved_at timestamptz;
alter table public.digest_feedback enable row level security;

drop policy if exists "public read" on public.digests;
create policy "public read" on public.digests for select to authenticated using (public.is_allowed());
drop policy if exists "review update" on public.digests;
create policy "review update" on public.digests for update to authenticated using (public.is_allowed()) with check (public.is_allowed());
grant select on public.digests to authenticated;
revoke all on public.digests from anon;
revoke update on public.digests from authenticated;
grant update (status, edited_summary, reviewer_note, reviewed_at) on public.digests to authenticated;

drop policy if exists "public read" on public.numbers_checks;
create policy "public read" on public.numbers_checks for select to authenticated using (public.is_allowed());
grant select on public.numbers_checks to authenticated;

drop policy if exists "public read" on public.digest_feedback;
create policy "public read" on public.digest_feedback for select to authenticated using (public.is_allowed());
drop policy if exists "public insert" on public.digest_feedback;
create policy "public insert" on public.digest_feedback for insert to authenticated with check (public.is_allowed());
grant select, insert on public.digest_feedback to authenticated;
drop policy if exists "review update" on public.digest_feedback;
create policy "review update" on public.digest_feedback for update to authenticated using (public.is_allowed()) with check (public.is_allowed());
grant update (status, resolved_note, resolved_at) on public.digest_feedback to authenticated;
grant usage, select on sequence public.digest_feedback_id_seq to authenticated;
"""


ACCESS_FILE = Path(__file__).resolve().parent.parent / "access" / "allowed_users.csv"


def sync_allowed_users(conn):
    """The approved list lives in access/allowed_users.csv (email, name, role). Each run makes the
    database match the file, so removing someone from the file removes their access."""
    if not ACCESS_FILE.exists():
        print("  No access/allowed_users.csv: nobody can sign in until it exists.")
        return
    people = pd.read_csv(ACCESS_FILE).fillna("")
    conn.execute(text("delete from public.allowed_users"))
    for r in people.itertuples():
        conn.execute(text("insert into public.allowed_users (email, name, role) values (lower(:e), :n, :r)"),
                     {"e": r.email.strip(), "n": r.name, "r": r.role})
    print(f"  Approved users: {len(people)}")


def main():
    engine = get_engine()
    with engine.begin() as conn:
        ensure_access(conn)
        sync_allowed_users(conn)
        loaded = []
        if conn.execute(text("select to_regclass('public.load_log')")).scalar():
            loaded = [r[0] for r in conn.execute(text("select table_name from public.load_log"))]
        for t in sorted(set(TABLES + loaded + ["load_log"])):
            if conn.execute(text("select to_regclass(:t)"), {"t": f"public.{t}"}).scalar():
                secure_read_only(conn, t)
        schema = SCHEMA.replace("__COLS__", ", ".join(f"{k} numeric" for k in SERIES))
        for stmt in [s for s in schema.split(";") if s.strip()]:
            conn.execute(text(stmt))
    raw = {t: pd.read_sql(f'select * from public."{t}"', engine) for t in TABLES + ["match_overrides", "dispute_tracking"]}
    cf = Path(__file__).resolve().parent.parent / "definitions" / "changes.csv"
    if cf.exists():
        dfc = pd.read_csv(cf, dtype=str).fillna("")
        raw["approved_definitions"] = dfc[(dfc.status.str.lower() == "approved") & (dfc.approved_on != "") & (dfc.approver != "")].id.tolist()
    releases_file = Path(__file__).resolve().parent.parent / "config" / "releases.csv"
    if releases_file.exists():
        raw["releases"] = pd.read_csv(releases_file)
    weeks, checks = build_all(raw)

    ai = "on" if os.getenv("AI_DRAFTS", "off").strip().lower() == "on" else "off"
    changes_file = Path(__file__).resolve().parent.parent / "definitions" / "changes.csv"
    defs = pd.read_csv(changes_file, dtype=str).fillna("") if changes_file.exists() else pd.DataFrame()
    now = pd.Timestamp.now(tz="UTC")
    with engine.begin() as conn:
        conn.execute(text("delete from public.definition_changes"))
        cols = ["id", "effective_date", "metrics", "change_type", "before", "after", "old_source", "new_source", "why",
                "history", "history_from", "approver", "approver_role", "approved_on", "status"]
        for r in defs.to_dict("records"):
            row = {c: (str(r.get(c, "")).strip() or None) for c in cols}
            impact_file = changes_file.parent / "impact" / f"{r.get('id', '')}.json"
            row["impact"] = impact_file.read_text() if impact_file.exists() else None
            conn.execute(text(f"""insert into public.definition_changes ({", ".join(cols)}, impact)
                values ({", ".join(":" + c for c in cols)}, cast(:impact as jsonb))"""), row)
        conn.execute(text("""insert into public.app_settings (key, value, updated_at) values ('ai_drafts', :v, now())
                             on conflict (key) do update set value = excluded.value, updated_at = excluded.updated_at"""), {"v": ai})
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

        # Where each number comes from: production system, dataset, how current it is
        conn.execute(text("delete from public.sources"))
        for system, dataset, table, col, used, fix in SOURCES:
            df = raw[table]
            vals = pd.to_datetime(df[col], errors="coerce") if col else None
            newest = None if vals is None else vals.max()
            stale = newest is not None and (AS_OF.normalize() - newest.normalize()).days > 2 and table in DAILY
            conn.execute(text("""
                insert into public.sources (system, dataset, used_for, records, oldest_record, newest_record, refreshed_at, status, fix)
                values (:s, :d, :u, :n, :o, :w, :t, :st, :fx)
            """), {"s": system, "d": dataset, "u": used, "n": len(df), "fx": fix,
                   "o": None if vals is None else vals.min().strftime("%Y-%m-%d"),
                   "w": None if vals is None else newest.strftime("%Y-%m-%d"), "t": now,
                   "st": "Stale" if stale else "Current"})
        passed_n = sum(1 for c in checks if c["ok"])
        conn.execute(text("""
            insert into public.pipeline_runs (run_at, trigger, weeks_built, checks_passed, checks_total, data_as_of)
            values (:t, :g, :w, :p, :c, :a)
        """), {"t": now, "g": "Scheduled (GitHub Actions)" if os.getenv("GITHUB_ACTIONS") else "Manual run",
               "w": len(weeks), "p": passed_n, "c": len(checks), "a": AS_OF.strftime("%Y-%m-%d")})

    passed = sum(1 for c in checks if c["ok"])
    print(f"Built {len(weeks)} weekly digests ({weeks[0]['week_start']} to {weeks[-1]['week_start']}).")
    print(f"Numbers checks: {passed} of {len(checks)} pass.")
    print(f"AI drafts: {ai} (set AI_DRAFTS=on in .env or the GitHub variable once the Anthropic DPA is signed).")
    for c in checks:
        if not c["ok"]:
            # Logs carry counts and pass/fail only. Customer-level detail stays in the database.
            print(f"  Needs review: {c['check']} ({c['period']}): {c['digest']}. Details on the Data sources page.")


if __name__ == "__main__":
    main()
