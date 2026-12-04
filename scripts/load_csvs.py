"""
Load every CSV in the data/ folder into Supabase as its own table.

Usage (from the project folder, with the virtual environment active):
    python scripts/load_csvs.py                 # load every CSV in data/ (and its subfolders)
    python scripts/load_csvs.py tickets.csv     # load only the named file(s)
    python scripts/load_csvs.py --drop sample_test   # remove a table you no longer want

What it does for each CSV:
  1. Creates (or replaces) a table named after the file, e.g. tickets.csv -> tickets
  2. Turns on row level security and adds a read-only policy, so the web page
     can read the table with the publishable key but nobody can change it
  3. Records the table name and row count in a load_log table, so you can
     check the counts against the data room list
"""

import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

load_dotenv(ROOT / ".env")


def get_engine():
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        sys.exit("DATABASE_URL is missing. Copy .env.example to .env and paste your Supabase connection string.")
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    elif url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://"):]
    # hide_parameters: if a database call fails, the error never echoes customer data into the logs
    return create_engine(url, pool_pre_ping=True, hide_parameters=True)


def table_name_for(path: Path) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")
    if name[0].isdigit():
        name = "t_" + name
    return name


# Access: only signed-in people on the approved list (public.allowed_users) can read anything.
ACCESS_SQL = """
create table if not exists public.allowed_users (email text primary key, name text, role text);
alter table public.allowed_users enable row level security;
drop policy if exists "self read" on public.allowed_users;
create policy "self read" on public.allowed_users for select to authenticated
  using (lower(email) = lower(coalesce(auth.jwt() ->> 'email', '')));
revoke all on public.allowed_users from anon;
grant select on public.allowed_users to authenticated;
create or replace function public.is_allowed() returns boolean language sql stable security definer set search_path = public as $$
  select exists (select 1 from public.allowed_users where lower(email) = lower(coalesce(auth.jwt() ->> 'email', '')))
$$;
revoke all on function public.is_allowed() from public, anon;
grant execute on function public.is_allowed() to authenticated
"""


def ensure_access(conn):
    for stmt in [x for x in ACCESS_SQL.split(";\n") if x.strip()]:
        conn.execute(text(stmt))


def secure_read_only(conn, table: str):
    """Read-only for approved, signed-in users. Nothing for anyone else."""
    conn.execute(text(f'alter table public."{table}" enable row level security'))
    conn.execute(text(f'drop policy if exists "public read" on public."{table}"'))
    conn.execute(text(f'drop policy if exists "approved read" on public."{table}"'))
    conn.execute(text(f'create policy "approved read" on public."{table}" for select to authenticated using (public.is_allowed())'))
    conn.execute(text(f'revoke all on public."{table}" from anon'))
    conn.execute(text(f'grant select on public."{table}" to authenticated'))


def ensure_load_log(engine):
    with engine.begin() as conn:
        ensure_access(conn)
        conn.execute(text(
            """
            create table if not exists public.load_log (
                table_name text primary key,
                source_file text,
                row_count integer,
                loaded_at timestamptz
            )
            """
        ))
        secure_read_only(conn, "load_log")


def drop_table(engine, table: str):
    with engine.begin() as conn:
        conn.execute(text(f'drop table if exists public."{table}"'))
        conn.execute(text("delete from public.load_log where table_name = :t"), {"t": table})
    print(f"Dropped table {table}")


def load_file(engine, path: Path):
    table = table_name_for(path)
    df = pd.read_csv(path, low_memory=False)
    df.columns = [re.sub(r"[^a-z0-9]+", "_", str(c).lower()).strip("_") for c in df.columns]
    if table == "tickets" and "body" in df.columns:
        # Ticket text stays in Zendesk: tag topics now, then drop the text and requester details before storing.
        from digest_engine import ticket_tags
        tags = ticket_tags(df)
        for c in tags.columns:   # topic, sensitive, invoice numbers named, money question
            df[c] = tags[c]
        df = df.drop(columns=[c for c in ("subject", "body", "requester_name", "requester_email") if c in df.columns])
    if table == "help_center_articles" and "body" in df.columns:
        df = df.drop(columns=["body"])   # only titles and dates are needed
        print("  tickets: topics tagged, ticket text and requester details removed before loading")

    try:
        df.to_sql(table, engine, schema="public", if_exists="replace", index=False,
                  chunksize=1000, method="multi")
    except Exception as exc:  # most often: a view depends on this table
        print(f"  !! Could not replace {table}: {exc.__class__.__name__}. "
              f"If you built a view on this table, drop the view first, then rerun.")
        return

    with engine.begin() as conn:
        secure_read_only(conn, table)
        conn.execute(text(
            """
            insert into public.load_log (table_name, source_file, row_count, loaded_at)
            values (:t, :f, :n, :ts)
            on conflict (table_name) do update
              set source_file = excluded.source_file,
                  row_count = excluded.row_count,
                  loaded_at = excluded.loaded_at
            """
        ), {"t": table, "f": str(path.relative_to(DATA_DIR)), "n": len(df),
            "ts": datetime.now(timezone.utc)})

    print(f"  {table:<32} {len(df):>7,} rows   ({path.relative_to(DATA_DIR)})")


def main():
    args = sys.argv[1:]
    engine = get_engine()

    if args[:1] == ["--drop"]:
        for t in args[1:]:
            drop_table(engine, t)
        return

    ensure_load_log(engine)

    files = sorted(DATA_DIR.rglob("*.csv"))
    if args:
        wanted = {a.lower() for a in args}
        files = [f for f in files if f.name.lower() in wanted]
    if not files:
        sys.exit(f"No CSV files found in {DATA_DIR}")

    print(f"Loading {len(files)} file(s) into Supabase...")
    for f in files:
        load_file(engine, f)
    print("Done. Compare the row counts above with the data room list.")


if __name__ == "__main__":
    main()
