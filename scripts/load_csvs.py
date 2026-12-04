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
    return create_engine(url, pool_pre_ping=True)


def table_name_for(path: Path) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")
    if name[0].isdigit():
        name = "t_" + name
    return name


def secure_read_only(conn, table: str):
    conn.execute(text(f'alter table public."{table}" enable row level security'))
    conn.execute(text(f'drop policy if exists "public read" on public."{table}"'))
    conn.execute(text(f'create policy "public read" on public."{table}" for select to anon, authenticated using (true)'))
    conn.execute(text(f'grant select on public."{table}" to anon, authenticated'))


def ensure_load_log(engine):
    with engine.begin() as conn:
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
        df["topic"], df["sensitive"] = tags["topic"], tags["sensitive"]
        df = df.drop(columns=[c for c in ("subject", "body", "requester_name", "requester_email") if c in df.columns])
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
