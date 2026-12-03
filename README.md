# Ledgerline tool

Starter kit for the AI Operator challenge. Data loads from CSV into Supabase; a static page on Vercel reads it.

## Folder layout

| Path | What it is |
|---|---|
| `data/` | Put the data room CSVs here (subfolders are fine) |
| `scripts/load_csvs.py` | Loads every CSV in `data/` into Supabase, one table per file, read-only to the web page |
| `scripts/test_ai.py` | Checks your Anthropic key works |
| `web/` | The page Vercel serves. `config.js` holds the Supabase URL and publishable key |
| `.env` | Your secrets (database connection string, AI key). Never committed |

## Setup (run once, the night before)

1. Make the project folder from the starter kit and install the Python packages:

```bash
cd ~/Downloads
unzip -o ledgerline-starter_v1.zip -d ~/
cd ~/ledgerline
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
open -e .env
```

2. In Supabase, create a project, click **Connect** at the top, choose **Session pooler**, copy the URI into `DATABASE_URL` in `.env`, and put in your database password. Add your Anthropic key to `ANTHROPIC_API_KEY`. Save.

3. Test the database and AI key:

```bash
cd ~/ledgerline
source .venv/bin/activate
python scripts/load_csvs.py
python scripts/test_ai.py
```

4. Fill in `web/config.js` with the **Project URL** and **Publishable key** from Supabase (**Project Settings** > **API Keys** and **Data API**).

5. Push to GitHub and deploy on Vercel (root directory `web`, framework preset **Other**).

## On the day

```bash
cd ~/ledgerline
source .venv/bin/activate
rm data/sample_test.csv
python scripts/load_csvs.py --drop sample_test
python scripts/load_csvs.py
```

Check the printed row counts against the data room list (for example tickets 1,041).

## Running it

Replace this section before handing in: what the tool does, how to open it, and how to rerun the AI step.
