# Monday Digest for Ledgerline (OPS-1)

The weekly company metrics digest, built automatically from source records every Monday morning, explained, checked, and approved by the COO before it goes out.

**Live tool:** https://ledgerline-challenge-joanna-web.vercel.app

## What it does

| Today | With Monday Digest |
|---|---|
| The COO asks each function head for numbers | Numbers are rebuilt from the records themselves: contracts, invoices, payments, leads, deals, tickets |
| Numbers are a week old when they arrive | A scheduled job runs at 6am Monday with data through Sunday |
| A short comment says what changed | Every number shows what moved it: named accounts, invoices, channels, tickets |
| Nobody checks the numbers tie | A numbers-check panel ties every week back to the ARR file, the QuickBooks aging report and the monthly support report |

Seven numbers each week: ARR and its movements, customers won and lost, cash collected, overdue invoices, leads and time to first reply, new business pipeline, and support.

## What is AI and what is not

| Step | Who | Why |
|---|---|---|
| Every number, driver and flag | Code | Numbers must tie to the books. No AI touches a figure |
| Ticket topics | Code (keyword rules) | The support policy bars sending ticket text to a new vendor without a data processing agreement |
| The written summary | Claude | Turns 40 facts into 5 lines a busy leader reads. Gets only computed facts, never ticket text |
| Checking the summary | Code | Any number in the summary that is not in the facts is marked in red |
| Approving and sending | The COO | Nothing goes out unreviewed. Right/Wrong marks on each line are saved |

## Where it gets things wrong (known limits)

- Receipt matching guessed 78 of 79 receipts right in the replay; one went to the wrong invoice of the same customer.
- Lead reply time for the latest week looks better than it is, because the slowest leads have not been answered yet. The digest flags this.
- 95 tickets show a reply logged before the ticket was created. They are counted as on time, as the Zendesk report does.
- Response target uses working hours of 8am to 6pm Central from the SLA policy; it lands within 1.5 points of the monthly support report.
- Written-off invoices are left out of overdue entirely, because the write-off date is not recorded.

## Run it

```bash
cd ~/ledgerline
source .venv/bin/activate
python scripts/load_csvs.py          # load the data room CSVs in data/ into Supabase
python scripts/build_digests.py      # work out every week's numbers and checks
python scripts/write_summaries.py    # draft summaries with Claude for weeks that have none
```

Setup from scratch: copy `.env.example` to `.env`, add the Supabase session pooler connection string and an Anthropic API key, then `pip install -r requirements.txt`. Put the Supabase URL and publishable key in `web/config.js`.

The GitHub Action in `.github/workflows/monday-digest.yml` runs the last two steps every Monday. It needs repository secrets `DATABASE_URL` and `ANTHROPIC_API_KEY`.

## Files

| Path | What it is |
|---|---|
| `scripts/digest_engine.py` | All the number work: weekly figures, drivers, flags, numbers checks |
| `scripts/build_digests.py` | Runs the engine on Supabase data and saves each week |
| `scripts/write_summaries.py` | Drafts the summary with Claude and checks its numbers |
| `scripts/load_csvs.py` | Loads CSVs into Supabase, read-only to the web page |
| `web/` | The review page on Vercel |
| `data/` | The Ledgerline data room (fictional) |
