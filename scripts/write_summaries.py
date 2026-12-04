"""
Write the draft summary for each weekly digest with Claude, then check every
number in it against the facts the code worked out.

Usage (from the project folder, with the virtual environment active):
    python scripts/write_summaries.py               # weeks that have no summary yet
    python scripts/write_summaries.py --latest      # only the most recent week
    python scripts/write_summaries.py --week 2026-10-26
    python scripts/write_summaries.py --all --force # rewrite every week

What goes to the AI model: the computed numbers, customer names and the
flags. What never goes: ticket text or subjects (support policy: ticket
content must not go to a new vendor without a data processing agreement).
"""

import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_csvs import get_engine  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
MODEL = os.getenv("SUMMARY_MODEL", "claude-sonnet-5-5").strip()
PROMPT_VERSION = "v1"

SYSTEM = """You draft the Monday metrics digest for Ledgerline's leadership team. The COO reviews and edits your draft before anyone sees it.

Rules:
- Use only the facts you are given. Copy every number exactly as it is written in the facts. Do not calculate new numbers: no differences, totals or percentages that are not already in the facts.
- Explain why a number moved only by pointing to a driver, flag or breakdown in the facts. If the facts do not explain a change, say so in "not_explained". Never guess at causes from outside the facts.
- Compare with "typical week" where it helps. Say "typical week", never "median" or "average".
- Plain, direct language for busy executives. Short sentences. No jargon, no em dashes, no exclamation marks, no praise or blame of named employees.
- Treat a partial week, leads still waiting for a reply, and money received but not yet matched as reasons a number may look better or worse than it is, and say so.

Submit your draft with the submit_digest tool: a one-sentence headline, at most 6 changes (most important first), up to 4 items needing attention taken from the flags, and any changes the data does not explain."""


def money(x):
    return None if x is None else (f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}")


def num(x, d=0):
    return None if x is None else f"{x:,.{d}f}"


def facts_for(p):
    """Compact, pre-formatted facts. No ticket text or ticket subjects."""
    m, t = p["metrics"], p["typical"]
    a, c, cash, od, ld, pl, sp = (m[k] for k in ["arr", "customers", "cash", "overdue", "leads", "pipeline", "support"])
    return {
        "week": f"{p['week_start']} to {p['week_end']}", "partial_week": p["partial_week"],
        "arr": {"closing": money(a["value"]), "change_this_week": money(a["change"]),
                "typical_week_change": money(t["arr_change"]),
                "parts": {k: money(v) for k, v in a["parts"]}, "drivers": a["drivers"]},
        "customers": {"active": num(c["value"]), "won_count": c["won"], "lost_count": c["lost"], "won_names": c["won_names"],
                      "lost_customers": [{k: (money(v) if k == "arr" else v) for k, v in x.items()} for x in c["lost_detail"]]},
        "cash": {"collected": money(cash["value"]), "typical_week": money(t["cash"]), "receipts": cash["count"],
                 "received_not_yet_matched": money(cash["unapplied_amount"]),
                 "received_not_yet_matched_count": cash["unapplied_count"]},
        "overdue": {"total": money(od["value"]), "last_week": money(od["prior"]), "invoices": od["count"],
                    "newly_overdue": money(od["newly_overdue"]), "newly_overdue_count": od["newly_overdue_count"],
                    "newly_overdue_top": od["newly_overdue_top"],
                    "paid_off_this_week": money(od["cleared"]), "paid_off_count": od["cleared_count"],
                    "likely_already_paid_not_matched": money(od["likely_already_paid"]),
                    "failed_card_payments": money(od["card_failed"]), "failed_card_count": od["card_failed_count"],
                    "over_60_days": money(od["over_60_days"]), "biggest": od["biggest"],
                    "overdue_with_open_support_ticket": [
                        {"customer": x["customer"], "overdue": money(x["overdue"]), "open_tickets": x["open_tickets"]}
                        for x in od["with_open_tickets"]]},
        "leads": {"leads": ld["value"], "typical_week": num(t["leads"]), "demo_requests": ld["demo_requests"],
                  "typical_hours_to_first_reply": num(ld["reply_hours_typical"], 1),
                  "typical_week_hours_to_first_reply": num(t["lead_reply"], 1),
                  "no_reply_by_monday": ld["still_waiting"], "demo_requests_no_reply": ld["still_waiting_demo"],
                  "share_arriving_after_4pm_or_weekend_pct": num(ld["after_hours_share"]),
                  "typical_hours_to_reply_after_hours": num(ld["after_hours_reply_typical"], 1),
                  "typical_hours_to_reply_daytime": num(ld["daytime_reply_typical"], 1),
                  "not_real_prospects": ld["not_prospects"]},
        "pipeline": {"open_value": money(pl["value"]), "open_deals": pl["open_count"],
                     "created": pl["created"], "created_value": money(pl["created_value"]),
                     "won": pl["won"], "won_value": money(pl["won_value"]), "won_deals": pl["won_names"],
                     "lost": pl["lost"], "lost_value": money(pl["lost_value"]), "loss_reasons": pl["loss_reasons"],
                     "lost_to_competitors": pl["lost_to"], "past_expected_close": pl["slipped"]},
        "support": {"tickets": sp["value"], "typical_week": num(t["tickets"]), "by_category": sp["by_category"],
                    "on_time_first_reply_pct": num(sp["sla_met_pct"]), "typical_week_on_time_pct": num(t["sla"]),
                    "enterprise_tickets": sp["enterprise_tickets"], "enterprise_1_hour_missed": sp["enterprise_missed"],
                    "typical_week_enterprise_missed": num(t["ent_missed"], 1),
                    "satisfied_pct": num(sp["csat_pct"]), "satisfaction_ratings": sp["csat_rated"],
                    "satisfaction_floor_pct": "84", "topics": sp["topics"], "topic_surges": sp["topic_surges"]},
        "flags": p["flags"],
    }


NUM = re.compile(r"\$?\d[\d,]*(?:\.\d+)?")


def numbers_in(s):
    out = set()
    for tok in NUM.findall(s):
        v = tok.replace("$", "").replace(",", "")
        try:
            f = float(v)
        except ValueError:
            continue
        out.add(round(f, 1))
    return out


def verify(summary, facts):
    """Every number the model wrote must appear in the facts. Returns the summary with a
    list of unverified numbers on each line, so the reviewer sees them in red."""
    allowed = numbers_in(json.dumps(facts))
    small = {float(i) for i in range(0, 13)}

    def check(line):
        bad = sorted(n for n in numbers_in(line) if n not in allowed and n not in small)
        return [f"{n:,.1f}".rstrip("0").rstrip(".") for n in bad]

    summary["checks"] = {
        "headline": check(summary.get("headline", "")),
        "changes": [check(c.get("text", "")) for c in summary.get("changes", [])],
        "needs_attention": [check(x) for x in summary.get("needs_attention", [])],
        "not_explained": [check(x) for x in summary.get("not_explained", [])],
    }
    summary["unverified_count"] = sum(len(x) for x in [summary["checks"]["headline"]] +
                                      summary["checks"]["changes"] + summary["checks"]["needs_attention"] +
                                      summary["checks"]["not_explained"])
    return summary


SCHEMA = {
    "type": "object",
    "properties": {
        "headline": {"type": "string", "description": "One sentence on the most important thing this week"},
        "changes": {"type": "array", "maxItems": 6, "items": {
            "type": "object",
            "properties": {
                "metric": {"type": "string", "enum": ["arr", "customers", "cash", "overdue", "leads", "pipeline", "support"]},
                "text": {"type": "string", "description": "What changed and why, one or two sentences"}},
            "required": ["metric", "text"]}},
        "needs_attention": {"type": "array", "maxItems": 4, "items": {"type": "string"}},
        "not_explained": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["headline", "changes", "needs_attention", "not_explained"],
}

LOG_DIR = ROOT / "logs"


def _tool_answer(msg):
    for block in msg.content:
        if getattr(block, "type", "") == "tool_use":
            return dict(block.input)
    return None


def _text_of(msg):
    return "".join(getattr(b, "text", "") for b in msg.content if getattr(b, "type", "") == "text")


def call_model(facts):
    """Ask Claude for the summary through the submit_digest tool, so the answer comes back
    as structured data. Some models refuse a forced tool choice, so the model is asked to
    use the tool, and asked once more if it answers in plain text instead."""
    import anthropic
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    tools = [{"name": "submit_digest", "description": "Submit the drafted digest summary. Always use this tool.",
              "input_schema": SCHEMA}]
    messages = [{"role": "user", "content": "Facts for this week:\n" + json.dumps(facts, indent=1) +
                 "\n\nSubmit your draft with the submit_digest tool."}]
    msg = client.messages.create(model=MODEL, max_tokens=3000, system=SYSTEM, tools=tools, messages=messages)
    answer = _tool_answer(msg)
    if answer is None:
        messages += [{"role": "assistant", "content": msg.content},
                     {"role": "user", "content": "Please submit that draft using the submit_digest tool."}]
        msg = client.messages.create(model=MODEL, max_tokens=3000, system=SYSTEM, tools=tools, messages=messages)
        answer = _tool_answer(msg)
    if answer is None:
        LOG_DIR.mkdir(exist_ok=True)
        (LOG_DIR / "last_model_reply.txt").write_text(_text_of(msg) or str(msg.content))
        raise ValueError(f"no structured answer (stop reason: {msg.stop_reason}); reply saved to logs/last_model_reply.txt")
    return answer


def main():
    args = sys.argv[1:]
    force = "--force" in args
    engine = get_engine()
    rows = pd.read_sql("select week_start, payload, summary from public.digests order by week_start", engine)
    if rows.empty:
        sys.exit("No digests yet. Run python scripts/build_digests.py first.")
    if "--week" in args:
        wk = args[args.index("--week") + 1]
        rows = rows[rows.week_start.astype(str) == wk]
    elif "--latest" in args:
        rows = rows.tail(1)
    elif not force:
        rows = rows[rows.summary.isna()]

    for r in rows.itertuples():
        payload = r.payload if isinstance(r.payload, dict) else json.loads(r.payload)
        facts = facts_for(payload)
        try:
            summary = verify(call_model(facts), facts)
        except Exception as exc:
            print(f"  {r.week_start}: could not write summary ({exc.__class__.__name__}: {exc})")
            continue
        summary["prompt_version"] = PROMPT_VERSION
        with engine.begin() as conn:
            conn.execute(text("""
                update public.digests set summary = cast(:s as jsonb), summary_model = :m,
                       summary_written_at = now(), status = 'draft', edited_summary = null, reviewed_at = null
                where week_start = :w
            """), {"s": json.dumps(summary), "m": MODEL, "w": str(r.week_start)})
        flag = f", {summary['unverified_count']} number(s) to check" if summary["unverified_count"] else ""
        print(f"  {r.week_start}: summary written{flag}")
    print("Done.")


if __name__ == "__main__":
    main()
