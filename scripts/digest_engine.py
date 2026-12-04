"""
Digest engine: works out each week's numbers, what moved them, and checks
that they tie back to the reports Ledgerline already trusts.

Everything here is plain code. No AI. The AI steps (ticket topics and the
written summary) only ever read what this file produces.
"""

import re
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

AS_OF = pd.Timestamp("2026-10-31 23:59")
FIRST_WEEK = pd.Timestamp("2026-07-06")      # first full week with ticket text
HISTORY_FROM = pd.Timestamp("2026-01-05")    # older weeks feed the "typical week" line
TYPICAL_WEEKS = 8


# ---------- helpers ----------

def week_starts(first=FIRST_WEEK, as_of=AS_OF):
    out, w = [], first
    while w <= as_of:
        out.append(w)
        w += pd.Timedelta(days=7)
    return out


def week_end(ws):
    return min(ws + pd.Timedelta(days=7) - pd.Timedelta(seconds=1), AS_OF)


def money(x):
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def business_hours(t0, t1, start_hour, end_hour):
    """Working hours between two times, Monday to Friday, Central time."""
    if pd.isna(t0) or pd.isna(t1):
        return np.nan
    if t1 < t0:      # reply logged before the ticket: a timestamp quirk, counted as on time
        return 0.0
    total, day = 0.0, t0.normalize()
    while day <= t1.normalize():
        if day.weekday() < 5:
            s = max(t0, day + pd.Timedelta(hours=start_hour))
            e = min(t1, day + pd.Timedelta(hours=end_hour))
            if e > s:
                total += (e - s).total_seconds()
        day += pd.Timedelta(days=1)
    return total / 3600


def norm_name(s):
    s = str(s).lower().replace("&", " and ").replace("+", " and ")
    return " ".join(re.findall(r"[a-z0-9]+", s))


def similar(a, b):
    return SequenceMatcher(None, norm_name(a), norm_name(b)).ratio()


def typical(series_values):
    vals = [v for v in series_values if v is not None and not pd.isna(v)]
    if not vals:
        return None
    return float(np.median(vals))


# ---------- prepare ----------

def prepare(t):
    """t: dict of raw DataFrames keyed by table name. Returns parsed copies."""
    d = {k: v.copy() for k, v in t.items()}
    dates = {
        "contracts": ["term_start", "term_end"],
        "customers": ["signup_date", "churn_date", "renewal_date"],
        "invoices": ["issue_date", "due_date", "paid_date"],
        "payments": ["received_date", "applied_date"],
        "leads": ["created_at", "first_response_at"],
        "opportunities": ["created_date", "close_date", "expected_close_date"],
        "tickets": ["created_at", "first_response_at", "resolved_at"],
    }
    for table, cols in dates.items():
        for c in cols:
            d[table][c] = pd.to_datetime(d[table][c], errors="coerce")

    cust = d["customers"].set_index("customer_id")
    d["cust"] = cust

    # ARR events from contracts: the same source finance uses for the ARR bridge
    c = d["contracts"]
    ev = []
    for r in c.itertuples():
        if r.change_type == "new":
            ev.append((r.term_start, "new", float(r.arr), r.customer_id))
        elif r.change_type in ("expansion", "contraction", "renewal") and pd.notna(r.prior_arr):
            delta = float(r.arr) - float(r.prior_arr)
            if delta > 0:
                ev.append((r.term_start, "expansion", delta, r.customer_id))
            elif delta < 0:
                ev.append((r.term_start, "contraction", delta, r.customer_id))
    last_arr = c.sort_values("term_start").groupby("customer_id").tail(1).set_index("customer_id")["arr"]
    churned = d["customers"][d["customers"].status == "churned"]
    for r in churned.itertuples():
        ev.append((r.churn_date, "churn", -float(last_arr.get(r.customer_id, 0)), r.customer_id))
    e = pd.DataFrame(ev, columns=["date", "kind", "delta", "customer_id"])
    e = e[e.date >= "2023-01-01"].sort_values("date")
    d["arr_events"] = e
    d["arr_base"] = float(d["arr_movements_monthly"].sort_values("month").iloc[0]["opening_arr"])

    # Support: response time in business hours against the SLA
    tk = d["tickets"].merge(d["customers"][["customer_id", "plan"]], on="customer_id", how="left",
                            suffixes=("", "_cust"))
    tk["first_reply_bh"] = [business_hours(a, b, 8, 18) for a, b in zip(tk.created_at, tk.first_response_at)]
    tk["sla_limit"] = np.where(tk.plan == "Enterprise", 1.0, 4.0)
    tk["sla_met"] = tk.first_reply_bh <= tk.sla_limit
    tk["reply_before_created"] = tk.first_response_at < tk.created_at
    text = (tk.subject.fillna("") + " " + tk.body.fillna("")).str.lower()
    tk["sensitive"] = text.str.contains(r"lawyer|legal action|solicitor|regulator|chargeback|cancel", regex=True)
    d["tickets"] = tk

    # Leads: clock hours and SDR working hours (8am to 5pm Central)
    ld = d["leads"]
    ld["reply_hours"] = (ld.first_response_at - ld.created_at).dt.total_seconds() / 3600
    ld["after_hours"] = (ld.created_at.dt.weekday >= 5) | (ld.created_at.dt.hour >= 16) | (ld.created_at.dt.hour < 8)
    d["leads"] = ld

    d["tickets"]["topic"] = [topic_for(x) for x in text]
    return d


# Topics are tagged here, inside Ledgerline's own systems, with plain keyword rules.
# The support policy says ticket text must not go to a new vendor without a data
# processing agreement, so ticket text is never sent to the AI model.
TOPICS = [
    ("Failed card payments", r"card (was )?declined|failed (card )?payment|retr(y|ies)|card.*(fail|declin)"),
    ("Proration and rounding", r"prorat|rounding|off by (a )?cent|\bcents?\b|penny"),
    ("Credit notes and edited invoices", r"credit note|new version|edit(ed)? (a |the )?(sent )?invoice|void"),
    ("Retainer changes", r"retainer"),
    ("Due dates and time zones", r"due date|time ?zone"),
    ("Billing settings moved", r"billing engine|preferences|can'?t find (the )?(billing )?setting"),
    ("Seats and plan changes", r"\bseats?\b|add(ing)? (a )?users?|remove (a )?user|upgrade|downgrade"),
    ("Accounting sync", r"quickbooks|\bqbo\b|xero|\bsync"),
    ("Client portal", r"portal"),
    ("Login and access", r"password|log ?in|2fa|sso|locked out|reset email"),
    ("Invoice PDFs and email delivery", r"\bpdf\b|didn'?t (get|receive)|not receiving|bounce|spam folder"),
    ("Exports and reports", r"export|\bcsv\b|report"),
]


def topic_for(text):
    for name, pattern in TOPICS:
        if re.search(pattern, text):
            return name
    return None


# ---------- metrics ----------

def arr_at(d, t):
    e = d["arr_events"]
    return d["arr_base"] + e.loc[e.date <= t, "delta"].sum()


def arr_week(d, ws, we):
    e = d["arr_events"]
    wk = e[(e.date >= ws) & (e.date <= we)]
    sums = {k: float(wk.loc[wk.kind == k, "delta"].sum()) for k in ["new", "expansion", "contraction", "churn"]}
    closing = arr_at(d, we)
    return closing, sums, wk


def overdue_at(d, t):
    inv = d["invoices"]
    m = (inv.due_date < t.normalize()) & (inv.paid_date.isna() | (inv.paid_date > t)) & (inv.status != "written_off")
    return inv[m]


def unapplied_at(d, t):
    p = d["payments"]
    return p[(p.received_date <= t) & (p.applied_date.isna() | (p.applied_date > t))]


def open_tickets_at(d, t):
    tk = d["tickets"]
    return tk[(tk.created_at <= t) & (tk.resolved_at.isna() | (tk.resolved_at > t))]


def match_receipts(d, receipts, open_invoices):
    """Guess which overdue invoice an unapplied receipt pays, the way a person would:
    an invoice number in the memo, or the same payer and the same amount."""
    out = []
    for p in receipts.itertuples():
        best, how = None, None
        nums = re.findall(r"(?:inv[-\s]?)?(\d{5})", str(p.memo).lower()) if pd.notna(p.memo) else []
        for n in nums:
            hit = open_invoices[open_invoices.invoice_id == f"INV-{n}"]
            if len(hit):
                best, how = hit.iloc[0], "invoice number in the memo"
                break
        if best is None:
            same_amt = open_invoices[np.isclose(open_invoices.amount, p.amount)]
            scored = [(similar(p.payer_name, r.customer_name), r) for r in same_amt.itertuples()]
            scored = [s for s in scored if s[0] >= 0.8]
            if scored:
                best = max(scored, key=lambda s: s[0])[1]
                best = open_invoices[open_invoices.invoice_id == best.invoice_id].iloc[0]
                how = "same payer and amount"
        out.append({
            "payment_id": p.payment_id, "received": p.received_date.strftime("%Y-%m-%d"),
            "payer": p.payer_name, "amount": float(p.amount), "memo": None if pd.isna(p.memo) else p.memo,
            "likely_invoice": None if best is None else best.invoice_id,
            "likely_customer": None if best is None else best.customer_name,
            "how": how,
        })
    return out


def compute_week(d, ws):
    we = week_end(ws)
    pws = ws - pd.Timedelta(days=7)
    pwe = week_end(pws)
    monday_run = min(we + pd.Timedelta(hours=6, seconds=1), AS_OF)   # when the digest would go out
    m = {}

    # 1. ARR
    closing, sums, wk = arr_week(d, ws, we)
    prior_closing = arr_at(d, pwe)
    drivers = []
    for r in wk.reindex(wk.delta.abs().sort_values(ascending=False).index).head(6).itertuples():
        c = d["cust"].loc[r.customer_id]
        label = {"new": "New customer", "expansion": "Expansion", "contraction": "Contraction", "churn": "Lost"}[r.kind]
        extra = f", reason given: {c.churn_reason}" if r.kind == "churn" and pd.notna(c.churn_reason) else ""
        drivers.append(f"{label}: {c['name']} ({c.plan}) {'+' if r.delta > 0 else '-'}{money(abs(r.delta))}{extra}")
    m["arr"] = {
        "label": "Annual recurring revenue", "unit": "usd", "value": closing, "prior": prior_closing,
        "change": closing - prior_closing, "good": "up",
        "parts": [["New", sums["new"]], ["Expansion", sums["expansion"]],
                  ["Contraction", sums["contraction"]], ["Lost", sums["churn"]]],
        "drivers": drivers,
    }

    # 2. Customers
    new_c = wk[wk.kind == "new"]
    lost_c = wk[wk.kind == "churn"]
    lost_detail = []
    for r in lost_c.itertuples():
        c = d["cust"].loc[r.customer_id]
        tenure_months = (r.date - c.signup_date).days / 30.4
        lost_detail.append({"name": c["name"], "plan": c.plan, "arr": abs(r.delta), "reason": c.churn_reason,
                            "months_as_customer": round(tenure_months), "account_manager": c.account_manager})
    active = d["customers"][(d["customers"].signup_date <= we) &
                            (d["customers"].churn_date.isna() | (d["customers"].churn_date > we))]
    m["customers"] = {
        "label": "Customers", "unit": "count", "value": len(active), "won": len(new_c), "lost": len(lost_c),
        "won_names": [d["cust"].loc[x]["name"] for x in new_c.customer_id],
        "lost_detail": lost_detail, "good": "up",
    }

    # 3. Cash collected
    p = d["payments"]
    rec = p[(p.received_date >= ws.normalize()) & (p.received_date <= we)]
    unap = unapplied_at(d, we)
    m["cash"] = {
        "label": "Cash collected", "unit": "usd", "value": float(rec.amount.sum()), "count": len(rec),
        "by_method": {k: float(v) for k, v in rec.groupby("method").amount.sum().items()},
        "unapplied_count": len(unap), "unapplied_amount": float(unap.amount.sum()), "good": "up",
    }

    # 4. Overdue invoices
    od = overdue_at(d, we)
    od_prev = overdue_at(d, pwe)
    newly = od[~od.invoice_id.isin(od_prev.invoice_id)]
    cleared = od_prev[~od_prev.invoice_id.isin(od.invoice_id)]
    receipts = match_receipts(d, unap, od)
    likely_paid = [r for r in receipts if r["likely_invoice"]]
    likely_paid_amt = float(od[od.invoice_id.isin([r["likely_invoice"] for r in likely_paid])].amount.sum())
    open_tk = open_tickets_at(d, we)
    od_with_tickets = []
    for cid, g in od.groupby("customer_id"):
        tks = open_tk[open_tk.customer_id == cid]
        if len(tks):
            od_with_tickets.append({"customer": g.customer_name.iloc[0], "overdue": float(g.amount.sum()),
                                    "open_tickets": len(tks),
                                    "ticket_subjects": tks.subject.head(2).tolist(),
                                    "categories": sorted(set(tks.category.dropna()))})
    card_failed = od[od.payment_method == "card"]
    biggest = od.groupby("customer_name").amount.sum().sort_values(ascending=False).head(5)
    m["overdue"] = {
        "label": "Overdue invoices", "unit": "usd", "value": float(od.amount.sum()), "count": len(od),
        "prior": float(od_prev.amount.sum()), "good": "down",
        "newly_overdue": float(newly.amount.sum()), "newly_overdue_count": len(newly),
        "newly_overdue_top": [f"{r.customer_name} {money(r.amount)}" for r in
                              newly.sort_values("amount", ascending=False).head(4).itertuples()],
        "cleared": float(cleared.amount.sum()), "cleared_count": len(cleared),
        "likely_already_paid": likely_paid_amt, "likely_already_paid_receipts": likely_paid,
        "card_failed": float(card_failed.amount.sum()), "card_failed_count": len(card_failed),
        "with_open_tickets": sorted(od_with_tickets, key=lambda x: -x["overdue"])[:6],
        "biggest": [f"{k} {money(v)}" for k, v in biggest.items()],
        "over_60_days": float(od[(we.normalize() - od.due_date).dt.days > 60].amount.sum()),
    }

    # 5. Leads and speed to first reply
    ld = d["leads"]
    wl = ld[(ld.created_at >= ws) & (ld.created_at <= we)]
    replied = wl[wl.first_response_at.notna() & (wl.first_response_at <= monday_run)]
    waiting = wl[wl.first_response_at.isna() | (wl.first_response_at > monday_run)]
    demo = wl[wl.source_form == "demo_request"]
    ah = replied[replied.after_hours]
    dh = replied[~replied.after_hours]
    dq = wl.disqualified_reason.value_counts()
    m["leads"] = {
        "label": "Leads", "unit": "count", "value": len(wl), "demo_requests": len(demo), "good": "up",
        "reply_hours_typical": None if replied.empty else float(replied.reply_hours.median()),
        "reply_within_1h_pct": None if replied.empty else float((replied.reply_hours <= 1).mean() * 100),
        "still_waiting": len(waiting), "still_waiting_demo": int((waiting.source_form == "demo_request").sum()),
        "after_hours_share": None if wl.empty else float(wl.after_hours.mean() * 100),
        "after_hours_reply_typical": None if ah.empty else float(ah.reply_hours.median()),
        "daytime_reply_typical": None if dh.empty else float(dh.reply_hours.median()),
        "not_prospects": {k: int(dq.get(k, 0)) for k in ["Existing customer", "Student or researcher",
                                                          "Vendor pitch", "Spam or test"]},
        "by_channel": {k: int(v) for k, v in wl.channel.value_counts().items()},
    }

    # 6. Pipeline (new business)
    op = d["opportunities"]
    nb = op[op.type == "New business"]
    created = nb[(nb.created_date >= ws.normalize()) & (nb.created_date <= we)]
    won = nb[(nb.stage == "Closed won") & (nb.close_date >= ws.normalize()) & (nb.close_date <= we)]
    lost = nb[(nb.stage == "Closed lost") & (nb.close_date >= ws.normalize()) & (nb.close_date <= we)]
    open_ = nb[(nb.created_date <= we) & (nb.close_date.isna() | (nb.close_date > we))]
    slipped = op[(op.stage.isin(["Discovery", "Demo done", "Proposal sent", "Negotiation"])) &
                 (op.expected_close_date < we.normalize())] if we >= AS_OF.normalize() else op.iloc[0:0]
    m["pipeline"] = {
        "label": "New business pipeline", "unit": "usd", "value": float(open_.amount_arr.sum()),
        "open_count": len(open_), "good": "up",
        "created": len(created), "created_value": float(created.amount_arr.sum()),
        "won": len(won), "won_value": float(won.amount_arr.sum()),
        "won_names": [f"{r.account_name} {money(r.amount_arr)} ({r.owner})" for r in won.itertuples()],
        "lost": len(lost), "lost_value": float(lost.amount_arr.sum()),
        "loss_reasons": {k: int(v) for k, v in lost.loss_reason.value_counts().items()},
        "lost_to": {k: int(v) for k, v in lost.competitor.value_counts().items()},
        "slipped": [f"{r.account_name} {money(r.amount_arr)}, was due {r.expected_close_date:%b %d} ({r.owner})"
                    for r in slipped.sort_values("amount_arr", ascending=False).head(6).itertuples()],
        "slipped_count": len(slipped),
    }

    # 7. Support
    tk = d["tickets"]
    wt = tk[(tk.created_at >= ws) & (tk.created_at <= we)]
    ent = wt[wt.plan == "Enterprise"]
    ent_miss = ent[~ent.sla_met]
    rated = wt.csat_rating.dropna()
    m["support"] = {
        "label": "Support tickets", "unit": "count", "value": len(wt), "good": "down",
        "by_category": {k: int(v) for k, v in wt.category.fillna("Untagged").value_counts().items()},
        "sla_met_pct": None if wt.empty else float(wt.sla_met.mean() * 100),
        "first_reply_typical_bh": None if wt.empty else float(wt.first_reply_bh.median()),
        "enterprise_tickets": len(ent), "enterprise_missed": len(ent_miss),
        "enterprise_missed_list": [f"{r.customer_name}: {r.subject} (" + ("no reply yet" if pd.isna(r.first_reply_bh) else f"{r.first_reply_bh:.1f} working hours") + ")"
                                   for r in ent_miss.sort_values("first_reply_bh", ascending=False).head(5).itertuples()],
        "csat_pct": None if rated.empty else float((rated >= 4).mean() * 100), "csat_rated": int(len(rated)),
        "sensitive": len(wt[wt.sensitive]),
        "reply_before_created": int(wt.reply_before_created.sum()),
        "open_at_week_end": len(open_tickets_at(d, we)),
        "topics": {k: int(v) for k, v in wt.topic.dropna().value_counts().items()},
    }
    return {"week_start": ws.strftime("%Y-%m-%d"), "week_end": we.strftime("%Y-%m-%d"),
            "as_of": AS_OF.strftime("%Y-%m-%d"), "partial_week": bool(we < ws + pd.Timedelta(days=7) - pd.Timedelta(seconds=1)),
            "metrics": m}


# ---------- series, typical week, flags ----------

SERIES = {
    "arr": lambda w: w["metrics"]["arr"]["value"],
    "arr_change": lambda w: w["metrics"]["arr"]["change"],
    "cash": lambda w: w["metrics"]["cash"]["value"],
    "overdue": lambda w: w["metrics"]["overdue"]["value"],
    "leads": lambda w: w["metrics"]["leads"]["value"],
    "lead_reply": lambda w: w["metrics"]["leads"]["reply_hours_typical"],
    "pipeline": lambda w: w["metrics"]["pipeline"]["value"],
    "won_value": lambda w: w["metrics"]["pipeline"]["won_value"],
    "tickets": lambda w: w["metrics"]["support"]["value"],
    "sla": lambda w: w["metrics"]["support"]["sla_met_pct"],
    "csat": lambda w: w["metrics"]["support"]["csat_pct"],
    "ent_missed": lambda w: w["metrics"]["support"]["enterprise_missed"],
}


def add_context(weeks):
    """Adds last-12-weeks series, the typical week (middle value of the previous 8)
    and plain-language flags the summary writer must cover."""
    for i, w in enumerate(weeks):
        prev = weeks[max(0, i - TYPICAL_WEEKS):i]
        hist = weeks[max(0, i - 11):i + 1]
        w["series"] = {k: [{"week": h["week_start"], "value": f(h)} for h in hist] for k, f in SERIES.items()}
        has_tickets = [p for p in prev if p["week_start"] >= FIRST_WEEK.strftime("%Y-%m-%d")]
        w["typical"] = {}
        for k, f in SERIES.items():
            src = has_tickets if k in ("tickets", "sla", "csat", "ent_missed") else prev
            w["typical"][k] = typical([f(p) for p in src])
            w["typical"][k + "_weeks"] = len(src)
        # topic surges: this week's topic count vs typical week
        topic_hist = {}
        for p in has_tickets:
            for t, n in p["metrics"]["support"]["topics"].items():
                topic_hist.setdefault(t, []).append(n)
        surges = []
        for t, n in w["metrics"]["support"]["topics"].items():
            base = sum(topic_hist.get(t, [])) / max(len(has_tickets), 1)
            if len(has_tickets) >= 4 and n >= 4 and n >= 2 * max(base, 1):
                surges.append({"topic": t, "this_week": n, "typical": round(base, 1)})
        w["metrics"]["support"]["topic_surges"] = sorted(surges, key=lambda s: -s["this_week"])
        w["flags"] = flags_for(w)
    return weeks


def flags_for(w):
    m, t, f = w["metrics"], w["typical"], []
    od = m["overdue"]
    if od["likely_already_paid"] > 0:
        f.append(f"{money(od['likely_already_paid'])} of overdue invoices look already paid: money has arrived "
                 f"but is not yet matched to the invoice. Do not chase these.")
    if od["with_open_tickets"]:
        names = ", ".join(x["customer"] for x in od["with_open_tickets"][:3])
        f.append(f"{len(od['with_open_tickets'])} overdue customers have an open support ticket ({names}). "
                 f"Check with the account manager before finance chases.")
    s = m["support"]
    if s["enterprise_missed"]:
        f.append(f"Enterprise 1-hour response missed {s['enterprise_missed']} times "
                 f"(typical week: {fmt(t['ent_missed'])}).")
    if s["csat_pct"] is not None and s["csat_pct"] < 84 and s["csat_rated"] >= 5:
        f.append(f"Satisfaction {s['csat_pct']:.0f}% is below the 84% floor agreed with the COO "
                 f"(based on {s['csat_rated']} ratings).")
    for sg in s.get("topic_surges", []):
        f.append(f"Unusual support topic: \"{sg['topic']}\" {sg['this_week']} tickets vs about {sg['typical']} in a typical week.")
    ld = m["leads"]
    if ld["still_waiting"] >= 10:
        f.append(f"{ld['still_waiting']} of this week's leads ({ld['still_waiting_demo']} demo requests) had no reply "
                 f"by Monday morning, so the reply time for this week will look better than it is.")
    if m["customers"]["lost"]:
        short = [x for x in m["customers"]["lost_detail"] if x["months_as_customer"] <= 24]
        if short:
            f.append(f"{len(short)} of {m['customers']['lost']} customers lost had been with us 2 years or less.")
    if m["pipeline"]["slipped_count"]:
        f.append(f"{m['pipeline']['slipped_count']} open deals are past their expected close date with no update.")
    if w["partial_week"]:
        f.append(f"Partial week: data runs to {w['week_end']}.")
    return f


def fmt(x):
    return "n/a" if x is None else (f"{x:,.0f}" if abs(x) >= 10 else f"{x:.1f}")


# ---------- numbers checks ----------

def numbers_checks(d, weeks_all):
    checks = []
    # ARR: weekly events added up by month must equal the monthly ARR bridge
    a = d["arr_movements_monthly"].copy()
    e = d["arr_events"].copy()
    e["month"] = e.date.dt.strftime("%Y-%m")
    piv = e.pivot_table(index="month", columns="kind", values="delta", aggfunc="sum").fillna(0)
    for r in a[a.month >= "2026-01"].itertuples():
        row = piv.loc[r.month] if r.month in piv.index else None
        ours = {"new": row.get("new", 0), "expansion": row.get("expansion", 0),
                "contraction": -row.get("contraction", 0), "churn": -row.get("churn", 0)} if row is not None else {}
        theirs = {"new": r.new_arr, "expansion": r.expansion_arr, "contraction": r.contraction_arr, "churn": r.churned_arr}
        ok = all(abs(ours.get(k, 0) - theirs[k]) < 1 for k in theirs)
        closing = arr_at(d, pd.Timestamp(r.month + "-01") + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23, minutes=59))
        ok = ok and abs(closing - r.closing_arr) < 1
        checks.append({"check": "ARR movements match the monthly ARR file", "period": r.month,
                       "source": f"closing {money(r.closing_arr)}", "digest": f"closing {money(closing)}",
                       "ok": bool(ok), "note": "" if ok else "new, expansion, contraction or churn differs"})
    # Overdue: our 31 Oct figure must equal the QuickBooks aging report
    ag = d["ar_aging"]
    ag_past = ag[pd.to_numeric(ag.days_past_due) > 0]
    od = overdue_at(d, AS_OF)
    ok = abs(od.amount.sum() - ag_past.amount.sum()) < 1 and len(od) == len(ag_past)
    checks.append({"check": "Overdue invoices match the QuickBooks aging report", "period": "2026-10-31",
                   "source": f"{len(ag_past)} invoices, {money(ag_past.amount.sum())}",
                   "digest": f"{len(od)} invoices, {money(od.amount.sum())}", "ok": bool(ok), "note": ""})
    # Support: monthly tickets, SLA and satisfaction vs the monthly support report
    tm = d["tickets_monthly"]
    tk = d["tickets"].copy()
    tk["month"] = tk.created_at.dt.strftime("%Y-%m")
    for r in tm[tm.month >= "2026-07"].itertuples():
        g = tk[tk.month == r.month]
        sla = g.sla_met.mean() * 100
        cs = (g.csat_rating.dropna() >= 4).mean() * 100
        ok = len(g) == r.tickets and abs(sla - r.sla_met_pct) <= 1.5 and abs(cs - r.csat_pct) <= 1.5
        checks.append({"check": "Tickets, response target and satisfaction match the monthly support report",
                       "period": r.month,
                       "source": f"{r.tickets} tickets, {r.sla_met_pct}% on time, {r.csat_pct}% satisfied",
                       "digest": f"{len(g)} tickets, {sla:.0f}% on time, {cs:.0f}% satisfied", "ok": bool(ok),
                       "note": "within 1.5 points (rounding and working-hours edge cases)" if ok else "gap over 1.5 points"})
    # Matching unapplied receipts: did the guess match where the money was finally applied?
    return checks


def receipt_match_accuracy(d, weeks):
    """For receipts guessed at a past Monday that were applied later, was the guess right?"""
    p = d["payments"].set_index("payment_id")
    right = wrong = 0
    examples = []
    seen = set()
    for w in weeks:
        for r in w["metrics"]["overdue"]["likely_already_paid_receipts"]:
            if r["payment_id"] in seen:
                continue
            seen.add(r["payment_id"])
            actual = p.loc[r["payment_id"], "invoice_id"]
            if pd.isna(actual):
                continue
            if actual == r["likely_invoice"]:
                right += 1
            else:
                wrong += 1
                examples.append(f"{r['payer']} {money(r['amount'])}: guessed {r['likely_invoice']}, applied to {actual}")
    return {"check": "Receipt matching guesses vs where finance later applied the money",
            "period": "Jul to Oct 2026", "source": f"{right + wrong} receipts later applied",
            "digest": f"{right} guessed right, {wrong} wrong", "ok": wrong == 0, "level": "ok" if wrong == 0 else "warn",
            "note": "; ".join(examples[:3])}


def build_all(raw):
    d = prepare(raw)
    weeks_all = [compute_week(d, ws) for ws in week_starts(HISTORY_FROM)]
    weeks_all = add_context(weeks_all)
    shown = [w for w in weeks_all if w["week_start"] >= FIRST_WEEK.strftime("%Y-%m-%d")]
    checks = numbers_checks(d, weeks_all)
    checks.append(receipt_match_accuracy(d, shown))
    return shown, checks
