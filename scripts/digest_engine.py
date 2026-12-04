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
FIRST_WEEK = pd.Timestamp("2026-07-06")      # first full week with ticket text: AI drafts start here
HISTORY_FROM = pd.Timestamp("2023-01-02")    # first Monday of 2023: numbers go back this far
TICKET_DETAIL_FROM = pd.Timestamp("2026-07-01")  # the data room keeps ticket text for the last 4 months only
TYPICAL_WEEKS = 8

# Goals the COO set (Maya Lindqvist, challenge day)
GOALS = {
    "overdue": {"from": 633245.0, "to": 420000.0, "by": "2027-04-30"},
    "enterprise_within_hour_pct": 100.0,
    "demo_within_hour_pct": 100.0,
    "nrr_pct": 100.0,
    "csat_floor_pct": 84.0,
}

# Who owns each area, from the org chart
OWNERS = {
    "arr": "Daniel Banerjee, Head of Customer Success",
    "customers": "Daniel Banerjee, Head of Customer Success",
    "retention": "Daniel Banerjee, Head of Customer Success",
    "cash": "Dana Ruiz, VP Finance",
    "overdue": "Dana Ruiz, VP Finance",
    "cash_application": "Marcus Bell, Staff Accountant",
    "leads": "Tom Okafor, VP Marketing",
    "demo_response": "Renata Kowalczyk, Head of Sales",
    "pipeline": "Renata Kowalczyk, Head of Sales",
    "support": "Sam Whitfield, Head of Support",
    "data": "Maya Lindqvist, COO",
}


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
    if "body" in tk.columns:
        # Raw export: tag here. In production the same rules run as Zendesk tags, so text never leaves Zendesk.
        tags = ticket_tags(tk)
        tk["topic"], tk["sensitive"] = tags["topic"], tags["sensitive"]
    else:
        tk["sensitive"] = tk["sensitive"].astype(str).str.lower().isin(["true", "1", "t"])
    d["tickets"] = tk

    # Leads: clock hours and SDR working hours (8am to 5pm Central)
    ld = d["leads"]
    ld["reply_hours"] = (ld.first_response_at - ld.created_at).dt.total_seconds() / 3600
    ld["after_hours"] = (ld.created_at.dt.weekday >= 5) | (ld.created_at.dt.hour >= 16) | (ld.created_at.dt.hour < 8)
    d["leads"] = ld

    d["overrides"] = d.get("match_overrides", pd.DataFrame(columns=["payment_id", "invoice_id", "decided_by", "created_at"]))
    return d


def ticket_tags(tk):
    """Topic and sensitive-ticket tags from subject and body. Run inside Zendesk (as tags) or at load time,
    so the stored tickets table never holds ticket text."""
    text = (tk["subject"].fillna("") + " " + tk["body"].fillna("")).str.lower()
    return pd.DataFrame({
        "topic": [topic_for(x) for x in text],
        "sensitive": text.str.contains(r"lawyer|legal action|solicitor|regulator|chargeback|cancel", regex=True),
    }, index=tk.index)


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
    ov = d["overrides"]
    decided = {} if ov is None or not len(ov) else {r.payment_id: r for r in ov.sort_values("created_at").itertuples()}
    for p in receipts.itertuples():
        best, how = None, None
        if p.payment_id in decided:
            o = decided[p.payment_id]
            if isinstance(o.invoice_id, str) and o.invoice_id.strip() and o.invoice_id.strip().lower() != "none":
                hit = open_invoices[open_invoices.invoice_id == o.invoice_id.strip()]
                if len(hit):
                    best, how = hit.iloc[0], f"confirmed by {o.decided_by}"
            if best is None:
                out.append({"payment_id": p.payment_id, "received": p.received_date.strftime("%Y-%m-%d"), "payer": p.payer_name,
                            "amount": float(p.amount), "memo": None if pd.isna(p.memo) else p.memo,
                            "likely_invoice": None, "likely_customer": None, "how": f"marked no match by {o.decided_by}"})
                continue
            out.append({"payment_id": p.payment_id, "received": p.received_date.strftime("%Y-%m-%d"), "payer": p.payer_name,
                        "amount": float(p.amount), "memo": None if pd.isna(p.memo) else p.memo,
                        "likely_invoice": best.invoice_id, "likely_customer": best.customer_name, "how": how})
            continue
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
    # Net and gross revenue retention, trailing 12 months, the way the ARR bridge does it
    year_ago = we - pd.Timedelta(days=365)
    opening_12 = arr_at(d, year_ago)
    e12 = d["arr_events"][(d["arr_events"].date > year_ago) & (d["arr_events"].date <= we)]
    exp12 = e12.loc[e12.kind == "expansion", "delta"].sum()
    down12 = e12.loc[e12.kind.isin(["contraction", "churn"]), "delta"].sum()
    full_year = year_ago >= pd.Timestamp("2023-01-01")   # ARR changes are only recorded from 2023
    m["retention"] = {
        "label": "Net revenue retention", "unit": "pct",
        "value": float((opening_12 + exp12 + down12) / opening_12 * 100) if full_year else None,
        "gross": float((opening_12 + down12) / opening_12 * 100) if full_year else None, "good": "up",
    }
    m["arr"] = {
        "label": "Annual recurring revenue", "unit": "usd", "value": closing, "prior": prior_closing,
        "mrr": closing / 12,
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
    working_days_waiting = np.busday_count(unap.received_date.values.astype("datetime64[D]"),
                                           np.datetime64(we.normalize().date()))
    stale = unap[working_days_waiting > 5]
    m["cash"] = {
        "label": "Cash collected", "unit": "usd", "value": float(rec.amount.sum()), "count": len(rec),
        "by_method": {k: float(v) for k, v in rec.groupby("method").amount.sum().items()},
        "unapplied_count": len(unap), "unapplied_amount": float(unap.amount.sum()), "good": "up",
        "unmatched_over_5_days": [f"{r.payer_name} {money(r.amount)}, received {r.received_date:%b %d}"
                                  for r in stale.sort_values("received_date").itertuples()],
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
                                    "ticket_ids": tks.ticket_id.head(3).tolist(),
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
        "receipts_review": receipts,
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
    demo_bh = [business_hours(c, r if pd.notna(r) and r <= monday_run else monday_run, 8, 17)
               for c, r in zip(demo.created_at, demo.first_response_at)]
    demo_replied = [pd.notna(r) and r <= monday_run for r in demo.first_response_at]
    demo_ok = [ok and h <= 1 for ok, h in zip(demo_replied, demo_bh)]
    demo_replied_bh = [h for ok, h in zip(demo_replied, demo_bh) if ok]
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
        "demo_within_hour": int(sum(demo_ok)),
        "demo_within_hour_pct": None if not len(demo) else float(sum(demo_ok) / len(demo) * 100),
        "demo_reply_working_hours_typical": None if not demo_replied_bh else float(np.median(demo_replied_bh)),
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
        "enterprise_within_hour_pct": None if ent.empty else float((len(ent) - len(ent_miss)) / len(ent) * 100),
        "enterprise_missed_list": [f"{r.customer_name}: ticket {r.ticket_id} (" + ("no reply yet" if pd.isna(r.first_reply_bh) else f"{r.first_reply_bh:.1f} working hours") + ")"
                                   for r in ent_miss.sort_values("first_reply_bh", ascending=False).head(5).itertuples()],
        "csat_pct": None if rated.empty else float((rated >= 4).mean() * 100), "csat_rated": int(len(rated)),
        "sensitive": len(wt[wt.sensitive]),
        "reply_before_created": int(wt.reply_before_created.sum()),
        "open_at_week_end": len(open_tickets_at(d, we)),
        "topics": {k: int(v) for k, v in wt.topic.dropna().value_counts().items()},
        "available": bool(we >= TICKET_DETAIL_FROM),
    }
    if we < TICKET_DETAIL_FROM:
        # No ticket-level records this far back: show the month from the monthly support report instead
        tm = d["tickets_monthly"]
        row = tm[tm.month == ws.strftime("%Y-%m")]
        m["support"].update({"value": None, "sla_met_pct": None, "csat_pct": None, "first_reply_typical_bh": None,
                             "open_at_week_end": None, "enterprise_tickets": None, "enterprise_missed": None,
                             "enterprise_within_hour_pct": None, "by_category": {}, "topics": {}})
        if len(row):
            r0 = row.iloc[0]
            m["support"]["monthly_report"] = {"month": r0["month"], "tickets": int(r0["tickets"]),
                                              "on_time_pct": float(r0["sla_met_pct"]), "satisfied_pct": float(r0["csat_pct"])}
    fresh = {}
    for label, table, col in [("Contracts", "contracts", "term_start"), ("Invoices", "invoices", "issue_date"),
                              ("Payments", "payments", "received_date"), ("Leads", "leads", "created_at"),
                              ("Deals", "opportunities", "created_date"), ("Tickets", "tickets", "created_at")]:
        col_vals = d[table][col]
        latest = col_vals[col_vals <= we].max()
        fresh[label] = None if pd.isna(latest) else latest.strftime("%Y-%m-%d")
    # Payments, leads and tickets arrive every working day, so a gap of more than 2 days means a missed export
    if we < TICKET_DETAIL_FROM:
        fresh["Tickets"] = "monthly report only"
    stale_sources = [k for k in ("Payments", "Leads", "Tickets")
                     if not (k == "Tickets" and we < TICKET_DETAIL_FROM)
                     and (fresh[k] is None or (we.normalize() - pd.Timestamp(fresh[k])).days > 2)]
    return {"freshness": fresh, "stale_sources": stale_sources,
            "week_start": ws.strftime("%Y-%m-%d"), "week_end": we.strftime("%Y-%m-%d"),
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
    "nrr": lambda w: w["metrics"]["retention"]["value"],
    "demo_within_hour": lambda w: w["metrics"]["leads"]["demo_within_hour_pct"],
    "backlog": lambda w: w["metrics"]["support"]["open_at_week_end"],
    "customers": lambda w: w["metrics"]["customers"]["value"],
    "new_arr": lambda w: dict(w["metrics"]["arr"]["parts"])["New"],
    "expansion_arr": lambda w: dict(w["metrics"]["arr"]["parts"])["Expansion"],
    "contraction_arr": lambda w: dict(w["metrics"]["arr"]["parts"])["Contraction"],
    "lost_arr": lambda w: dict(w["metrics"]["arr"]["parts"])["Lost"],
    "demo_requests": lambda w: w["metrics"]["leads"]["demo_requests"],
    "ent_within_hour": lambda w: w["metrics"]["support"]["enterprise_within_hour_pct"],
    "unmatched_cash": lambda w: w["metrics"]["cash"]["unapplied_amount"],
    "likely_paid": lambda w: w["metrics"]["overdue"]["likely_already_paid"],
    "customers_lost": lambda w: w["metrics"]["customers"]["lost"],
    "customers_won": lambda w: w["metrics"]["customers"]["won"],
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
            src = has_tickets if k in ("tickets", "sla", "csat", "ent_missed", "backlog") else prev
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
        w["goals"] = goals_for(w)
        w["computed_summary"] = computed_summary(w)
    return weeks


def computed_summary(w):
    """The five changes, written by code from the computed facts. Used while AI drafts are off
    (no AI call until the Anthropic DPA is signed), and as the baseline the AI draft must match."""
    m, t = w["metrics"], w["typical"]
    cands = []

    def score(now, typ):
        if now is None or typ is None:
            return 0
        return abs(now - typ) / max(abs(typ), 1)

    a = m["arr"]
    if abs(a["change"]) >= 1:
        lost = [x for x in m["customers"]["lost_detail"]]
        why = "; ".join(d.split(", reason given")[0] for d in a["drivers"][:3])
        cands.append((score(a["change"], t["arr_change"]) + (1 if lost else 0), "arr",
                      f"ARR {'rose' if a['change'] > 0 else 'fell'} {money(abs(a['change']))} to {money(a['value'])}. "
                      f"Moved by: {why}."))
    od = m["overdue"]
    if abs(od["value"] - od["prior"]) >= 1:
        cands.append((score(od["value"], od["prior"]) * 2 + 0.5, "overdue",
                      f"Overdue {'fell' if od['value'] < od['prior'] else 'rose'} to {money(od['value'])} from {money(od['prior'])}: "
                      f"{od['cleared_count']} paid ({money(od['cleared'])}), {od['newly_overdue_count']} newly overdue ({money(od['newly_overdue'])})."
                      + (f" {money(od['likely_already_paid'])} looks already paid but not matched." if od["likely_already_paid"] else "")))
    c = m["cash"]
    cands.append((score(c["value"], t["cash"]), "cash",
                  f"Cash collected {money(c['value'])} against {money(t['cash'] or 0)} in a typical week."
                  + (f" {money(c['unapplied_amount'])} has arrived but is not yet matched to invoices." if c["unapplied_amount"] else "")))
    ld = m["leads"]
    if ld["demo_requests"]:
        cands.append((1.5 - (ld["demo_within_hour_pct"] or 0) / 100, "demo_response",
                      f"{ld['demo_within_hour']} of {ld['demo_requests']} demo requests were answered within 1 working hour "
                      f"(goal: every time). {ld['still_waiting_demo']} had no reply by Monday morning."))
    pl = m["pipeline"]
    if pl["won"] or pl["lost"]:
        reasons = ", ".join(f"{k} {v}" for k, v in pl["loss_reasons"].items())
        cands.append((score(pl["won_value"], t["won_value"]) + 0.3 * pl["lost"], "pipeline",
                      f"Bookings {money(pl['won_value'])} from {pl['won']} deal{'s' if pl['won'] != 1 else ''}"
                      + (f"; {pl['lost']} lost ({money(pl['lost_value'])}): {reasons}." if pl["lost"] else ".")))
    sp = m["support"]
    if sp.get("available", True) and sp["value"]:
        bits = [f"Enterprise 1-hour response missed {sp['enterprise_missed']} of {sp['enterprise_tickets']}"]
        if sp["csat_pct"] is not None:
            bits.append(f"satisfaction {sp['csat_pct']:.0f}% (floor 84%)")
        for g in sp.get("topic_surges", [])[:1]:
            bits.append(f"{g['topic'].lower()} tickets up to {g['this_week']} from about {g['typical']}")
        cands.append(((sp["enterprise_missed"] or 0) / max(t["ent_missed"] or 1, 1) +
                      (1 if (sp["csat_pct"] or 100) < 84 else 0), "support", "Support: " + "; ".join(bits) + "."))
    r = m["retention"]
    if r["value"] is not None:
        cands.append((0.2, "retention", f"Net revenue retention is {r['value']:.1f}% over the last 12 months (goal: over 100%)."))
    top = sorted(cands, key=lambda x: -x[0])[:5]
    changes = [{"metric": k, "text": txt, "owner": OWNERS.get(k, "")} for _, k, txt in top]
    return {
        "headline": changes[0]["text"].split(". ")[0].rstrip(".") + "." if changes else "No material changes this week.",
        "changes": changes,
        "needs_attention": [{"metric": f["area"], "text": f["text"], "owner": f["owner"]} for f in w["flags"][:4]],
        "not_explained": [],
        "checks": {"headline": [], "changes": [[] for _ in changes], "needs_attention": [[] for _ in w["flags"][:4]], "not_explained": []},
        "unverified_count": 0, "source": "computed",
    }


def goals_for(w):
    m, g = w["metrics"], GOALS
    od = m["overdue"]["value"]
    ent = m["support"]["enterprise_within_hour_pct"]
    demo = m["leads"]["demo_within_hour_pct"]
    nrr = m["retention"]["value"]
    cs = m["support"]["csat_pct"]
    return [
        {"metric": "overdue", "label": "Overdue invoices", "goal": f"{money(g['overdue']['to'])} by Apr 30, 2027",
         "current": money(od),
         # the goal was set at the end of October 2026, so earlier weeks show it for reference only
         "status": ("n/a" if w["week_end"] < "2026-10-25" else ("met" if od <= g["overdue"]["to"] else "not met")),
         "note": ("goal set Oct 2026, shown for reference" if w["week_end"] < "2026-10-25" else
                  (f"{money(od - g['overdue']['to'])} to go" if od > g["overdue"]["to"] else "goal reached"))},
        {"metric": "support", "label": "Enterprise tickets answered within 1 hour", "goal": "every time",
         "current": "n/a" if ent is None else f"{ent:.0f}%", "status": "n/a" if ent is None else ("met" if ent >= 100 else "not met"),
         "note": "" if ent is None else f"{m['support']['enterprise_missed']} of {m['support']['enterprise_tickets']} missed"},
        {"metric": "demo_response", "label": "Demo requests answered within 1 working hour", "goal": "every time",
         "current": "n/a" if demo is None else f"{demo:.0f}%", "status": "n/a" if demo is None else ("met" if demo >= 100 else "not met"),
         "note": f"{m['leads']['demo_within_hour']} of {m['leads']['demo_requests']} on time"},
        {"metric": "retention", "label": "Net revenue retention (last 12 months)", "goal": "over 100%",
         "current": "n/a" if nrr is None else f"{nrr:.1f}%",
         "status": "n/a" if nrr is None else ("met" if nrr > 100 else "not met"),
         "note": "needs 12 months of history" if nrr is None else f"gross retention {m['retention']['gross']:.1f}%"},
        {"metric": "support", "label": "Support satisfaction", "goal": "84% or higher",
         "current": "n/a" if cs is None else f"{cs:.0f}%", "status": "n/a" if cs is None else ("met" if cs >= 84 else "not met"),
         "note": "" if cs is None else f"from {m['support']['csat_rated']} ratings"},
    ]


def flags_for(w):
    m, t, f = w["metrics"], w["typical"], []
    add = lambda owner, text: f.append({"owner": OWNERS[owner], "area": owner, "text": text})
    if w.get("stale_sources"):
        add("data", f"Data may be stale: no new records this week from {', '.join(w['stale_sources'])}. "
                    f"Check the exports before trusting these numbers.")
    od = m["overdue"]
    if od["likely_already_paid"] > 0:
        add("overdue", f"{money(od['likely_already_paid'])} of overdue invoices look already paid: money has arrived "
                       f"but is not yet matched to the invoice. Do not chase these.")
    if od["with_open_tickets"]:
        names = ", ".join(x["customer"] for x in od["with_open_tickets"][:3])
        add("overdue", f"{len(od['with_open_tickets'])} overdue customers have an open support ticket ({names}). "
                       f"Check with the account manager before finance chases.")
    if m["cash"]["unmatched_over_5_days"]:
        n = len(m["cash"]["unmatched_over_5_days"])
        add("cash_application", f"{n} payment{'s have' if n > 1 else ' has'} waited more than 5 working "
                                f"days to be matched to an invoice.")
    s = m["support"]
    if s["enterprise_missed"]:
        add("support", f"Enterprise 1-hour response missed {s['enterprise_missed']} of {s['enterprise_tickets']} times "
                       f"(goal: every time; typical week: {fmt(t['ent_missed'])} misses).")
    if s["csat_pct"] is not None and s["csat_pct"] < 84 and s["csat_rated"] >= 5:
        add("support", f"Satisfaction {s['csat_pct']:.0f}% is below the 84% floor agreed with the COO "
                       f"(based on {s['csat_rated']} ratings).")
    for sg in s.get("topic_surges", []):
        add("support", f"Unusual support topic: {sg['topic']}, {sg['this_week']} tickets vs about {sg['typical']} in a typical week.")
    ld = m["leads"]
    if ld["demo_requests"] and ld["demo_within_hour_pct"] is not None and ld["demo_within_hour_pct"] < 100:
        add("demo_response", f"{ld['demo_within_hour']} of {ld['demo_requests']} demo requests were answered within "
                             f"1 working hour (goal: every time).")
    if ld["still_waiting"] >= 10:
        add("demo_response", f"{ld['still_waiting']} of this week's leads ({ld['still_waiting_demo']} demo requests) had no reply "
                             f"by Monday morning, so the reply time for this week will look better than it is.")
    if m["customers"]["lost"]:
        short = [x for x in m["customers"]["lost_detail"] if x["months_as_customer"] <= 24]
        if short:
            add("customers", f"{len(short)} of {m['customers']['lost']} customers lost had been with us 2 years or less.")
    if m["pipeline"]["slipped_count"]:
        add("pipeline", f"{m['pipeline']['slipped_count']} open deals are past their expected close date with no update.")
    if w["partial_week"]:
        add("data", f"Partial week: data runs to {w['week_end']}.")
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
    for r in a.itertuples():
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
    # Retention: trailing 12 months from the ARR file vs from the digest's own ARR events
    am = a.set_index("month")
    last = am.index.max()
    months = am.loc[:last].tail(12)
    open12 = am.loc[:last].iloc[-13]["closing_arr"]
    nrr_file = (open12 + months.expansion_arr.sum() - months.contraction_arr.sum() - months.churned_arr.sum()) / open12 * 100
    end = pd.Timestamp(last + "-01") + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23, minutes=59)
    start = end - pd.Timedelta(days=365)
    o = arr_at(d, start)
    e12 = d["arr_events"][(d["arr_events"].date > start) & (d["arr_events"].date <= end)]
    nrr_ours = (o + e12.loc[e12.kind == "expansion", "delta"].sum() +
                e12.loc[e12.kind.isin(["contraction", "churn"]), "delta"].sum()) / o * 100
    ok = abs(nrr_file - nrr_ours) < 0.05
    checks.append({"check": "Net revenue retention matches the ARR file (board figure: 97.0%)", "period": f"12 months to {last}",
                   "source": f"{nrr_file:.1f}%", "digest": f"{nrr_ours:.1f}%", "ok": bool(ok), "note": ""})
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
            "period": "Jan 2023 to Oct 2026", "source": f"{right + wrong} receipts later applied",
            "digest": f"{right} guessed right, {wrong} wrong", "ok": wrong == 0, "level": "ok" if wrong == 0 else "warn",
            "note": "; ".join(examples[:3])}


def build_all(raw):
    d = prepare(raw)
    weeks_all = [compute_week(d, ws) for ws in week_starts(HISTORY_FROM)]
    weeks_all = add_context(weeks_all)
    checks = numbers_checks(d, weeks_all)
    checks.append(receipt_match_accuracy(d, weeks_all))
    return weeks_all, checks


def weekly_numbers(weeks):
    """One row per week with the headline numbers, for long-range charts."""
    rows = []
    for w in weeks:
        row = {"week_start": w["week_start"]}
        for k, f in SERIES.items():
            v = f(w)
            row[k] = None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
        rows.append(row)
    return rows
