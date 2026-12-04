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


def dur(h):
    """Working hours in plain words."""
    if h is None or pd.isna(h):
        return "n/a"
    if h < 1:
        return f"{max(1, round(h * 60))} min"
    if h < 10:
        return f"{h:.1f} working hours"
    return f"{h / 10:.1f} working days"


def when(t):
    return f"{t:%a %b} {t.day}, {t:%I:%M %p}".replace(" 0", " ").replace(":00 ", " ") if pd.notna(t) else None


def bucket(days):
    return "1-30 days" if days <= 30 else "31-60 days" if days <= 60 else "61-90 days" if days <= 90 else "Over 90 days"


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
        for c in tags.columns:
            tk[c] = tags[c]
    else:
        tk["sensitive"] = tk["sensitive"].astype(str).str.lower().isin(["true", "1", "t"])
        if "invoice_refs" not in tk.columns:
            tk["invoice_refs"] = None
        tk["money_question"] = tk.get("money_question", pd.Series(False, index=tk.index)).astype(str).str.lower().isin(["true", "1", "t"])
    tk["invoice_refs"] = tk["invoice_refs"].where(tk["invoice_refs"].notna(), None)
    d["tickets"] = tk

    # Leads: clock hours and SDR working hours (8am to 5pm Central)
    ld = d["leads"]
    ld["reply_hours"] = (ld.first_response_at - ld.created_at).dt.total_seconds() / 3600
    ld["after_hours"] = (ld.created_at.dt.weekday >= 5) | (ld.created_at.dt.hour >= 16) | (ld.created_at.dt.hour < 8)
    d["leads"] = ld

    # Definition changes switch on only once their record is approved (definitions/changes.csv)
    d["approved_defs"] = set(t.get("approved_definitions") or [])
    ranked = d["customers"][d["customers"].status != "churned"].sort_values("current_arr", ascending=False)
    d["top50"] = set(ranked.customer_id.head(50))   # collections policy: a person reads anything for these first
    d["articles"] = d.get("help_center_articles")
    if d["articles"] is not None:
        d["articles"] = d["articles"].assign(last_updated=pd.to_datetime(d["articles"]["last_updated"], errors="coerce"))
    rel = d.get("releases")
    d["releases"] = rel.assign(released_on=pd.to_datetime(rel["released_on"], errors="coerce")) if rel is not None else None
    dt = d.get("dispute_tracking")
    d["disputes"] = {} if dt is None or not len(dt) else {r.customer_id: r for r in dt.sort_values("created_at").itertuples()}
    d["overrides"] = d.get("match_overrides", pd.DataFrame(columns=["payment_id", "invoice_id", "decided_by", "created_at"]))
    return d


def ticket_tags(tk):
    """Topic and sensitive-ticket tags from subject and body. Run inside Zendesk (as tags) or at load time,
    so the stored tickets table never holds ticket text."""
    text = (tk["subject"].fillna("") + " " + tk["body"].fillna("")).str.lower()
    return pd.DataFrame({
        "topic": [topic_for(x) for x in text],
        "sensitive": text.str.contains(r"lawyer|legal action|solicitor|regulator|chargeback|cancel", regex=True),
        # Only the invoice numbers a ticket names are kept, never the text around them.
        "invoice_refs": [";".join(sorted({f"INV-{n}" for n in re.findall(r"\binv(?:oice)?[-\s#]*(\d{5})", x)})) or None for x in text],
        "money_question": text.str.contains(MONEY_WORDS, regex=True),
    }, index=tk.index)


# A ticket that talks about invoices, charges or payments: finance asks the account manager before chasing.
MONEY_WORDS = r"\b(?:invoices?|invoiced|billed|billing|charged?|charges|refunds?|credit|waived?|overcharg\w*|price|amount|paid|payments?)\b"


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


def match_receipts(d, receipts, open_invoices, all_open=None, as_of=None):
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
                pool = all_open if all_open is not None else open_invoices
                hit = pool[pool.invoice_id == o.invoice_id.strip()]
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
        row = {
            "payment_id": p.payment_id, "received": p.received_date.strftime("%Y-%m-%d"),
            "payer": p.payer_name, "amount": float(p.amount), "memo": None if pd.isna(p.memo) else p.memo,
            "likely_invoice": None if best is None else best.invoice_id,
            "likely_customer": None if best is None else best.customer_name,
            "how": how,
        }
        # Why a person still has to act, and what to pick
        if all_open is not None:
            same = all_open[np.isclose(all_open.amount, p.amount)]
            same = same[[similar(p.payer_name, n) >= 0.8 for n in same.customer_name]] if len(same) else same
            if best is not None and len(same) > 1:
                row["reason"] = f"{len(same)} open invoices from this customer for this amount: pick one (oldest is {same.sort_values('due_date').invoice_id.iloc[0]})"
                row["suggested"] = same.sort_values("due_date").invoice_id.iloc[0]
            elif best is not None and how == "invoice number in the memo":
                row["reason"] = "Invoice number in the memo: confirm"
            elif best is not None:
                row["reason"] = "No invoice number in the memo; one open invoice from this customer for this amount: confirm"
            else:
                nums = re.findall(r"(?:inv[-\s]?)?(\d{5})", str(p.memo).lower()) if pd.notna(p.memo) else []
                early = all_open[all_open.invoice_id.isin([f"INV-{n}" for n in nums])]
                if not len(early) and len(same):
                    early = same
                if len(early):
                    row["suggested"] = early.invoice_id.iloc[0]
                    row["suggested_customer"] = early.customer_name.iloc[0]
                    row["reason"] = f"Paid before the due date ({early.due_date.iloc[0]:%b %d}): apply to {early.invoice_id.iloc[0]}"
                else:
                    row["reason"] = "No open invoice matches the payer and amount: ask the customer what it pays"
            row["suggested"] = row.get("suggested") or row["likely_invoice"]
            if as_of is not None:
                row["waiting_days"] = int(np.busday_count(p.received_date.date(), as_of.normalize().date()))
        out.append(row)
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
    recent = p[(p.applied_date <= we) & (p.applied_date > we - pd.Timedelta(weeks=13)) & (p.method != "card")]
    lag = np.busday_count(recent.received_date.values.astype("datetime64[D]"), recent.applied_date.values.astype("datetime64[D]")) if len(recent) else []
    m["cash"] = {
        "label": "Cash collected", "unit": "usd", "value": float(rec.amount.sum()), "count": len(rec),
        "by_method": {k: float(v) for k, v in rec.groupby("method").amount.sum().items()},
        "unapplied_count": len(unap), "unapplied_amount": float(unap.amount.sum()), "good": "up",
        "unmatched_over_5_days": [f"{r.payer_name} {money(r.amount)}, received {r.received_date:%b %d}"
                                  for r in stale.sort_values("received_date").itertuples()],
        "stuck_amount": float(stale.amount.sum()),
        "match_days_typical": None if not len(lag) else float(np.median(lag)),
        "match_over_5_pct": None if not len(lag) else float((np.array(lag) > 5).mean() * 100),
    }

    # 4. Overdue invoices
    od = overdue_at(d, we)
    od_prev = overdue_at(d, pwe)
    newly = od[~od.invoice_id.isin(od_prev.invoice_id)]
    cleared = od_prev[~od_prev.invoice_id.isin(od.invoice_id)]
    inv = d["invoices"]
    all_open = inv[(inv.issue_date <= we) & (inv.paid_date.isna() | (inv.paid_date > we)) & (inv.status != "written_off")]
    receipts = match_receipts(d, unap, od, all_open, we)
    likely_paid = [r for r in receipts if r["likely_invoice"]]
    likely_paid_amt = float(od[od.invoice_id.isin([r["likely_invoice"] for r in likely_paid])].amount.sum())
    open_tk = open_tickets_at(d, we)
    od_with_tickets = []
    for cid, g in od.groupby("customer_id"):
        tks = open_tk[open_tk.customer_id == cid]
        if not len(tks):
            continue
        cust = d["cust"].loc[cid] if cid in d["cust"].index else None
        overdue_ids = set(g.invoice_id)
        oldest = int((we.normalize() - g.due_date.min()).days)
        rows, named, escal, money_q = [], [], False, False
        for r in tks.sort_values("created_at").itertuples():
            refs = [x for x in str(r.invoice_refs or "").split(";") if x]
            hit = sorted(overdue_ids.intersection(refs))
            named += hit
            escal = escal or bool(r.sensitive)
            money_q = money_q or bool(r.money_question) or r.category == "Billing"
            rows.append({"id": r.ticket_id, "category": None if pd.isna(r.category) else r.category,
                         "topic": None if pd.isna(r.topic) else r.topic, "status": r.status,
                         "assignee": None if pd.isna(r.assignee) else r.assignee,
                         "open_days": int((we - r.created_at).days), "names_invoice": hit})
        if named or escal:
            group, why = "hold", (f"Ticket {rows[[bool(x['names_invoice']) for x in rows].index(True)]['id']} names overdue invoice {named[0]}: treat as disputed"
                                  if named else "Ticket marked as an escalation (legal, chargeback or cancellation)")
        elif money_q:
            b = [x for x in rows if x["category"] == "Billing"]
            t0 = (b or rows)[0]
            group, why = "ask", (f"{len(b)} billing ticket{'s' if len(b) > 1 else ''} open, oldest {t0['open_days']} days ({t0['id']})" if b
                                 else f"Ticket {t0['id']} is about invoices or payments, open {t0['open_days']} days")
        else:
            t0 = rows[0]
            group, why = "chase", f"Ticket {t0['id']} is not about billing ({t0['topic'] or t0['category'] or 'general question'})"
        od_with_tickets.append({"customer_id": cid, "customer": g.customer_name.iloc[0], "overdue": float(g.amount.sum()),
                                "support_agent": next((x["assignee"] for x in rows if x["names_invoice"]), rows[0]["assignee"]),
                                "invoices": len(g), "oldest_days": oldest, "bucket": bucket(oldest),
                                "account_manager": None if cust is None else cust.account_manager,
                                "top50": bool(cid in d["top50"]),
                                "plan": None if cust is None else cust.plan,
                                "open_tickets": len(tks), "ticket_ids": tks.ticket_id.tolist(), "tickets": rows,
                                "categories": sorted(set(tks.category.dropna())), "group": group, "why": why})
    order = {"hold": 0, "ask": 1, "chase": 2}
    od_with_tickets.sort(key=lambda x: (order[x["group"]], -x["overdue"]))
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
        "with_open_tickets": od_with_tickets,
        "ticket_groups": {k: {"count": sum(1 for x in od_with_tickets if x["group"] == k),
                              "amount": float(sum(x["overdue"] for x in od_with_tickets if x["group"] == k))}
                          for k in ("hold", "ask", "chase")},
        "ticket_top50": sum(1 for x in od_with_tickets if x["top50"]),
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
    why_demo = []
    if len(demo):
        own = demo.owner.value_counts()
        if len(own) and own.iloc[0] / len(demo) >= 0.6:
            why_demo.append(f"{own.index[0]} owns {own.iloc[0]} of {len(demo)} demo requests: one person replies to nearly all inbound demand, with no backup.")
    prior = ld[(ld.created_at >= ws - pd.Timedelta(weeks=8)) & (ld.created_at < ws)]
    top_owner = demo.owner.value_counts().index[0] if len(demo) and demo.owner.notna().any() else None
    prior_rep = ld[(ld.first_response_at >= ws - pd.Timedelta(weeks=8)) & (ld.first_response_at < ws) & (ld.owner == top_owner)]
    for i in range(5):
        day0 = ws.normalize() + pd.Timedelta(days=i)
        if day0 > monday_run:
            break
        arrived = int(((wl.created_at >= day0) & (wl.created_at < day0 + pd.Timedelta(days=1))).sum())
        usual = float((prior.created_at.dt.weekday == i).sum() / 8)
        sent = int(((ld.first_response_at >= day0) & (ld.first_response_at < day0 + pd.Timedelta(days=1)) & (ld.owner == top_owner)).sum()) if top_owner else 0
        usual_sent = float((prior_rep.first_response_at.dt.weekday == i).sum() / 8)
        if usual >= 4 and arrived < 0.4 * usual:
            why_demo.append(f"{day0:%a %b} {day0.day}: only {arrived} lead{'s' if arrived != 1 else ''} arrived vs about {usual:.0f} on a typical {day0:%A}. Check the website form was working.")
        if top_owner and usual_sent >= 4 and sent <= 1:
            why_demo.append(f"{day0:%a %b} {day0.day}: {top_owner.split()[0]} sent {sent} repl{'y' if sent == 1 else 'ies'} vs about {usual_sent:.0f} on a typical {day0:%A}. Possible absence with no cover.")
    wkend = demo[(demo.created_at.dt.weekday >= 5) | (demo.created_at.dt.hour < 8) | (demo.created_at.dt.hour >= 17)]
    if len(wkend):
        # Outside working hours the clock is paused, so these are not counted against the team.
        waits = [business_hours(c, r, 8, 17) for c, r in zip(wkend.created_at, wkend.first_response_at) if pd.notna(r) and r <= monday_run]
        why_demo.append(f"{len(wkend)} demo request{'s' if len(wkend) > 1 else ''} arrived outside working hours (evenings or the weekend). "
                        f"The clock starts at 8am the next working day, so the team is not penalised for them"
                        + (f"; once the clock started they waited up to {max(waits):.1f} working hours" if waits else "") + ".")
    day_demo = [h for h, ok, c in zip(demo_bh, demo_replied, demo.created_at) if ok and c.weekday() < 5 and 8 <= c.hour < 17]
    if day_demo:
        why_demo.append(f"Requests that arrived in working hours still waited about {np.median(day_demo):.1f} working hours: "
                        f"each lead is read and researched before a reply, and replies go out in batches.")
    junk = int(demo.status.isin(["Disqualified", "Duplicate"]).sum())
    if junk:
        why_demo.append(f"{junk} of {len(demo)} demo requests were disqualified or duplicates, which takes the same reading time.")
    m["leads"] = {
        "why": why_demo,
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
    wt_all = tk[(tk.created_at >= ws) & (tk.created_at <= we)]
    # A ticket with no reply yet is only a miss once its working-hours clock has passed the target.
    # Weekend and overnight tickets have not used any working time yet, so they are "not yet due".
    elapsed = [business_hours(c, monday_run, 8, 18) if pd.isna(r) else np.nan for c, r in zip(wt_all.created_at, wt_all.first_response_at)]
    would_be_not_due = np.array([pd.notna(e) and e < lim for e, lim in zip(elapsed, wt_all.sla_limit)], dtype=bool)
    clock_fix = "response-clock-not-yet-due" in d["approved_defs"]
    not_due_mask = would_be_not_due if clock_fix else np.zeros(len(wt_all), dtype=bool)
    wt_all = wt_all.assign(elapsed_bh=elapsed)
    not_due = wt_all[not_due_mask]
    wt = wt_all[~not_due_mask]
    ent = wt[wt.plan == "Enterprise"]
    ent_miss = ent[~ent.sla_met]
    rated = wt_all.csat_rating.dropna()
    miss_rows = []
    for r in ent_miss.sort_values("created_at").itertuples():
        took = r.first_reply_bh if pd.notna(r.first_reply_bh) else r.elapsed_bh
        outside = r.created_at.weekday() >= 5 or not (8 <= r.created_at.hour < 18)
        miss_rows.append({"customer": r.customer_name, "ticket": r.ticket_id, "arrived": when(r.created_at),
                          "replied": when(r.first_response_at) if pd.notna(r.first_response_at) else None,
                          "took": dur(took) + ("" if pd.notna(r.first_reply_bh) else ", no reply yet"),
                          "over_by": "no working time used yet" if took < 1.0 else dur(took - 1.0), "pending": bool(took < 1.0),
                          "assignee": None if pd.isna(r.assignee) else r.assignee,
                          "category": None if pd.isna(r.category) else r.category, "outside_hours": bool(outside)})
    why_sup = []
    ent_nd = not_due[not_due.plan == "Enterprise"]
    pending_nd = wt_all[would_be_not_due & ~not_due_mask & (wt_all.plan == "Enterprise")]
    if len(pending_nd):
        why_sup.append(f"{len(pending_nd)} of these misses arrived outside working hours and had used no working time yet. "
                       f"A proposed definition change would count them as not due; it waits on the Head of Support checking "
                       f"what Enterprise contracts promise out of hours.")
    if len(ent_nd):
        why_sup.append(f"{len(ent_nd)} Enterprise ticket{'s' if len(ent_nd) > 1 else ''} arrived outside working hours and "
                       f"{'are' if len(ent_nd) > 1 else 'is'} not due yet: not counted as missed.")
    if len(ent_miss):
        out = [x for x in miss_rows if x["outside_hours"]]
        if out:
            why_sup.append(f"{len(out)} of {len(ent_miss)} misses arrived outside working hours, so the first hour started at 8am.")
        by = ent_miss.assignee.value_counts()
        prior_ent = tk[(tk.plan == "Enterprise") & (tk.created_at >= ws - pd.Timedelta(weeks=8)) & (tk.created_at < ws)]
        for who, n in by.items():
            mine = wt_all[(wt_all.plan == "Enterprise") & (wt_all.assignee == who)]
            share_now = len(mine) / max(len(wt_all[wt_all.plan == "Enterprise"]), 1)
            share_usual = (prior_ent.assignee == who).mean() if len(prior_ent) else 0
            cat = mine.category.value_counts()
            why_sup.append(f"{n} of {len(ent_miss)} misses were {who}'s. {who.split()[0]} received {len(mine)} of "
                           f"{len(wt_all[wt_all.plan == 'Enterprise'])} Enterprise tickets this week, against a usual share of about {share_usual * 100:.0f}%"
                           + (": " + ", ".join(f"{v} {k}" for k, v in cat.items()) if len(cat) else "")
                           + ". No one picks up Enterprise first replies when that queue is busy." if share_now >= 1.5 * max(share_usual, 0.01)
                           else f"{n} of {len(ent_miss)} misses were {who}'s.")
    agents = tk[(tk.created_at >= ws - pd.Timedelta(weeks=4)) & (tk.created_at < ws)].assignee.dropna().unique()
    quiet = []
    for i in range(5):
        day0 = ws.normalize() + pd.Timedelta(days=i)
        if day0 + pd.Timedelta(hours=18) > monday_run:
            break
        sent = set(tk[(tk.first_response_at >= day0) & (tk.first_response_at < day0 + pd.Timedelta(days=1))].assignee.dropna())
        quiet += [f"{a} on {day0:%a %b} {day0.day}" for a in agents if a not in sent]
    if len(agents):
        why_sup.append(f"No first replies from {', '.join(quiet)}: possible absence. Check their tickets were covered." if quiet else
                       f"All {len(agents)} agents sent first replies on every weekday: no sign of an absence. A leave calendar is not connected yet.")
    topic_detail = {}
    for topic, g in wt_all[wt_all.topic.notna()].groupby("topic"):
        if len(g) < 4:
            continue
        cats = g.category.fillna("Untagged").value_counts()
        how_to, bugs = int(cats.get("How-to", 0)), int(cats.get("Bug", 0))
        lines = [f"{how_to} of {len(g)} are how-to questions and {bugs} {'is a bug report' if bugs == 1 else 'are bug reports'}"
                 + (": this points to a documentation or training gap, not something broken." if how_to >= 0.6 * len(g)
                    else ": this points to something broken. Check recent releases." if bugs >= 0.5 * len(g) else ".")]
        lines.append(f"Spread over {g.created_at.dt.date.nunique()} days and {g.customer_id.nunique()} customers"
                     + (", " + ", ".join(f"{k} {v}" for k, v in d["cust"].reindex(g.customer_id).accounting_integration.fillna("none").value_counts().items())
                        if topic == "Accounting sync" and "accounting_integration" in d["cust"].columns else "") + ".")
        rel = d.get("releases")
        if rel is not None and len(rel):
            near = rel[(rel.released_on >= ws - pd.Timedelta(days=14)) & (rel.released_on <= we)]
            last = rel[rel.released_on <= we].sort_values("released_on").tail(1)
            lines.append("Release " + "; ".join(f"{r.released_on:%b %d}: {r.name}" for r in near.itertuples()) + " came just before this." if len(near)
                         else "No release in the 14 days before." + (f" Last release on the log: {last.name.iloc[0]} ({last.released_on.iloc[0]:%b %d, %Y})." if len(last) else ""))
        art = d.get("articles")
        pat = dict(TOPICS).get(topic)
        pat = re.sub(r"\((?!\?)", "(?:", pat) if pat else pat
        if art is not None and pat:
            hits = art[art.title.str.lower().str.contains(pat, regex=True) | art.title.str.lower().str.contains(topic.lower().split()[0])]
            old_a = hits[hits.last_updated < we - pd.Timedelta(days=365)].sort_values("last_updated")
            if len(old_a):
                lines.append(f"{len(old_a)} of {len(hits)} help articles on this topic were last updated over a year ago: "
                             + ", ".join(f"'{r.title}' ({r.last_updated:%b %Y})" for r in old_a.head(3).itertuples()) + ".")
        topic_detail[topic] = lines
    m["support"] = {
        "label": "Support tickets", "unit": "count", "value": len(wt_all), "good": "down",
        "by_category": {k: int(v) for k, v in wt_all.category.fillna("Untagged").value_counts().items()},
        "sla_met_pct": None if wt.empty else float(wt.sla_met.mean() * 100),
        "first_reply_typical_bh": None if wt.empty else float(wt.first_reply_bh.median()),
        "enterprise_tickets": len(ent), "enterprise_missed": len(ent_miss),
        "enterprise_not_due": len(ent_nd), "not_due": len(not_due), "enterprise_pending_not_due": len(pending_nd),
        "enterprise_within_hour_pct": None if ent.empty else float((len(ent) - len(ent_miss)) / len(ent) * 100),
        "enterprise_missed_list": [f"{x['customer']}: ticket {x['ticket']} ({x['took']})" for x in miss_rows],
        "enterprise_misses": miss_rows, "why": why_sup, "topic_detail": topic_detail,
        "csat_pct": None if rated.empty else float((rated >= 4).mean() * 100), "csat_rated": int(len(rated)),
        "sensitive": len(wt_all[wt_all.sensitive]),
        "reply_before_created": int(wt_all.reply_before_created.sum()),
        "open_at_week_end": len(open_tickets_at(d, we)),
        "topics": {k: int(v) for k, v in wt_all.topic.dropna().value_counts().items()},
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


DISPUTES = {}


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
                surges.append({"topic": t, "this_week": n, "typical": round(base, 1),
                               "why": w["metrics"]["support"].get("topic_detail", {}).get(t, [])})
        w["metrics"]["support"]["topic_surges"] = sorted(surges, key=lambda s: -s["this_week"])
        # Disputes (customers in the hold group): owner, resolve-by date and status carried week to week
        for x in w["metrics"]["overdue"]["with_open_tickets"]:
            if x["group"] != "hold":
                continue
            since = w["week_start"]
            for back in reversed(weeks[:i]):
                if any(y["customer"] == x["customer"] and y["group"] == "hold" for y in back["metrics"]["overdue"].get("with_open_tickets", [])):
                    since = back["week_start"]
                else:
                    break
            default_due = str(np.busday_offset(np.datetime64(week_end(pd.Timestamp(since)).date()), 10, roll="forward"))
            dec = DISPUTES.get(x.get("customer_id"))
            x["on_hold_since"] = since
            x["owner"] = (dec.owner if dec is not None and isinstance(dec.owner, str) and dec.owner else x.get("account_manager"))
            x["due"] = (str(dec.due_date)[:10] if dec is not None and pd.notna(dec.due_date) else default_due)
            x["status"] = (dec.status if dec is not None and isinstance(dec.status, str) and dec.status else "open")
            x["past_due"] = bool(x["status"] not in ("paid", "credit note issued") and w["week_end"] > x["due"])
        counts = [p["metrics"]["cash"]["unapplied_count"] for p in prev]
        w["metrics"]["cash"]["unmatched_count_range"] = [min(counts), max(counts)] if counts else None
        yr = [h["metrics"]["leads"]["demo_within_hour_pct"] for h in weeks[max(0, i - 52):i]
              if h["metrics"]["leads"]["demo_within_hour_pct"] is not None]
        ld = w["metrics"]["leads"]
        if yr and ld["demo_within_hour_pct"] is not None and max(yr) < 25:
            ld["why"] = ld.get("why", []) + [f"Within 1 hour has been {min(yr):.0f} to {max(yr):.0f}% in every week of the last year: "
                                              f"this is how the process works today, not a one-off week."]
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
                      f"{ld['demo_within_hour']} of {ld['demo_requests']} demo requests {'was' if ld['demo_within_hour'] == 1 else 'were'} answered within 1 working hour "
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
        "needs_attention": [{"metric": f["area"], "text": f["text"], "owner": f["owner"]} for f in attention_for(w["flags"])],
        "not_explained": [],
        "checks": {"headline": [], "changes": [[] for _ in changes], "needs_attention": [[] for _ in attention_for(w["flags"])], "not_explained": []},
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
    if od["with_open_tickets"]:
        g = od["ticket_groups"]
        parts = [f"hold {g['hold']['count']} ({money(g['hold']['amount'])}, the ticket disputes the invoice)" if g["hold"]["count"] else "",
                 f"ask the account manager on {g['ask']['count']} ({money(g['ask']['amount'])})" if g["ask"]["count"] else "",
                 f"chase {g['chase']['count']} as normal ({money(g['chase']['amount'])})" if g["chase"]["count"] else ""]
        t50 = od.get("ticket_top50", 0)
        add("overdue", f"{len(od['with_open_tickets'])} overdue customers have open support tickets. Recommended: " + "; ".join(x for x in parts if x) + "."
                       + (f" {t50} {'is a' if t50 == 1 else 'are'} top-50 account{'' if t50 == 1 else 's'}: through the account manager only." if t50 else ""))
    late = [x for x in od.get("with_open_tickets", []) if x.get("past_due")]
    if late:
        add("overdue", f"{len(late)} dispute{'s are' if len(late) > 1 else ' is'} past the resolve-by date: "
                       + ", ".join(f"{x['customer']} ({money(x['overdue'])}, {x['owner'].split(',')[0] if x.get('owner') else 'no owner'}, due {pd.Timestamp(x['due']):%b %d})" for x in late[:4]) + ".")
    c = m["cash"]
    if c["unmatched_over_5_days"] or od["likely_already_paid"] > 0:
        n = len(c["unmatched_over_5_days"])
        rng = c.get("unmatched_count_range")
        paid = (f"{money(od['likely_already_paid'])} of overdue looks already paid (money in, not yet matched): don't chase it. ") if od["likely_already_paid"] > 0 else ""
        pace = ""
        if c.get("match_days_typical") is not None:
            pace = (f"Matching is {'on pace' if c['match_days_typical'] <= 5 else 'behind'}: typically {c['match_days_typical']:.0f} working days, "
                    f"{c['unapplied_count']} waiting" + (f" vs a usual {rng[0]} to {rng[1]}" if rng else "") + ". ")
        stuck = (f"{n} payment{'s' if n > 1 else ''} ({money(c['stuck_amount'])}) waited over 5 working days, each with a suggested invoice: "
                 f"confirm in match review.") if n else ""
        add("cash_application", paid + pace + stuck)
    s = m["support"]
    if s["enterprise_missed"]:
        worst = max(s.get("enterprise_misses", []), key=lambda x: x["over_by"], default=None)
        names = ", ".join(f"{x['customer']} (over by {x['over_by']})" for x in s.get("enterprise_misses", []) if not x.get("pending"))
        add("support", f"Enterprise 1-hour response missed {s['enterprise_missed']} of {s['enterprise_tickets']} times: {names}"
                       + (f"; {s['enterprise_not_due']} more arrived at the weekend and are not due yet" if s.get("enterprise_not_due") else "")
                       + (f" ({s['enterprise_pending_not_due']} arrived out of hours with no working time used; a proposed change is waiting on sign-off)" if s.get("enterprise_pending_not_due") else "")
                       + f". Typical week: {fmt(t['ent_missed'])} misses.")
    if s["csat_pct"] is not None and s["csat_pct"] < 84 and s["csat_rated"] >= 5:
        add("support", f"Satisfaction {s['csat_pct']:.0f}% is below the 84% floor agreed with the COO "
                       f"(based on {s['csat_rated']} ratings).")
    for sg in s.get("topic_surges", []):
        lead = (sg.get("why") or [""])[0].split(":")[0]
        add("support", f"Unusual support topic: {sg['topic']}, {sg['this_week']} tickets vs about {sg['typical']} in a typical week"
                       + (f". {lead}." if lead else "."))
    ld = m["leads"]
    if ld["demo_requests"] and ld["demo_within_hour_pct"] is not None and ld["demo_within_hour_pct"] < 100:
        add("demo_response", f"{ld['demo_within_hour']} of {ld['demo_requests']} demo requests {'was' if ld['demo_within_hour'] == 1 else 'were'} answered within "
                             f"1 working hour (goal: every time)." + (" " + ld["why"][0] if ld.get("why") else ""))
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
    rank = {"data": 0 if w.get("stale_sources") else 9, "overdue": 1, "cash_application": 2, "support": 3, "demo_response": 4,
            "customers": 5, "pipeline": 6}
    return sorted(f, key=lambda x: rank.get(x["area"], 8))


def attention_for(flags, limit=6):
    """The first item from each area, then the rest, up to six. Partial-week notes are left to the page header."""
    pool = [x for x in flags if not x["text"].startswith("Partial week")]
    first, rest, seen = [], [], set()
    for x in pool:
        (rest if x["area"] in seen else first).append(x)
        seen.add(x["area"])
    order = {id(x): i for i, x in enumerate(pool)}
    return sorted((first + rest)[:limit], key=lambda x: order[id(x)])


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
    global DISPUTES
    DISPUTES = d["disputes"]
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
