"""Promise-outcome pairing and rule-based labelling (CPU only, no models).

Inputs  (from the draft dataset zip):
  outcomes_tiered.csv   company, scope, fy, value_tco2e, tier, note
  target_candidates.csv company, fy, sentence, ...
Output: a table of (target, later fiscal year) pairs with a rule label:
  supported | contradicted | insufficient   (+ the reason)
"""
import re
import pandas as pd

FYS = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]


def fy_label(start_year):
    return f"{start_year}-{str(start_year + 1)[-2:]}"


# ---------- parse a target sentence ----------
def parse_target(s):
    low = s.lower()
    out = {}
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", s)
    out["pct"] = float(m.group(1)) if m else None
    out["netzero"] = bool(re.search(r"net[\s-]*zero|carbon[\s-]*neutral|carbon[\s-]*negative", low))
    out["intensity"] = "intensity" in low
    out["scope3"] = bool(re.search(r"scope\s*3", low))
    out["renewable"] = bool(re.search(r"renewable|re100|electricity", low)) and not re.search(r"emission", low)
    out["energy"] = ("energy" in low) and not re.search(r"emission|ghg|carbon", low)
    out["emission"] = bool(re.search(r"emission|ghg|greenhouse|carbon|scope\s*[12]", low))
    # deadline: last explicit year mentioned after a 'by/till/until' cue, else last year in text
    dl = None
    for m in re.finditer(r"(?:by|till|until|before)\s+(?:the\s+(?:end\s+of\s+)?)?(?:FY\s*|F\.Y\.\s*)?(20\d\d)(?:\s*[-–/]\s*(\d\d))?", s, re.I):
        dl = int(m.group(1))
        if m.group(2):  # FY range: deadline is the fiscal year ending year+1
            dl = dl  # keep start year of the FY
    if dl is None:
        m = re.search(r"(?:by|till|until)\s+(?:FY\s*)(\d{2})\b", s, re.I)
        if m:
            dl = 2000 + int(m.group(1)) - 1
    out["deadline_start_year"] = dl
    # baseline: only accept an explicit fiscal-year range (e.g. FY 2020-21) -> unambiguous
    bl = re.search(r"(?:baseline|base year|compared (?:to|with)|from|against|over|vs\.?)\D{0,25}(?:FY\s*)?(20\d\d)\s*[-–/]\s*(\d\d)\b", s, re.I)
    out["baseline_fy"] = fy_label(int(bl.group(1))) if bl else None
    out["baseline_vague"] = bool(re.search(r"baseline|base year|compared (?:to|with)|against", low)) and bl is None
    return out


def metric_kind(t):
    if t["netzero"]:
        return "net-zero"
    if t["renewable"]:
        return "renewable-share"
    if t["energy"]:
        return "energy"
    if t["scope3"]:
        return "scope3"
    if t["intensity"] and t["emission"]:
        return "emission-intensity"
    if t["emission"]:
        return "emission-absolute"
    return "other"


# ---------- outcomes ----------
def load_outcomes(df):
    """total Scope1+2 per company-year (only when both scopes are present and not flagged)."""
    d = df[df.tier != "flagged"].copy()
    d["value_tco2e"] = pd.to_numeric(d["value_tco2e"], errors="coerce")
    p = d.pivot_table(index=["company", "fy"], columns="scope", values="value_tco2e", aggfunc="first").reset_index()
    p.columns.name = None
    p["scope12"] = p.get("Scope 1") + p.get("Scope 2")
    return p


def label_pair(t, kind, outcomes_co, report_fy, outcome_fy):
    """rule label for one target vs the outcome in outcome_fy. returns (label, reason, detail)"""
    if kind != "emission-absolute":
        return "insufficient", f"metric-not-checkable-from-scope12-totals ({kind})", ""
    if t["pct"] is None:
        return "insufficient", "no-numeric-magnitude", ""
    if t["baseline_fy"] is None:
        return "insufficient", "baseline-year-not-explicit" if t["baseline_vague"] else "no-baseline", ""
    row = outcomes_co.set_index("fy")["scope12"]
    if t["baseline_fy"] not in row.index:
        return "insufficient", "baseline-year-not-in-our-data", ""
    if outcome_fy not in row.index:
        return "insufficient", "outcome-year-missing", ""
    base, now = row[t["baseline_fy"]], row[outcome_fy]
    if base <= 0:
        return "insufficient", "bad-baseline-value", ""
    change = (now - base) / base * 100.0  # negative = reduction
    detail = f"Scope1+2 {t['baseline_fy']}={base:,.0f} -> {outcome_fy}={now:,.0f} ({change:+.1f}%)"
    dl = t["deadline_start_year"]
    deadline_reached = dl is not None and int(outcome_fy[:4]) >= dl
    if deadline_reached:
        return ("supported" if -change >= t["pct"] else "contradicted"), "deadline-reached", detail
    if change > 0:
        return "contradicted", "interim-emissions-rose-vs-baseline", detail
    # interim: proportionate progress on a straight line baseline->deadline
    if dl is not None:
        b0 = int(t["baseline_fy"][:4])
        frac = max(0.0, min(1.0, (int(outcome_fy[:4]) - b0) / max(1, dl - b0)))
        return ("supported" if -change >= t["pct"] * frac else "insufficient"), "interim-linear-pace", detail
    return "insufficient", "no-deadline", detail


def build_pairs(outcomes_tiered, target_candidates, keep=None):
    """keep: optional boolean Series aligned to target_candidates (classifier filter)."""
    oc = load_outcomes(outcomes_tiered)
    tc = target_candidates.copy()
    if keep is not None:
        tc = tc[keep.values]
    rows = []
    for i, r in tc.iterrows():
        t = parse_target(r["sentence"])
        kind = metric_kind(t)
        co = oc[oc.company == r["company"]]
        later = [fy for fy in FYS if fy > r["fy"]]
        for ofy in later:
            has_any = (not co.empty) and ofy in set(co.fy)
            if co.empty or not has_any:
                continue  # no reported outcome in that year -> no pair
            lab, why, detail = label_pair(t, kind, co, r["fy"], ofy)
            val = co.set_index("fy")["scope12"].get(ofy)
            rows.append(dict(company=r["company"], target_fy=r["fy"], outcome_fy=ofy, target_text=r["sentence"],
                             kind=kind, pct=t["pct"], deadline_start_year=t["deadline_start_year"],
                             baseline_fy=t["baseline_fy"], outcome_scope12_tco2e=val,
                             rule_label=lab, rule_reason=why, rule_detail=detail))
    return pd.DataFrame(rows)


def outcome_statement(pair, outcomes_co):
    """short natural-language outcome text for the NLI premise"""
    row = outcomes_co.set_index("fy")["scope12"]
    ofy, tfy = pair["outcome_fy"], pair["target_fy"]
    now = row.get(ofy)
    s = f"{pair['company']} reported combined Scope 1 and Scope 2 emissions of {now:,.0f} tCO2e in FY{ofy}."
    if tfy in row.index and row[tfy] > 0:
        ch = (now - row[tfy]) / row[tfy] * 100
        s += f" In FY{tfy} they were {row[tfy]:,.0f} tCO2e, a change of {ch:+.1f}%."
    if pair["baseline_fy"] in row.index and row[pair["baseline_fy"]] > 0:
        ch = (now - row[pair["baseline_fy"]]) / row[pair["baseline_fy"]] * 100
        s += f" Compared with the FY{pair['baseline_fy']} baseline the change is {ch:+.1f}%."
    return s
