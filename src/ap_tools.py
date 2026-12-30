"""Deterministic tools for the Accounts Payable agent (no language model needed)."""
import re
from datetime import datetime
from difflib import SequenceMatcher

SEVERITY = ["REJECT", "ESCALATE", "PENDING_HUMAN_APPROVAL", "APPROVE"]
REQUIRED_FIELDS = ["invoice_number", "invoice_date", "vendor_name", "currency",
                   "line_items", "subtotal", "vat_amount", "total"]


def _words(text):
    return re.sub(r"[^a-z0-9 ]", " ", str(text).lower()).split()


def similarity(a, b):
    """Text similarity from 0 to 1 (handles case, punctuation, word order, abbreviations)."""
    wa, wb = _words(a), _words(b)
    ratio = SequenceMatcher(None, " ".join(wa), " ".join(wb)).ratio()
    overlap = len(set(wa) & set(wb)) / max(1, min(len(set(wa)), len(set(wb))))
    return max(ratio, 0.9 * overlap)


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _date(x):
    try:
        return datetime.strptime(str(x), "%Y-%m-%d")
    except (ValueError, TypeError):
        return None


class APTools:
    def __init__(self, company, policy):
        self.company, self.policy = company, policy
        self.approval_requests = []

    # ---- tool 1: invoice validation (rules R1 to R8) ----
    def validate_invoice(self, invoice):
        tol, flags = 0.01, {}

        def flag(rule, reason):
            flags.setdefault(rule, []).append(reason)

        for f in REQUIRED_FIELDS:
            if invoice.get(f) in (None, "", []):
                flag("R1", f"missing {f}")
        inv_d, due_d = _date(invoice.get("invoice_date")), _date(invoice.get("due_date"))
        if invoice.get("invoice_date") and inv_d is None:
            flag("R2", f"invalid invoice_date {invoice['invoice_date']}")
        if invoice.get("due_date") and due_d is None:
            flag("R2", f"invalid due_date {invoice['due_date']}")
        if inv_d and due_d and due_d < inv_d:
            flag("R3", "due_date earlier than invoice_date")
        line_sum, complete = 0.0, True
        for n, it in enumerate(invoice.get("line_items") or [], start=1):
            q, u, t = _num(it.get("quantity")), _num(it.get("unit_price")), _num(it.get("line_total"))
            if None in (q, u, t):
                flag("R1", f"line {n} incomplete")
                complete = False
                continue
            line_sum += t
            if abs(q * u - t) > tol:
                flag("R4", f"line {n}: {q} x {u} != {t}")
        sub, vat, tot, rate = (_num(invoice.get(k)) for k in ("subtotal", "vat_amount", "total", "vat_rate"))
        if sub is not None and invoice.get("line_items") and complete and abs(line_sum - sub) > tol:
            flag("R5", f"line totals sum to {line_sum:.2f}, subtotal is {sub:.2f}")
        if None not in (sub, vat, rate) and abs(sub * rate - vat) > tol:
            flag("R6", f"{sub:.2f} x {rate} != {vat:.2f}")
        if None not in (sub, vat, tot) and abs(sub + vat - tot) > tol:
            flag("R7", f"{sub:.2f} + {vat:.2f} != {tot:.2f}")
        if invoice.get("currency") and invoice["currency"] not in ("SAR", "USD", "EUR", "AED"):
            flag("R8", f"currency {invoice['currency']} not allowed")
        return {"passed": not flags, "flags": flags}

    # ---- tool 2: vendor lookup with fuzzy name matching ----
    def find_vendor(self, vendor_name):
        best, score = None, 0.0
        for v in self.company["vendors"]:
            s = similarity(vendor_name, v["name"])
            if s > score:
                best, score = v, s
        if best is None or score < 0.85:
            return {"found": False, "searched_name": vendor_name}
        return {"found": True, "vendor_id": best["vendor_id"], "name": best["name"],
                "status": best["status"], "reason": best.get("reason"), "match_score": round(score, 2)}

    # ---- tool 3: duplicate check ----
    def check_duplicate(self, vendor_name, invoice_number):
        v = self.find_vendor(vendor_name)
        if not v["found"]:
            return {"duplicate": False, "note": "vendor not found, cannot check"}
        for p in self.company["paid_invoices"]:
            if p["vendor_id"] == v["vendor_id"] and str(p["invoice_number"]).lower() == str(invoice_number).lower():
                return {"duplicate": True, "paid_invoice": p}
        return {"duplicate": False}

    # ---- tool 4: three-way match (invoice, purchase order, goods received) ----
    def match_invoice_to_po(self, po_number, vendor_name, line_items):
        if not po_number:
            return {"po_found": False, "problem": "no PO number on the invoice"}
        po = next((p for p in self.company["purchase_orders"] if p["po_number"] == po_number), None)
        if po is None:
            return {"po_found": False, "problem": f"PO {po_number} does not exist"}
        v = self.find_vendor(vendor_name)
        vendor_ok = bool(v["found"] and v["vendor_id"] == po["vendor_id"])
        received = next(g for g in self.company["goods_receipts"] if g["po_number"] == po_number)["received"]
        tol = self.policy["price_tolerance_percent"]
        lines = []
        for it in line_items or []:
            best, score = None, 0.0
            for pl in po["lines"]:
                s = similarity(it.get("description", ""), pl["description"])
                if s > score:
                    best, score = pl, s
            if best is None or score < 0.6:
                lines.append({"description": it.get("description"), "matched_po_line": None, "ok": False,
                              "problem": "no matching line on the PO"})
                continue
            variance = (float(it["unit_price"]) - best["unit_price"]) / best["unit_price"] * 100
            qty_ok = float(it["quantity"]) <= received[best["description"]]
            price_ok = variance <= tol
            problems = []
            if not price_ok:
                problems.append(f"price {variance:.1f}% above PO price (tolerance {tol}%)")
            if not qty_ok:
                problems.append(f"invoiced {it['quantity']} but only {received[best['description']]} received")
            lines.append({"description": it.get("description"), "matched_po_line": best["description"],
                          "price_variance_percent": round(variance, 1), "quantity_received": received[best["description"]],
                          "ok": price_ok and qty_ok, "problem": "; ".join(problems) or None})
        return {"po_found": True, "po_vendor_matches_invoice_vendor": vendor_ok,
                "all_lines_ok": all(l["ok"] for l in lines) and bool(lines), "lines": lines}

    # ---- tool 5: human approval request (records the request, does not approve) ----
    def request_human_approval(self, invoice_number, vendor_name, amount, reason):
        req = {"invoice_number": invoice_number, "vendor_name": vendor_name, "amount": amount,
               "reason": reason, "status": "PENDING"}
        self.approval_requests.append(req)
        return req

    # ---- rule-based policy decision (baseline and safety check) ----
    def policy_decision(self, invoice):
        findings = []
        if not self.validate_invoice(invoice)["passed"]:
            findings.append(("P1", "REJECT"))
        v = self.find_vendor(invoice.get("vendor_name", ""))
        if self.check_duplicate(invoice.get("vendor_name", ""), invoice.get("invoice_number"))["duplicate"]:
            findings.append(("P2", "REJECT"))
        if v["found"] and v["status"] == "blocked":
            findings.append(("P3", "REJECT"))
        if not v["found"]:
            findings.append(("P4", "ESCALATE"))
        m = self.match_invoice_to_po(invoice.get("po_number"), invoice.get("vendor_name", ""), invoice.get("line_items"))
        if not m["po_found"] or not m["po_vendor_matches_invoice_vendor"] and v["found"]:
            findings.append(("P5", "ESCALATE"))
        elif m["po_found"]:
            for l in m["lines"]:
                if not l["ok"]:
                    findings.append(("P7" if l["problem"] and "received" in l["problem"] else "P6", "ESCALATE"))
        if not findings:
            total = _num(invoice.get("total")) or 0
            findings.append(("P8", "PENDING_HUMAN_APPROVAL") if total >= self.policy["approval_limit"] else ("P9", "APPROVE"))
        decision = min((d for _, d in findings), key=SEVERITY.index)
        return {"decision": decision, "rules": sorted({r for r, _ in findings})}
