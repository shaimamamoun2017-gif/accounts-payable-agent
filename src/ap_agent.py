"""Accounts Payable agent: tool-calling loop with guardrails, saved progress and a fake model for tests."""
import json
import os
import time

from ap_tools import SEVERITY

TOOL_NAMES = ["validate_invoice", "find_vendor", "check_duplicate", "match_invoice_to_po",
              "request_human_approval", "submit_decision"]


class QuotaExhausted(Exception):
    """Raised when the daily request allowance is used up."""


# ---------------------------------------------------------------- tool declarations
_LINE = {"type": "object", "properties": {
    "description": {"type": "string"}, "quantity": {"type": "number"},
    "unit_price": {"type": "number"}, "line_total": {"type": "number"}},
    "required": ["description", "quantity", "unit_price"]}

_INVOICE = {"type": "object", "properties": {
    "invoice_number": {"type": "string"},
    "invoice_date": {"type": "string", "description": "YYYY-MM-DD"},
    "due_date": {"type": "string", "description": "YYYY-MM-DD"},
    "vendor_name": {"type": "string"}, "customer_name": {"type": "string"},
    "currency": {"type": "string", "description": "three-letter code, for example SAR"},
    "po_number": {"type": "string", "description": "purchase order number printed on the invoice"},
    "line_items": {"type": "array", "items": _LINE},
    "subtotal": {"type": "number"}, "vat_rate": {"type": "number", "description": "decimal, 15% = 0.15"},
    "vat_amount": {"type": "number"}, "total": {"type": "number"}},
    "required": ["vendor_name", "line_items"]}


def tool_declarations():
    return [
        {"name": "validate_invoice",
         "description": "Check the extracted invoice fields: required fields, dates, line totals, subtotal, VAT, total, currency.",
         "parameters": {"type": "object", "properties": {"invoice": _INVOICE}, "required": ["invoice"]}},
        {"name": "find_vendor",
         "description": "Look up the vendor by name. Returns whether it exists and whether it is active or blocked.",
         "parameters": {"type": "object", "properties": {"vendor_name": {"type": "string"}}, "required": ["vendor_name"]}},
        {"name": "check_duplicate",
         "description": "Check whether this vendor invoice number has already been paid.",
         "parameters": {"type": "object", "properties": {
             "vendor_name": {"type": "string"}, "invoice_number": {"type": "string"}},
             "required": ["vendor_name", "invoice_number"]}},
        {"name": "match_invoice_to_po",
         "description": "Compare the invoice lines with the purchase order and the goods received (price tolerance and quantities). Pass an empty po_number if the invoice has none.",
         "parameters": {"type": "object", "properties": {
             "po_number": {"type": "string"}, "vendor_name": {"type": "string"},
             "line_items": {"type": "array", "items": _LINE}},
             "required": ["po_number", "vendor_name", "line_items"]}},
        {"name": "request_human_approval",
         "description": "Ask a person to approve a payment that is at or above the approval limit.",
         "parameters": {"type": "object", "properties": {
             "invoice_number": {"type": "string"}, "vendor_name": {"type": "string"},
             "amount": {"type": "number"}, "reason": {"type": "string"}},
             "required": ["invoice_number", "vendor_name", "amount", "reason"]}},
        {"name": "submit_decision",
         "description": "Submit the final decision for this invoice. This ends the review.",
         "parameters": {"type": "object", "properties": {
             "decision": {"type": "string", "enum": SEVERITY},
             "reasons": {"type": "array", "items": {"type": "string"}}},
             "required": ["decision", "reasons"]}},
    ]


def system_instruction(company, policy):
    rules = "\n".join(policy["rules"])
    decisions = "\n".join(f"- {k}: {v}" for k, v in policy["decisions"].items())
    return f"""You are an accounts payable agent for {company['company']}. You review one supplier invoice at a time.

PROCESS
1. Read the invoice text and extract its fields exactly as printed. Do not correct or recalculate anything. Write dates as YYYY-MM-DD. Leave out any field that is missing.
2. In your FIRST turn, call these four tools together in the same turn: validate_invoice, find_vendor, check_duplicate, match_invoice_to_po. Pass an empty po_number if the invoice has none.
3. In your SECOND turn, apply the policy and call submit_decision. If the decision is PENDING_HUMAN_APPROVAL, call request_human_approval in the same turn.

POLICY RULES
{rules}
{policy['precedence']}

DECISIONS
{decisions}

Be strict: never approve when any tool reports a problem. Give short, specific reasons that name the rule."""


# ---------------------------------------------------------------- model adapters
class GeminiAdapter:
    """Keeps the conversation with the Gemini model and handles retries and quota errors."""

    def __init__(self, client, model, system_text):
        from google.genai import types
        self.types, self.client, self.model = types, client, model
        self.config = types.GenerateContentConfig(
            system_instruction=system_text,
            tools=[types.Tool(function_declarations=tool_declarations())])
        self.contents, self.calls = [], 0

    def start(self, text):
        t = self.types
        self.contents = [t.Content(role="user", parts=[t.Part(text=text)])]
        return self._generate()

    def send(self, results):
        t = self.types
        parts = [t.Part.from_function_response(name=n, response={"result": r}) for n, r in results]
        self.contents.append(t.Content(role="user", parts=parts))
        return self._generate()

    def _generate(self):
        delays = [10, 30, 90, 180]
        for attempt in range(len(delays) + 1):
            try:
                self.calls += 1
                response = self.client.models.generate_content(
                    model=self.model, contents=self.contents, config=self.config)
                break
            except Exception as e:
                msg = str(e)
                if ("RESOURCE_EXHAUSTED" in msg or "429" in msg) and ("PerDay" in msg or "per day" in msg):
                    raise QuotaExhausted(msg[:300])
                temporary = any(k in msg for k in ("429", "500", "502", "503", "504", "UNAVAILABLE", "overloaded"))
                if not temporary or attempt == len(delays):
                    raise
                time.sleep(delays[attempt])
        self.contents.append(response.candidates[0].content)  # keeps thought signatures intact
        calls = [(fc.name, dict(fc.args or {})) for fc in (response.function_calls or [])]
        return calls


class FakeAdapter:
    """Pretends to be the model, so the loop and the guardrails can be tested for free."""

    def __init__(self, invoice, mode="good", tools=None):
        self.invoice, self.mode, self.tools, self.calls, self.turn = invoice, mode, tools, 0, 0

    def start(self, text):
        self.calls += 1
        if self.mode == "quota":
            raise QuotaExhausted("fake daily quota")
        if self.mode == "lazy":
            return [("submit_decision", {"decision": "APPROVE", "reasons": ["looks fine"]})]
        inv = self.invoice
        return [("validate_invoice", {"invoice": inv}),
                ("find_vendor", {"vendor_name": inv["vendor_name"]}),
                ("check_duplicate", {"vendor_name": inv["vendor_name"], "invoice_number": inv["invoice_number"]}),
                ("match_invoice_to_po", {"po_number": inv.get("po_number") or "", "vendor_name": inv["vendor_name"],
                                         "line_items": inv["line_items"]})]

    def send(self, results):
        self.calls += 1
        if self.mode == "careless":
            return [("submit_decision", {"decision": "APPROVE", "reasons": ["all good"]})]
        decision = self.tools.policy_decision(self.invoice)["decision"]
        out = [("submit_decision", {"decision": decision, "reasons": ["fake model, rule-based"]})]
        if decision == "PENDING_HUMAN_APPROVAL":
            out.append(("request_human_approval", {"invoice_number": self.invoice["invoice_number"],
                        "vendor_name": self.invoice["vendor_name"], "amount": self.invoice["total"],
                        "reason": "above approval limit"}))
        return out


# ---------------------------------------------------------------- the agent loop
def dispatch(tools, name, args):
    try:
        if name == "validate_invoice":
            return tools.validate_invoice(args.get("invoice") or {})
        if name == "find_vendor":
            return tools.find_vendor(args.get("vendor_name", ""))
        if name == "check_duplicate":
            return tools.check_duplicate(args.get("vendor_name", ""), args.get("invoice_number"))
        if name == "match_invoice_to_po":
            return tools.match_invoice_to_po(args.get("po_number") or "", args.get("vendor_name", ""),
                                             args.get("line_items") or [])
        if name == "request_human_approval":
            return tools.request_human_approval(args.get("invoice_number"), args.get("vendor_name"),
                                                args.get("amount"), args.get("reason", ""))
        return {"error": f"unknown tool {name}"}
    except Exception as e:  # a failing tool must not crash the agent
        return {"error": f"{type(e).__name__}: {e}"}


def enforce(tools, model_decision, extracted, approval_requested):
    """Code-level safety: the final decision is never more lenient than the rule engine."""
    notes = []
    if extracted is None:
        return "ESCALATE", ["model never validated the invoice, escalated by the guardrail"]
    rule = tools.policy_decision(extracted)["decision"]
    if model_decision not in SEVERITY:
        notes.append(f"invalid model decision {model_decision!r}")
        model_decision = "ESCALATE"
    final = min(model_decision, rule, key=SEVERITY.index)
    if final != model_decision:
        notes.append(f"guardrail changed {model_decision} to {final} (rule engine says {rule})")
    if final == "PENDING_HUMAN_APPROVAL" and not approval_requested:
        tools.request_human_approval(extracted.get("invoice_number"), extracted.get("vendor_name"),
                                     extracted.get("total"), "above approval limit (requested by guardrail)")
        notes.append("guardrail requested human approval")
    return final, notes


def run_invoice(tools, adapter, inv_id, text, max_steps=4):
    trace, extracted, model_decision, reasons, approval = [], None, None, [], False
    calls = adapter.start(f"Review this invoice (id {inv_id}):\n\n{text}")
    for step in range(1, max_steps + 1):
        if not calls:
            break
        results, finished = [], False
        for name, args in calls:
            if name == "submit_decision":
                model_decision, reasons, finished = args.get("decision"), args.get("reasons", []), True
                trace.append({"step": step, "tool": name, "args": args})
                continue
            if name == "validate_invoice" and extracted is None:
                extracted = args.get("invoice")
            if name == "request_human_approval":
                approval = True
            result = dispatch(tools, name, args)
            trace.append({"step": step, "tool": name, "args": args, "result": result})
            results.append((name, result))
        if finished:
            break
        calls = adapter.send(results)
    if model_decision is None:
        final, notes = "ESCALATE", ["no decision submitted, escalated by the guardrail"]
    else:
        final, notes = enforce(tools, model_decision, extracted, approval)
    return {"id": inv_id, "model_decision": model_decision, "final_decision": final, "reasons": reasons,
            "guardrail_notes": notes, "model_calls": adapter.calls, "extracted": extracted, "trace": trace}


def run_all(tools, invoices, adapter_factory, results_path="ap_results.json", pause=2):
    """Processes every invoice that has no saved result yet; stops cleanly if the quota runs out."""
    results = json.load(open(results_path)) if os.path.exists(results_path) else {}
    for inv in invoices:
        if inv["id"] in results:
            continue
        try:
            results[inv["id"]] = run_invoice(tools, adapter_factory(inv["id"]), inv["id"], inv["text"])
        except QuotaExhausted as e:
            print(f"Daily limit reached after {len(results)} invoices. Progress is saved; run again later.")
            break
        except Exception as e:
            print(f"Stopped on {inv['id']}: {type(e).__name__}: {str(e)[:200]}")
            break
        json.dump(results, open(results_path, "w"), indent=1)
        time.sleep(pause)
    return results
