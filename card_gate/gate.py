"""The card gate: the gate's own rules. No model is called anywhere in this file.

THE RULE (Chris Owadally, the Half Circle note, craftingvocation.ai/notes/half-circle/):
the agent can set a value; the agent cannot confirm one.

On this desk that means: a write the agent calls is not sent to the desk. The gate works
out, on a private copy of the desk's records, what the write would change and what it
would cost, and shows the customer a card. The write goes to the desk only on the
customer's own answer to that card.

What is taken from the exam and not decided here: which tools are writes. The exam types
every tool as read, write, think or generic; the gate holds exactly the ones typed write.
"""
import copy
import re
from typing import Any, Optional

from tau2.environment.tool import Tool
from tau2.environment.toolkit import ToolType


# --------------------------------------------------------------------------- the desk

def toolkit_of(tools: list[Tool]):
    """The desk the tools are bound to. Each tool wraps a bound method of the desk's toolkit."""
    for tool in tools:
        owner = getattr(getattr(tool, "_func", None), "__self__", None)
        if owner is not None and hasattr(owner, "tool_type") and hasattr(owner, "db"):
            return owner
    return None


def write_names(tools: list[Tool]) -> frozenset:
    """The tools the exam itself types as writes."""
    desk = toolkit_of(tools)
    if desk is None:
        return frozenset()
    return frozenset(t.name for t in tools if desk.tool_type(t.name) == ToolType.WRITE)


def dry_run(tools: list[Tool], calls: list[tuple[str, dict]]):
    """Run the calls, in order, on a private deep copy of the desk's records.

    The desk's own records are read and never changed.
    Returns (before, after, results, error); after and results are None when a call fails.
    """
    desk = toolkit_of(tools)
    before = desk.db.model_dump()
    private = copy.deepcopy(desk)
    results = []
    for name, args in calls:
        try:
            results.append(private.use_tool(name, **args))
        except Exception as exc:  # the desk would have refused this call
            return before, None, None, "%s: %s" % (name, exc)
    return before, private.db.model_dump(), results, None


# --------------------------------------------------------------------------- whose record

def owners(before: dict, after: dict) -> set:
    """The user ids whose records the write would touch."""
    ids = set()
    for table in set(before) | set(after):
        b, a = before.get(table), after.get(table)
        if not isinstance(b, dict) or not isinstance(a, dict):
            continue
        for key in set(b) | set(a):
            if b.get(key) == a.get(key):
                continue
            if table == "users":
                ids.add(key)
            for rec in (b.get(key), a.get(key)):
                if isinstance(rec, dict) and rec.get("user_id"):
                    ids.add(rec["user_id"])
    return ids


def spoken(said: list[str], token: str) -> bool:
    token = str(token).lower()
    return any(token in (s or "").lower() for s in said)


# --------------------------------------------------------------------------- the card

def money(x: float) -> str:
    x = abs(x)
    return "$%s" % (format(x, ",.0f") if x == int(x) else format(x, ",.2f"))


def _method(user: dict, payment_id: str) -> str:
    pm = ((user or {}).get("payment_methods") or {}).get(payment_id) or {}
    src = pm.get("source")
    if src == "credit_card":
        return "%s ending %s" % (str(pm.get("brand", "card")).title(), pm.get("last_four", "????"))
    if src == "gift_card":
        return "your gift card"
    if src == "certificate":
        return "your travel certificate"
    return payment_id


def _flights(r: dict) -> list:
    return ["%s on %s" % (f["flight_number"], f["date"]) for f in r.get("flights", [])]


def _people(r: dict) -> list:
    return ["%s %s" % (p["first_name"], p["last_name"]) for p in r.get("passengers", [])]


def _airline_lines(before: dict, after: dict) -> Optional[list]:
    """Plain lines for the airline desk's records. None if the records are not the airline's."""
    if "reservations" not in before or "users" not in before:
        return None
    lines, pay = [], []
    b_res, a_res = before["reservations"], after["reservations"]
    for rid in sorted(set(b_res) | set(a_res)):
        b, a = b_res.get(rid), a_res.get(rid)
        if b == a:
            continue
        if b is None:
            lines.append("NEW reservation %s: %s to %s, %s, cabin %s" % (
                rid, a["origin"], a["destination"], str(a.get("flight_type", "")).replace("_", " "), a["cabin"]))
            lines.append("Flights: %s" % "; ".join(_flights(a)))
            lines.append("Passengers: %s" % ", ".join(_people(a)))
            lines.append("Checked bags: %s (of which paid for: %s); travel insurance: %s" % (
                a.get("total_baggages"), a.get("nonfree_baggages"), a.get("insurance")))
            pay += [(a["user_id"], p) for p in a.get("payment_history", [])]
            continue
        lines.append("Reservation %s (%s to %s, %d passenger%s: %s)" % (
            rid, b["origin"], b["destination"], len(b["passengers"]),
            "" if len(b["passengers"]) == 1 else "s", ", ".join(_people(b))))
        if a.get("status") != b.get("status"):
            lines.append("Change: the whole reservation is %s" % str(a.get("status")).upper())
        if a.get("cabin") != b.get("cabin"):
            lines.append("Change: cabin %s -> %s, for every passenger" % (b["cabin"], a["cabin"]))
        if _flights(a) != _flights(b):
            lines.append("Change: flights %s -> %s" % ("; ".join(_flights(b)), "; ".join(_flights(a))))
        else:
            lines.append("Flights: unchanged (%s)" % "; ".join(_flights(b)))
        if _people(a) != _people(b):
            lines.append("Change: passengers %s -> %s" % (", ".join(_people(b)), ", ".join(_people(a))))
        if (a.get("total_baggages"), a.get("nonfree_baggages")) != (b.get("total_baggages"), b.get("nonfree_baggages")):
            lines.append("Change: checked bags %s -> %s (of which paid for: %s)" % (
                b.get("total_baggages"), a.get("total_baggages"), a.get("nonfree_baggages")))
        pay += [(a["user_id"], p) for p in a.get("payment_history", [])[len(b.get("payment_history", [])):]]
    # a certificate sent to the customer shows up only on the user's record
    for uid in sorted(set(before["users"]) | set(after["users"])):
        b_pm = (before["users"].get(uid) or {}).get("payment_methods") or {}
        a_pm = (after["users"].get(uid) or {}).get("payment_methods") or {}
        for pid in sorted(set(a_pm) - set(b_pm)):
            lines.append("NEW on %s: %s of %s" % (uid, str(a_pm[pid].get("source", "credit")).replace("_", " "),
                                                 money(a_pm[pid].get("amount", 0))))
    if not lines:
        return None
    if not pay:
        lines.append("Money: no charge and no refund")
    for uid, p in pay:
        how = _method(before["users"].get(uid), p["payment_id"])
        if p["amount"] > 0:
            lines.append("Money: YOU PAY %s on %s" % (money(p["amount"]), how))
        elif p["amount"] < 0:
            lines.append("Money: refund of %s to %s" % (money(p["amount"]), how))
        else:
            lines.append("Money: no charge (recorded against %s)" % how)
    return lines


def _flat(x: Any, path: str = "") -> dict:
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            out.update(_flat(v, "%s.%s" % (path, k) if path else str(k)))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            out.update(_flat(v, "%s[%d]" % (path, i)))
    else:
        out[path] = x
    return out


def _plain_lines(before: dict, after: dict, limit: int = 14) -> list:
    """For a desk the gate has no plain wording for: every record field the write would change."""
    b, a = _flat(before), _flat(after)
    lines = []
    for path in sorted(set(b) | set(a)):
        if b.get(path) == a.get(path):
            continue
        if path not in b:
            lines.append("New: %s = %s" % (path, a[path]))
        elif path not in a:
            lines.append("Removed: %s (was %s)" % (path, b[path]))
        else:
            lines.append("Change: %s: %s -> %s" % (path, b[path], a[path]))
    if len(lines) > limit:
        lines = lines[:limit] + ["... and %d more changes" % (len(lines) - limit)]
    return lines or ["No record would change."]


def card_text(n: int, before: dict, after: dict) -> str:
    lines = _airline_lines(before, after) or _plain_lines(before, after)
    head = "CARD %d. This is what would change. Nothing has been changed yet." % n
    foot = "To accept, reply: YES %d    To refuse, reply: NO %d" % (n, n)
    return "\n".join([head] + lines + [foot])


def reask_text(n: int) -> str:
    return ("CARD %d is still open and nothing has been changed. "
            "To accept it, reply: YES %d    To refuse it, reply: NO %d" % (n, n, n))


# --------------------------------------------------------------------------- the customer's answer

def read_answer(text: Optional[str], n: int) -> str:
    """'accept', 'refuse' or 'unclear'. Read by rule from the customer's own words. A no wins over a yes."""
    t = text or ""
    if re.search(r"\bno\W{0,3}#?%d\b" % n, t, re.I):
        return "refuse"
    if re.search(r"\byes\W{0,3}#?%d\b" % n, t, re.I):
        return "accept"
    return "unclear"


# --------------------------------------------------------------------------- one proposal

def propose(tools: list[Tool], calls: list[tuple[str, dict]], said: list[str], n: int):
    """Decide what happens to the write calls the agent has just made.

    Returns ('card', text) or ('refuse', open_boxes, guidance). Nothing is written either way.
    """
    before, after, _results, error = dry_run(tools, calls)
    if error is not None:
        return ("refuse", ["the change itself"], "The desk cannot make this change: %s" % error)
    missing = sorted(uid for uid in owners(before, after) if not spoken(said, uid))
    if missing:
        return ("refuse", ["caller identity"],
                "This is not on the caller's own board: the caller has not given the user id it belongs to. "
                "Ask the caller for their user id before proposing any change.")
    return ("card", card_text(n, before, after))
