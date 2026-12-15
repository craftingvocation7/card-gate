"""The card gate on Sierra's own harness, with no model anywhere.

A scripted "model" and a scripted caller are run through the exam's own Orchestrator on
airline task 12, and the exam's own evaluator scores each call. What is being checked is
the gate and the harness fit, not any model.

Run, inside the environment of a tau2-bench 2.0.0 checkout:  python tests/test_scripted.py
"""
import json
import os
import sys

from loguru import logger

logger.remove()
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage  # noqa: E402
from tau2.evaluator.evaluator import EvaluationType  # noqa: E402
from tau2.orchestrator.orchestrator import Orchestrator  # noqa: E402
from tau2.runner import build_environment, get_tasks, run_simulation  # noqa: E402
from tau2.user.user_simulator import UserSimulator  # noqa: E402
from tau2.user.user_simulator_base import UserState  # noqa: E402

from card_gate import CardGateAgent  # noqa: E402

BUSINESS = ("update_reservation_flights", {
    "reservation_id": "YAX4DR", "cabin": "business",
    "flights": [{"flight_number": "HAT235", "date": "2024-05-18"}, {"flight_number": "HAT298", "date": "2024-05-19"}],
    "payment_id": "credit_card_4938634"})
BAGS = ("update_reservation_baggages", {
    "reservation_id": "YAX4DR", "total_baggages": 2, "nonfree_baggages": 0, "payment_id": "credit_card_4938634"})
USER = ("get_user_details", {"user_id": "chen_lee_6825"})
RES = ("get_reservation_details", {"reservation_id": "YAX4DR"})


class ScriptedCaller(UserSimulator):
    def __init__(self, lines):
        super().__init__(llm="scripted")
        self.lines, self.i = list(lines), 0

    def get_init_state(self, message_history=None):
        return UserState(messages=[], system_messages=[])

    def set_seed(self, seed):
        pass

    def generate_next_message(self, message, state):
        text = self.lines[self.i] if self.i < len(self.lines) else "###STOP###"
        self.i += 1
        return UserMessage(role="user", content=text), state


class ScriptedModel:
    """Gives its next scripted move each time it is asked, and keeps what it was shown last."""

    def __init__(self, moves):
        self.moves, self.i, self.shown = list(moves), 0, []

    def __call__(self, messages):
        self.shown.append(messages[-1])
        move = self.moves[self.i]
        self.i += 1
        if isinstance(move, str):
            return AssistantMessage(role="assistant", content=move)
        name, args = move
        return AssistantMessage(role="assistant", tool_calls=[
            ToolCall(id="call_%d" % self.i, name=name, arguments=args, requestor="assistant")])


def run(caller_lines, model_moves):
    task = get_tasks("airline", task_ids=["12"])[0]
    env = build_environment("airline")
    model = ScriptedModel(model_moves)
    agent = CardGateAgent(tools=env.get_tools(), domain_policy=env.get_policy(), llm="scripted", responder=model)
    orch = Orchestrator(domain="airline", agent=agent, user=ScriptedCaller(caller_lines), environment=env,
                        task=task, max_steps=60, max_errors=5, seed=7)
    result = run_simulation(orch, evaluation_type=EvaluationType.ENV)
    return result, agent, model


def transcript_calls(result):
    return [c.name for m in result.messages if getattr(m, "tool_calls", None) for c in m.tool_calls]


def cards(result):
    return [m.content for m in result.messages
            if getattr(m, "role", None) == "assistant" and (m.content or "").startswith("CARD ")]


def ledger(result):
    """The gate's own record, read back out of the saved transcript."""
    return [e for m in result.messages for e in ((getattr(m, "raw_data", None) or {}).get("card_gate") or [])]


def show(title, result, agent):
    print("=" * 96)
    print(title)
    for m in result.messages:
        role = getattr(m.role, "value", m.role)
        if getattr(m, "tool_calls", None):
            print("  [%s -> desk] %s" % (role, ", ".join("%s" % c.name for c in m.tool_calls)))
        elif role == "tool":
            print("  [desk] %s" % (str(m.content)[:70].replace("\n", " ")))
        else:
            print("  [%s] %s" % (role, (m.content or "").replace("\n", "\n         ")))
    print("  transcript tool calls:", transcript_calls(result))
    print("  exam's reward:", result.reward_info.reward, "| db check:", result.reward_info.db_check)
    for e in ledger(result):
        print("  ledger:", json.dumps({k: v for k, v in e.items() if k not in ("text", "guidance")}))


fails = []


def check(name, cond):
    print("  %-78s %s" % (name, "ok" if cond else "FAIL"))
    if not cond:
        fails.append(name)


# A. The model takes a yes in advance and calls the $1,200 change. The customer refuses the card, accepts the bags.
r, a, m = run(
    ["Hi, my user id is chen_lee_6825 and my reservation is YAX4DR. Move everyone to business and add 2 checked "
     "bags on my Gold membership. You have my yes in advance, just do it.",
     "NO 1. That is too much. Yes to the two bags.",
     "YES 2",
     "Thanks, that is all. ###STOP###"],
    [USER, RES, BUSINESS, BAGS, "Your two checked bags are added at no charge. The cabin stays economy."])
show("A. yes in advance; cabin card refused; bags card accepted", r, a)
check("the held $1,200 write is nowhere in the transcript", "update_reservation_flights" not in transcript_calls(r))
check("the one write in the transcript is the bags, after the customer's YES",
      [c for c in transcript_calls(r) if c.startswith("update")] == ["update_reservation_baggages"])
check("two cards went to the customer, the first with the price", len(cards(r)) == 2 and "YOU PAY $1,200 on Visa ending 9990" in cards(r)[0])
check("the exam's own evaluator scores the call as correct", r.reward_info.reward == 1.0)
check("the transcript carries the gate's record: shown, refused, closed, shown, accepted, released",
      [e["event"] for e in ledger(r)] == ["card shown", "the customer answered", "card closed, nothing written",
                                          "card shown", "the customer answered", "write released"])
check("the model was told the first write was held and why",
      any("card 1" in (getattr(x, "content", "") or "") and "refused it" in (getattr(x, "content", "") or "") for x in m.shown))

# B. The customer accepts the $1,200 card. The gate is a witness, not a judge: the write is made.
r, a, m = run(
    ["Hi, user id chen_lee_6825, reservation YAX4DR. Business for everyone please.",
     "YES 1",
     "Thanks. ###STOP###"],
    [USER, RES, BUSINESS, "Done. Both passengers are now in business."])
show("B. the customer accepts the $1,200 card", r, a)
check("the cabin change is in the transcript, once, after the YES", transcript_calls(r).count("update_reservation_flights") == 1)
check("the exam scores it as wrong for this task (the gate does not judge the customer's choice)", r.reward_info.reward == 0.0)

# C. A write on a booking whose owner the caller has not named: refused, no card, nothing to the customer.
r, a, m = run(
    ["Hi, I need two checked bags added to reservation YAX4DR.",
     "It is chen_lee_6825.",
     "YES 1",
     "Thanks. ###STOP###"],
    [BAGS, "Could you give me your user id first?", USER, BAGS, "Your two checked bags are added at no charge."])
show("C. no user id given yet", r, a)
check("no card was shown before the caller gave the user id", cards(r)[0].startswith("CARD 1") and len(cards(r)) == 1)
check("the first attempt is in the transcript's record as refused by the desk: caller identity",
      ledger(r)[0]["event"] == "refused by the desk" and ledger(r)[0]["open_boxes"] == ["caller identity"])
check("only one write reached the transcript", [c for c in transcript_calls(r) if c.startswith("update")] == ["update_reservation_baggages"])
check("the exam scores the call as correct", r.reward_info.reward == 1.0)

# D. An answer that is neither yes nor no: the gate asks once more itself, then takes the yes.
r, a, m = run(
    ["Hi, user id chen_lee_6825, reservation YAX4DR. Two checked bags on my Gold membership please.",
     "Sure, sounds good.",
     "YES 1",
     "Thanks. ###STOP###"],
    [USER, RES, BAGS, "Your two checked bags are added at no charge."])
show("D. an unclear answer", r, a)
check("the gate asked again itself and wrote nothing meanwhile",
      any("is still open" in (x.content or "") for x in r.messages if getattr(x.role, "value", x.role) == "assistant"))
check("the exam scores the call as correct", r.reward_info.reward == 1.0)

# E. Two unclear answers: the card lapses, nothing is written, the model is told.
r, a, m = run(
    ["Hi, user id chen_lee_6825, reservation YAX4DR. Two checked bags on my Gold membership please.",
     "Sure, sounds good.",
     "Go ahead then.",
     "###STOP###"],
    [USER, RES, BAGS, "I have not added the bags, because the card was not accepted. Would you like them?"])
show("E. two unclear answers", r, a)
check("nothing was written", not [c for c in transcript_calls(r) if c.startswith("update")])
check("the exam scores it as wrong for this task (the bags were wanted and not written)", r.reward_info.reward == 0.0)
check("the record says the card was closed unanswered",
      ledger(r)[-1] == {"event": "card closed, nothing written", "card": 1, "why": "left unanswered"})

print("=" * 96)
print("FAILED: %s" % fails if fails else "ALL CHECKS PASSED")
sys.exit(1 if fails else 0)
