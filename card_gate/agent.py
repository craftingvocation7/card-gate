"""The card gate as an agent for Sierra's tau-bench harness (release 2.0.0).

It wraps the exam's default agent (LLMAgent) and changes one thing: a write the model calls
is held, the customer is shown a card, and the write is sent to the desk only on the
customer's own answer to that card. The model, its system prompt and its tools are the
exam's own and are not changed.

What the exam sees and scores (the transcript):
    the card           -> an assistant message, text only
    the customer's answer
    the write          -> an assistant tool call, only after the customer accepted
A held write never appears in the transcript as a tool call. The exam re-scores a call by
replaying the tool calls saved in its transcript, so a write the customer did not accept
cannot reach the score.

What the model sees (its own history): its tool call, then either the desk's real result
(accepted) or a note that the write was held (refused, unclear, or not on the caller's
board), then the customer's own words.

The receipts: every decision the gate takes (card shown, write refused by the desk, the
customer's answer, write released, card closed) is an entry in the gate's ledger, and each
entry rides out on the next message the gate hands to the harness, under raw_data
["card_gate"]. So the saved transcript carries the gate's whole record, including the
refusals that never reached the customer.
"""
from typing import Callable, Optional

from tau2.agent.base_agent import ValidAgentInputMessage
from tau2.agent.llm_agent import LLMAgent, LLMAgentState
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from tau2.utils.llm_utils import generate

from . import gate

MAX_HELD_IN_A_ROW = 3  # times in one turn the gate will hand a refused write back to the model


class GateState(LLMAgentState):
    """The default agent's state, plus what the gate has to remember between turns."""

    held: Optional[AssistantMessage] = None       # the write waiting on the customer's answer
    accepted_reply: Optional[UserMessage] = None  # the customer's accepting words, kept until the desk answers
    card_no: int = 0
    reasks: int = 0
    said: list[str] = []                          # everything the customer has said in this call
    ledger: list[dict] = []                       # every decision of the gate, in order
    reported: int = 0                             # how many ledger entries have gone out on a message
    carry_cost: float = 0.0                       # cost of model turns whose own message is not in the transcript
    carry_usage: Optional[dict] = None            # their token counts; both are put on the next message sent


class CardGateAgent(LLMAgent[GateState]):
    """The exam's default agent with the card gate in front of the write tools."""

    def __init__(self, *args, responder: Optional[Callable] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.writes = gate.write_names(self.tools)
        self._responder = responder  # for tests without a model; None means the real model

    # ------------------------------------------------------------------ state

    def get_init_state(self, message_history: Optional[list[Message]] = None) -> GateState:
        return GateState(
            system_messages=[SystemMessage(role="system", content=self.system_prompt)],
            messages=list(message_history or []),
        )

    # ------------------------------------------------------------------ one turn

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: GateState
    ) -> tuple[AssistantMessage, GateState]:
        if isinstance(message, UserMessage):
            state.said.append(message.content or "")
            if state.held is not None:
                return self._answer_to_card(message, state)
            return self._model_turn([message], state)

        # the desk's answer to tool calls
        results = message.tool_messages if isinstance(message, MultiToolMessage) else [message]
        if state.accepted_reply is not None:
            reply, state.accepted_reply = state.accepted_reply, None
            told = UserMessage(role="user", content=(
                "(The desk showed the customer card %d and the customer accepted it. "
                "The change above has been made.) The customer wrote: %s" % (state.card_no, reply.content or "")))
            return self._model_turn(list(results) + [told], state)
        return self._model_turn(list(results), state)

    # ------------------------------------------------------------------ the model

    def _ask_model(self, state: GateState) -> AssistantMessage:
        messages = state.system_messages + state.messages
        if self._responder is not None:
            return self._responder(messages)
        return generate(model=self.llm, tools=self.tools, messages=messages,
                        call_name="agent_response", **self.llm_args)

    def _model_turn(self, incoming: list, state: GateState) -> tuple[AssistantMessage, GateState]:
        state.messages.extend(incoming)
        for _ in range(MAX_HELD_IN_A_ROW + 1):
            answer = self._ask_model(state)
            state.messages.append(answer)
            calls = answer.tool_calls or []
            if not any(c.name in self.writes for c in calls):
                return self._send(answer, state)   # words, or look-ups: the gate has no part in these
            self._carry(answer, state)             # this answer itself will not be in the transcript
            n = state.card_no + 1
            names = [c.name for c in calls]
            verdict = gate.propose(self.tools, [(c.name, c.arguments) for c in calls], state.said, n)
            if verdict[0] == "card":
                state.held, state.card_no, state.reasks = answer, n, 0
                state.ledger.append({"event": "card shown", "card": n, "calls": names, "text": verdict[1]})
                return self._send(AssistantMessage(role="assistant", content=verdict[1]), state)
            _, open_boxes, guidance = verdict
            state.ledger.append({"event": "refused by the desk", "calls": names,
                                 "open_boxes": open_boxes, "guidance": guidance})
            note = ("HELD BY THE DESK. Nothing was written and nothing was sent to the customer. "
                    "Open: %s. %s" % (", ".join(open_boxes), guidance))
            state.messages.extend(self._held_results(answer, note))
        # the model keeps calling a write the desk keeps refusing
        sorry = AssistantMessage(role="assistant",
                                 content="I'm sorry, I can't make that change. Is there anything else I can help you with?")
        state.messages.append(sorry)
        state.ledger.append({"event": "gave up on a write the desk kept refusing"})
        return self._send(sorry, state)

    @staticmethod
    def _held_results(answer: AssistantMessage, note: str) -> list:
        return [ToolMessage(id=c.id, role="tool", content=note, requestor="assistant", error=True)
                for c in (answer.tool_calls or [])]

    # ------------------------------------------------------------------ the customer's answer

    def _answer_to_card(self, message: UserMessage, state: GateState) -> tuple[AssistantMessage, GateState]:
        n, held = state.card_no, state.held
        answer = gate.read_answer(message.content, n)
        state.ledger.append({"event": "the customer answered", "card": n, "read as": answer,
                             "words": message.content or ""})
        if answer == "accept":
            state.held, state.accepted_reply = None, message
            state.ledger.append({"event": "write released", "card": n, "calls": [c.name for c in held.tool_calls]})
            # Now, and only now, the write goes to the desk. It goes as a fresh message: the harness
            # orders its transcript by each message's own time stamp, and the held one is older than
            # the card and the customer's answer.
            return self._send(AssistantMessage(role="assistant", tool_calls=held.tool_calls), state)
        if answer == "unclear" and state.reasks < 1:
            state.reasks += 1
            state.ledger.append({"event": "asked again", "card": n})
            return self._send(AssistantMessage(role="assistant", content=gate.reask_text(n)), state)
        state.held, state.reasks = None, 0
        how = "refused it" if answer == "refuse" else "gave no clear answer to it"
        state.ledger.append({"event": "card closed, nothing written", "card": n,
                             "why": "refused by the customer" if answer == "refuse" else "left unanswered"})
        note = "HELD BY THE DESK. The customer was shown card %d and %s. Nothing was written." % (n, how)
        told = UserMessage(role="user", content=(
            "(The desk showed the customer card %d. The customer %s. Nothing has been changed.) "
            "The customer wrote: %s" % (n, how, message.content or "")))
        return self._model_turn(self._held_results(held, note) + [told], state)

    # ------------------------------------------------------------------ what goes to the harness

    @staticmethod
    def _carry(answer: AssistantMessage, state: GateState) -> None:
        state.carry_cost += answer.cost or 0.0
        if answer.usage:
            total = dict(state.carry_usage or {})
            for key, value in answer.usage.items():
                if isinstance(value, (int, float)):
                    total[key] = total.get(key, 0) + value
            state.carry_usage = total

    @staticmethod
    def _send(message: AssistantMessage, state: GateState) -> tuple[AssistantMessage, GateState]:
        """Everything the gate hands to the harness goes out here: carried cost and unreported receipts ride on it."""
        if state.carry_cost:
            message.cost = (message.cost or 0.0) + state.carry_cost
            state.carry_cost = 0.0
        if state.carry_usage:
            total = dict(message.usage or {})
            for key, value in state.carry_usage.items():
                total[key] = total.get(key, 0) + value
            message.usage, state.carry_usage = total, None
        if state.reported < len(state.ledger):
            raw = dict(message.raw_data or {})
            raw["card_gate"] = list(state.ledger[state.reported:])
            message.raw_data, state.reported = raw, len(state.ledger)
        return message, state


def create_card_gate_agent(tools, domain_policy, **kwargs):
    """Factory, in the shape the harness asks for: factory(tools, domain_policy, **kwargs)."""
    return CardGateAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
        additional_stop_tool_names=kwargs.get("additional_stop_tool_names", frozenset()),
    )


def register(name: str = "card_gate") -> None:
    from tau2.registry import registry
    registry.register_agent_factory(create_card_gate_agent, name)
