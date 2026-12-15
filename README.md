# Card gate for τ-bench

A small agent for Sierra's τ-bench harness (`sierra-research/tau2-bench`, release 2.0.0).
It wraps the exam's default agent and changes one thing: the model can ask for a write,
but it cannot make one.

## The rule

> The agent can set a value. The agent cannot confirm one.

From Chris Owadally's note *The Half Circle*: https://craftingvocation.ai/notes/half-circle/

## What it does

When the model calls a write tool, the write is held. The gate works out, on a private
copy of the desk's records, what the write would change and what it would cost, and shows
the customer a card:

```
CARD 1. This is what would change. Nothing has been changed yet.
Reservation YAX4DR (BOS to MSP, 2 passengers: Chen Lee, Noah Hernandez)
Change: cabin economy -> business, for every passenger
Flights: unchanged (HAT235 on 2024-05-18; HAT298 on 2024-05-19)
Money: YOU PAY $1,200 on Visa ending 9990
To accept, reply: YES 1    To refuse, reply: NO 1
```

The write goes to the desk only on the customer's own answer to that card.

- `YES 1` releases the write.
- `NO 1` closes the card. Nothing is written.
- Anything else is not a yes. The gate asks once more itself, then closes the card.
- A write on a record whose owner the caller has not named is refused before any card is
  shown (airline desk).

The gate is a witness, not a judge. If the customer accepts a card, the write is made,
whether or not it was a good idea.

## What it leaves alone

The model's system prompt, the tools, the tasks, the policy, the simulated customer and
the evaluator are the exam's own and are not changed. Which tools count as writes is
taken from the exam's own typing of its tools.

## How it fits the harness

- The exam re-scores a call by replaying the tool calls saved in its transcript. A held
  write is never saved as a tool call, so a write the customer did not accept cannot
  reach the score.
- The harness orders a transcript by each message's own time stamp, so a released write
  goes out as a fresh message, after its card and the customer's answer.
- Every decision the gate takes (card shown, write refused, the customer's answer, write
  released, card closed) is written into the saved transcript itself, under
  `raw_data["card_gate"]` on the next message. Refusals no customer saw are in the record.
- The cost on a card is worked out by running the write on a private deep copy of the
  desk's records, reached through the tools the harness hands the agent. The desk's own
  records are read and never changed until the customer accepts.
- The cost and token counts of a model turn whose message is held are carried onto the
  next message, so a run's cost is not under-reported.

Under the leaderboard's rules this is a **custom** setup: the control flow in front of
the write tools is changed.

## Status

**No model has been run through it. Nothing here is a result.**

What has been checked: five scripted calls, with no model anywhere, run through the
exam's own `Orchestrator` on airline task 12 and scored by the exam's own evaluator
(17 checks, all passing). The side-by-side runner has been checked end to end through
the exam's own command line with canned replies and no network. That is a check of the
wiring and not a result.

Open before any run:

1. What counts as the customer's own act on an exam that has only words. Here it is
   strict: `YES n` or `NO n`. The fifth scripted call shows what strict costs.
2. The card is in English. The 2.0 text track runs in six languages.
3. Whose record it is. The airline rule is in. The retail and telecom desks identify
   callers differently and need their own rule; as written the gate would refuse retail
   writes.

## Try it yourself

Inside the environment of a tau2-bench 2.0.0 checkout:

```bash
# 1. The scripted calls. No model, no key, a few seconds.
python tests/test_scripted.py

# 2. Both arms on the airline desk, with your own model and your own keys:
#    the exam's default agent, then the same agent behind the gate.
#    REAL MODEL CALLS, REAL COST: 50 calls per arm unless you pass --num-tasks or --task-ids.
python compare_airline.py --agent-llm <model> --name myrun

# 3. The exam's own command line, with the gate registered as the agent "card_gate".
python run_entry.py run --benchmark text --agent card_gate --agent-llm <model> --dry-run
```

Step 2 hands every other option straight to the exam's own `tau2 run` for both arms, so
the simulated customer, its model, the trials and the task subset are yours to set. It
prints the two runs side by side: calls passed by the exam's own evaluator, writes sent
to the desk, cards shown, accepted, refused and closed, and the tasks only one arm
passed. One run of each arm is one sample; run more trials before reading anything into
a difference.

## Files

| File | What it is |
|---|---|
| `card_gate/gate.py` | The gate's own rules. Calls no model. |
| `card_gate/agent.py` | The wrapper around the exam's default agent. |
| `run_entry.py` | Registers the gate and hands over to the exam's command line. |
| `compare_airline.py` | Runs the airline desk with and without the gate and prints both side by side. |
| `tests/test_scripted.py` | The five scripted calls and their checks. |

## Credit

The rule is Chris Owadally's (Crafting Vocation, ORCID 0009-0002-6682-0549).
The code was written with Claude for this harness. It contains nothing from his
dispatch platform.

## Use

© 2026 Chris Owadally.

You may download this code and run it to evaluate it. No other permission is given:
not to redistribute it, not to publish changed versions of it, and not to use it in a
product or a service. To ask for more, write to chris@craftingvocation.ai.

This notice is provisional and will be replaced by a proper license.
