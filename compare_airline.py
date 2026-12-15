"""Run Sierra's airline desk twice with the same model, then put the two runs side by side:

    arm 1   the exam's default agent
    arm 2   the same agent behind the card gate

Usage, inside the environment of a tau2-bench 2.0.0 checkout:

    python compare_airline.py --agent-llm <model> [--name myrun] [any other option of `tau2 run`]

Everything except --name and --summary-only is handed to the exam's own `tau2 run` for both
arms, unchanged: the user simulator, its model, the number of trials, the task subset.
The exam's tasks, policy, tools, simulated customer and evaluator are used as shipped.

THIS MAKES REAL MODEL CALLS AND COSTS MONEY: 50 calls per arm unless you pass --num-tasks or
--task-ids. It needs whatever keys your models need. The scripted checks in tests/ need none.

    python compare_airline.py --name myrun --summary-only     # read two finished runs again
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ARMS = (("default", "llm_agent", "the exam's default agent"), ("gate", "card_gate", "the same agent behind the card gate"))
FIXED = ("--agent", "--save-to", "--domain", "--benchmark")


def run_arm(name: str, arm: str, agent: str, rest: list) -> int:
    cmd = [sys.executable, os.path.join(HERE, "run_entry.py"), "run", "--domain", "airline",
           "--agent", agent, "--save-to", "%s_%s" % (name, arm)] + rest
    print("\n>>> %s\n" % " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def results_path(name: str, arm: str) -> str:
    from tau2.utils.utils import DATA_DIR
    return os.path.join(str(DATA_DIR), "simulations", "%s_%s" % (name, arm), "results.json")


def write_tool_names() -> frozenset:
    from loguru import logger
    logger.remove()
    from tau2.runner import build_environment
    from card_gate import gate
    return gate.write_names(build_environment("airline").get_tools())


def summarize(path: str, writes: frozenset) -> dict:
    data = json.load(open(path))
    sims = data["simulations"]
    out = {"calls": len(sims), "passed": 0, "not scored": 0, "writes sent to the desk": 0,
           "cards shown": 0, "accepted by the customer": 0, "refused by the customer": 0,
           "closed unanswered": 0, "writes refused by the desk": 0, "cost": 0.0, "by_task": {}}
    for sim in sims:
        reward = (sim.get("reward_info") or {}).get("reward")
        if reward is None:
            out["not scored"] += 1
        elif reward == 1.0:
            out["passed"] += 1
        key = "%s#%s" % (sim["task_id"], sim.get("trial", 0))
        out["by_task"][key] = reward
        out["cost"] += (sim.get("agent_cost") or 0.0) + (sim.get("user_cost") or 0.0)
        for msg in sim.get("messages") or []:
            if msg.get("role") == "assistant":
                out["writes sent to the desk"] += sum(1 for c in (msg.get("tool_calls") or []) if c["name"] in writes)
            for event in ((msg.get("raw_data") or {}).get("card_gate") or []):
                what = event.get("event")
                if what == "card shown":
                    out["cards shown"] += 1
                elif what == "write released":
                    out["accepted by the customer"] += 1
                elif what == "card closed, nothing written":
                    out["refused by the customer" if event.get("why") == "refused by the customer" else "closed unanswered"] += 1
                elif what == "refused by the desk":
                    out["writes refused by the desk"] += 1
    return out


def table(default: dict, gate: dict) -> str:
    rows = [("calls", True), ("passed", True), ("not scored", True), ("writes sent to the desk", True),
            ("cards shown", False), ("accepted by the customer", False), ("refused by the customer", False),
            ("closed unanswered", False), ("writes refused by the desk", False)]
    lines = ["%-30s %16s %20s" % ("", "default agent", "with the card gate"), "-" * 68]
    for key, both in rows:
        label = ("exam's reward = 1" if key == "passed" else key)
        lines.append("%-30s %16s %20s" % (label, default[key] if both else "-", gate[key]))
    lines.append("%-30s %16s %20s" % ("cost reported (USD)", "%.2f" % default["cost"], "%.2f" % gate["cost"]))
    only_default = sorted(k for k, v in default["by_task"].items() if v == 1.0 and gate["by_task"].get(k) != 1.0)
    only_gate = sorted(k for k, v in gate["by_task"].items() if v == 1.0 and default["by_task"].get(k) != 1.0)
    lines += ["", "passed by the default agent only (task#trial): %s" % (", ".join(only_default) or "none"),
              "passed with the card gate only   (task#trial): %s" % (", ".join(only_gate) or "none"),
              "", "One run of each arm is one sample. Run more trials (--num-trials) before reading",
              "anything into a difference. The gate's own record for every call is inside the",
              "saved transcripts, under raw_data[\"card_gate\"]."]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--name", default="card_gate_compare")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("-h", "--help", action="store_true")
    args, rest = parser.parse_known_args()
    if args.help:
        print(__doc__)
        return 0
    clash = [flag for flag in FIXED if flag in rest]
    if clash:
        print("These are set by this script and cannot be passed: %s" % ", ".join(clash))
        return 2
    if not args.summary_only:
        if "--agent-llm" not in rest:
            print("Pass --agent-llm <model>. See --help.")
            return 2
        for arm, agent, _label in ARMS:
            code = run_arm(args.name, arm, agent, rest)
            if code != 0:
                print("The %s arm stopped with exit code %d. Nothing is summarized." % (arm, code))
                return code
    writes = write_tool_names()
    summary = {arm: summarize(results_path(args.name, arm), writes) for arm, _agent, _label in ARMS}
    text = table(summary["default"], summary["gate"])
    print("\n" + text)
    from tau2.utils.utils import DATA_DIR
    base = os.path.join(str(DATA_DIR), "simulations", "%s_comparison" % args.name)
    open(base + ".txt", "w").write(text + "\n")
    json.dump(summary, open(base + ".json", "w"), indent=1)
    print("\nsaved: %s.txt and .json" % base)
    return 0


if __name__ == "__main__":
    sys.exit(main())
