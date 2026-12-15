"""Launch Sierra's own command line with the card gate registered as an agent named card_gate.

    python run_entry.py run --benchmark text --agent card_gate --agent-llm <model> --save-to <name>

Everything after the script's name goes to the exam's command line unchanged.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import card_gate  # noqa: E402

card_gate.register("card_gate")

from tau2.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
