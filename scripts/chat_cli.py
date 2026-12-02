"""Chat with the bot in the terminal (no frontend needed). Shows the pipeline trace.

    python -m scripts.chat_cli
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.bot import WeatherBot  # noqa: E402

if __name__ == "__main__":
    bot = WeatherBot()
    context = {}
    print("WeatherGPT Lite. Type a question, or 'quit' to exit.\n")
    while True:
        try:
            q = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"quit", "exit"}:
            break
        out = bot.reply(q, context)
        context = out["context"]
        print("\nbot >", out["answer"])
        if out["source"]:
            print("      source:", out["source"])
        print("      trace:", json.dumps({k: v for k, v in out["trace"].items() if k != "input"}), "\n")
