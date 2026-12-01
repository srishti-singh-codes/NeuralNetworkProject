"""Entry point for the first_token_eval stage (local runs). Usage: uv run python scripts/first_token_eval.py --config <yaml>"""
from fta.cli import main

if __name__ == "__main__":
    main("first_token_eval")
