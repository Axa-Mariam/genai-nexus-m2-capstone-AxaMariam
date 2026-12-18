"""Command-line interface for one NFIT Student Help Desk question."""

import argparse
import json

from helpdesk.pipeline import ask


def main() -> None:
    parser = argparse.ArgumentParser(description="NFIT Student Help Desk")
    parser.add_argument("question", nargs="+", help="Enter a student question")
    args = parser.parse_args()

    question = " ".join(args.question)
    try:
        result = ask(question)
    except Exception as error:
        parser.exit(1, f"ERROR: {error}\n")

    print("\nSTUDENT HELP DESK RESPONSE")
    print("=" * 45)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
