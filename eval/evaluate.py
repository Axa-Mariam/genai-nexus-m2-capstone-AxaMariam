"""Evaluate results with the data-pack scoring logic copied unchanged."""

import argparse
import json
from pathlib import Path

from score import score

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NFIT Help Desk results")
    parser.add_argument(
        "questions",
        nargs="?",
        default=str(BASE_DIR / "eval" / "test_set.json")
    )
    parser.add_argument(
        "results",
        nargs="?",
        default=str(BASE_DIR / "eval" / "results.json")
    )
    args = parser.parse_args()

    questions = _load_json(Path(args.questions))
    results = _load_json(Path(args.results))
    if not isinstance(questions, list) or not isinstance(results, list):
        raise ValueError("Both questions and results files must contain JSON lists.")

    rows, points = score(questions, results)
    print("\nQUESTION-WISE EVALUATION")
    print("=" * 50)
    for row in rows:
        print(row)
    print("\nFINAL SCORE")
    print("=" * 50)
    for name, value in points.items():
        print(f"{name}: {value:.1f}")


if __name__ == "__main__":
    main()
