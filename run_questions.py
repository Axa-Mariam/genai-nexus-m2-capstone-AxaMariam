
"""Run NFIT evaluation questions and save results after every question."""

import argparse
import json
import time
from pathlib import Path
from typing import Any

from helpdesk.pipeline import ask


def load_questions(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Questions file not found: {path}")

    with path.open("r", encoding="utf-8-sig") as file:
        questions = json.load(file)

    if not isinstance(questions, list):
        raise ValueError("Questions file must contain a JSON list.")

    seen_ids = set()

    for index, item in enumerate(questions, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Question {index} must be a JSON object.")

        question_id = item.get("id")
        question = item.get("question")

        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError(
                f"Question {index} must contain a non-empty string 'id'."
            )

        if question_id in seen_ids:
            raise ValueError(f"Duplicate question ID: {question_id}")

        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                f"Question {question_id} must contain a non-empty question."
            )

        seen_ids.add(question_id)

    return questions


def save_results(results_path: Path, results: list[dict[str, Any]]) -> None:
    """Safely save the results collected so far."""
    temporary_path = results_path.with_suffix(results_path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)
        file.flush()

    temporary_path.replace(results_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run NFIT Help Desk evaluation questions"
    )
    parser.add_argument("questions_file")
    parser.add_argument("results_file")
    args = parser.parse_args()

    questions_path = Path(args.questions_file)
    results_path = Path(args.results_file)

    questions = load_questions(questions_path)
    results = []

    results_path.parent.mkdir(parents=True, exist_ok=True)

    # Create an initial empty results file before processing.
    save_results(results_path, results)

    total_start = time.perf_counter()

    print(f"Total questions: {len(questions)}", flush=True)

    for index, item in enumerate(questions, start=1):
        question_id = item["id"]
        question = item["question"]

        print("\n" + "=" * 50, flush=True)
        print(f"Processing {index}/{len(questions)}: {question_id}", flush=True)
        print(f"Question: {question}", flush=True)

        question_start = time.perf_counter()

        try:
            answer_result = ask(question)

            if not isinstance(answer_result, dict):
                raise ValueError(
                    f"ask() returned an invalid result for {question_id}."
                )

            if not isinstance(answer_result.get("answer"), str):
                raise ValueError(
                    f"Invalid answer returned for {question_id}."
                )

            if not isinstance(answer_result.get("sources"), list):
                raise ValueError(
                    f"Invalid sources returned for {question_id}."
                )

            if not isinstance(answer_result.get("dont_know"), bool):
                raise ValueError(
                    f"Invalid dont_know value for {question_id}."
                )

            results.append({
                "id": question_id,
                "question": question,
                "answer": answer_result["answer"],
                "sources": answer_result["sources"],
                "dont_know": answer_result["dont_know"]
            })

            # Save immediately after each successful question.
            save_results(results_path, results)

            elapsed = time.perf_counter() - question_start

            print(f"Completed: {question_id}", flush=True)
            print(f"Time taken: {elapsed:.1f} seconds", flush=True)
            print(
                f"Progress saved: {len(results)}/{len(questions)}",
                flush=True
            )
            print(f"Results file: {results_path}", flush=True)

        except KeyboardInterrupt:
            print("\nEvaluation interrupted by user.", flush=True)
            print(
                f"Completed results are saved in: {results_path}",
                flush=True
            )
            return

        except Exception as error:
            print(
                f"\nError while processing {question_id}: {error}",
                flush=True
            )
            print(
                f"Previously completed results are saved in: {results_path}",
                flush=True
            )
            raise

    total_elapsed = time.perf_counter() - total_start

    print("\n" + "=" * 50)
    print("EVALUATION QUESTIONS COMPLETED")
    print("=" * 50)
    print(f"Total questions: {len(results)}")
    print(f"Total time: {total_elapsed:.1f} seconds")
    print(f"Results saved to: {results_path}")


if __name__ == "__main__":
    main()
