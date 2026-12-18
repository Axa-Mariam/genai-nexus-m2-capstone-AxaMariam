"""Score a capstone results file against a question file (see CONTRACT.md).

Usage: python score.py <questions.json> <results.json>
This file ships in the data pack unchanged, so fellows score themselves the way we do.
"""
import json, re, sys


def normalise(text):
    text = str(text).lower()
    return re.sub(r"(?<=\d),(?=\d)", "", text)      # 1,250 -> 1250


def found(group, answer):
    return any(normalise(option) in normalise(answer) for option in group)


def source_ok(expected, cited):
    for e in expected:
        for c in cited or []:
            if str(c.get("doc", "")).strip().lower() == e["doc"].lower() and (e.get("page") is None or c.get("page") == e["page"]):
                return True
    return False


def score(questions, results):
    by_id = {r["id"]: r for r in results}
    rows = []
    for q in questions:
        r = by_id.get(q["id"], {"answer": "", "sources": [], "sql": None, "dont_know": False})
        row = {"id": q["id"], "kind": q["kind"], "correct": None, "source": None, "declined": None}
        if q["kind"] == "decline":
            row["declined"] = bool(r.get("dont_know"))
        else:
            row["correct"] = not r.get("dont_know") and all(found(g, r.get("answer", "")) for g in q["must_include"])
            if q["kind"] in ("document", "mixed"):
                row["source"] = source_ok(q["sources"], r.get("sources"))
        rows.append(row)

    def share(key):
        values = [row[key] for row in rows if row[key] is not None]
        return sum(values) / len(values) if values else 0.0

    # Saying "I don't know" to everything must not earn the decline points, so they are
    # multiplied by the share of answerable questions the system actually tried to answer.
    answerable = [q for q in questions if q["kind"] != "decline"]
    attempted = sum(not by_id.get(q["id"], {}).get("dont_know", False) for q in answerable) / len(answerable) if answerable else 1.0
    points = {"correct answers (30)": 30 * share("correct"), "right sources (10)": 10 * share("source"),
              "knows when to say no (10)": 10 * share("declined") * attempted}
    points["total (50)"] = sum(points.values())
    return rows, points


if __name__ == "__main__":
    questions = json.load(open(sys.argv[1], encoding="utf-8"))
    results = json.load(open(sys.argv[2], encoding="utf-8"))
    rows, points = score(questions, results)
    for row in rows:
        print(row)
    for name, value in points.items():
        print(f"{name}: {value:.1f}")
