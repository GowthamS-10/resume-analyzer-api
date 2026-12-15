"""Run python evaluate_task16.py to compare two passes of each local prompt."""
import argparse
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from fastapi.testclient import TestClient

import Task16 as api

ROOT = Path(__file__).resolve().parent
GOLD = json.loads((ROOT / "Task16-golden.json").read_text(encoding="utf-8-sig"))
JOB = "Data Analyst. Required skills: SQL, Python, Excel, Tableau, reporting"


def normalized(values):
    return {" ".join(value.casefold().split()) for value in values}


def metrics(records, field):
    counts = []
    for row in records:
        expected = normalized(row["expected_skills"])
        predicted = normalized(row[field])
        counts.append((len(expected & predicted), len(predicted - expected),
                       len(expected - predicted), expected == predicted))
    tp, fp, fn, exact = map(sum, zip(*counts))
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / max(1, tp + fp),
                recall=tp / max(1, tp + fn), exact=exact, accuracy=exact / len(records))


def evaluate(version, prompt):
    passes = []
    original = api.local_extract
    raw = []

    def measured(source):
        result = original(source)
        raw.append(result[0].skills)
        return result

    with patch.object(api, "SYSTEM", prompt), patch.object(api, "PROVIDER", "local"),             patch.object(api, "local_extract", measured), TestClient(api.app) as client:
        for number in (1, 2):
            rows = []
            for item in GOLD:
                raw.clear()
                response = client.post("/analyze", json={"resume_text": item["resume_text"],
                                                        "job_description": JOB})
                response.raise_for_status()
                output = response.json()
                row = dict(file=item["file"], expected_skills=item["expected_skills"],
                           raw_skills=raw[-1], skills=output["skills"], score=output["score"])
                rows.append(row)
                print(version, number, row["file"], row["raw_skills"], row["skills"], flush=True)
            passes.append(dict(rows=rows, raw=metrics(rows, "raw_skills"), api=metrics(rows, "skills")))
    delta = mean(abs(a["score"] - b["score"]) for a, b in zip(passes[0]["rows"], passes[1]["rows"]))
    report = dict(prompt=prompt, job=JOB, temperature=0, runs=passes, mean_absolute_score_difference=delta)
    (ROOT / f"Task16-{version}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(version, passes[0]["raw"], passes[0]["api"], delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version", nargs="?", choices=["before", "after", "both"], default="both")
    args = parser.parse_args()
    if args.version in ("before", "both"):
        evaluate("before", getattr(api, "BASELINE", api.SYSTEM))
    if args.version in ("after", "both"):
        evaluate("after", api.SYSTEM)
