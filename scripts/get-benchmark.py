#!/usr/bin/env python3
"""Fetches a public search benchmark from the BEIR collection, ready for the quality measurement.

    pip install pyarrow
    python scripts/get-benchmark.py scifact benchmarks/scifact
    dotnet run -c Release --project bench/Lodestone.Bench -- quality benchmarks/scifact

Each benchmark is a set of documents, a set of questions, and a list saying which documents
answer which question. Good ones to try: scifact, nfcorpus, fiqa.

Add --split train or --split dev for a benchmark's practice questions, which are the ones to use
when choosing a setting, so that the test questions are only ever used to measure.

Writes corpus.jsonl, queries.jsonl and answers.tsv into the folder. The data is downloaded,
never stored in this repository; each benchmark has its own licence, given on its page at
https://huggingface.co/datasets/BeIR.
"""
import io
import json
import sys
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

HOST = "https://huggingface.co/datasets/BeIR"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url) as response:
        return response.read()


def table(name: str, part: str):
    return pq.read_table(io.BytesIO(fetch(f"{HOST}/{name}/resolve/main/{part}/{part}-00000-of-00001.parquet")))


def main() -> None:
    args = sys.argv[1:]
    split = "test"
    if "--split" in args:
        at = args.index("--split")
        split = args[at + 1]
        del args[at : at + 2]
    if len(args) != 2:
        sys.exit("Usage: get-benchmark.py <name> <folder> [--split train|dev|test]")
    name, folder = args[0], Path(args[1])
    folder.mkdir(parents=True, exist_ok=True)

    answers = fetch(f"{HOST}/{name}-qrels/resolve/main/{split}.tsv").decode("utf-8")
    (folder / "answers.tsv").write_text(answers, encoding="utf-8")
    asked = {line.split("\t")[0] for line in answers.splitlines()[1:] if line.strip()}

    documents = 0
    with (folder / "corpus.jsonl").open("w", encoding="utf-8") as out:
        for row in table(name, "corpus").to_pylist():
            # Title and text are searched together, as the published results for these benchmarks do.
            text = f"{row.get('title') or ''} {row['text']}".strip()
            out.write(json.dumps({"id": row["_id"], "text": text}, ensure_ascii=False) + "\n")
            documents += 1

    questions = 0
    with (folder / "queries.jsonl").open("w", encoding="utf-8") as out:
        for row in table(name, "queries").to_pylist():
            if row["_id"] in asked:
                out.write(json.dumps({"id": row["_id"], "text": row["text"]}, ensure_ascii=False) + "\n")
                questions += 1

    print(f"{name} ({split}): {documents:,} documents and {questions:,} questions in {folder}")


if __name__ == "__main__":
    main()
