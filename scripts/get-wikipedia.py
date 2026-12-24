#!/usr/bin/env python3
"""Makes passages.jsonl from Simple English Wikipedia: the opening of every article, one per line.

    pip install pyarrow
    python scripts/get-wikipedia.py passages.jsonl

The text is from Wikipedia and is licensed CC BY-SA 4.0. It is downloaded, never stored in this repository.
"""
import json
import re
import sys
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

SOURCE = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.simple/train-00000-of-00001.parquet"
LONGEST = 700    # characters: about what the embedding model reads in one go
SHORTEST = 200   # anything shorter is a stub with little to search for


def opening(text: str) -> str:
    """The first paragraphs of an article, up to LONGEST characters, ending on a full sentence."""
    kept = ""
    for paragraph in text.split("\n\n"):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        if kept and len(kept) + len(paragraph) > LONGEST:
            break
        kept = f"{kept} {paragraph}".strip()
    if len(kept) > LONGEST:
        cut = kept[:LONGEST]
        end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        kept = cut[: end + 1] if end > SHORTEST else cut
    return kept


def main() -> None:
    output = Path(sys.argv[1] if len(sys.argv) > 1 else "passages.jsonl")
    download = output.with_suffix(".parquet")
    if not download.exists():
        print("Downloading Simple English Wikipedia (about 150 MB)...")
        urllib.request.urlretrieve(SOURCE, download)

    written = 0
    with output.open("w", encoding="utf-8") as file:
        for batch in pq.ParquetFile(download).iter_batches(batch_size=4096):
            for row in batch.to_pylist():
                text = opening(row["text"])
                # Lists and disambiguation pages have no opening worth searching.
                if len(text) < SHORTEST or re.match(r"^(List of|Lists of)", row["title"]):
                    continue
                file.write(json.dumps({"id": row["id"], "text": text, "metadata": {"title": row["title"], "url": row["url"]}}, ensure_ascii=False) + "\n")
                written += 1
    print(f"{written:,} passages written to {output}")


if __name__ == "__main__":
    main()
