"""Count distinct rotation/mirror-invariant visual groups in candidate sources."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from PIL import Image

from expanded_data import difference_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", default=["AMCD"])
    args = parser.parse_args()
    grouped = defaultdict(list)
    for line in (args.work / "provenance.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("source") in args.sources:
            with Image.open(args.work / row["file"]) as image:
                visual_hash = difference_hash(image)
            grouped[(row["source"], row["label"])].append(visual_hash)
    for (source, label), hashes in sorted(grouped.items()):
        parent = list(range(len(hashes)))

        def find(index):
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        for index, current in enumerate(hashes):
            for other in range(index):
                if (current ^ hashes[other]).bit_count() <= 4:
                    parent[find(index)] = find(other)
        components = defaultdict(int)
        for index in range(len(hashes)):
            components[find(index)] += 1
        sizes = sorted(components.values(), reverse=True)
        print(f"{source}\t{label}\timages={len(hashes)}\tvisual_groups={len(sizes)}\tlargest={sizes[:8]}")


if __name__ == "__main__":
    main()
