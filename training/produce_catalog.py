"""Desired class catalogue, distinct from an actually trained model's whitelist."""
import csv
from pathlib import Path
import re

CATALOG_PATH = Path(__file__).with_name("produce_catalog.csv")


def load_catalog(path=CATALOG_PATH):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    labels = [row["label"] for row in rows]
    if len(labels) != len(set(labels)) or not all(re.fullmatch("[a-z][a-z0-9_]*", x) for x in labels):
        raise ValueError("Duplicate or invalid produce class labels")
    if {"background", "unknown_non_food", "unknown_produce"} & set(labels):
        raise ValueError("Rejection classes cannot be whitelisted")
    return rows


TARGET_LABELS = frozenset(row["label"] for row in load_catalog())
