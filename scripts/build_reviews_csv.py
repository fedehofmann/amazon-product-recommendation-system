#!/usr/bin/env python3
"""Combine Amazon review and metadata JSONL files into a single CSV."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

CSVColumn = Tuple[str, str]

PARENT_COLUMN: CSVColumn = ("product_parent_asin", "parent_asin")

REVIEW_FIELD_ALIASES: Sequence[CSVColumn] = (
    ("product_id", "asin"),
    ("star_rating", "rating"),
    ("review_title", "title"),
    ("review_body", "text"),
    ("user_id", "user_id"),
    ("timestamp", "timestamp"),
    ("verified_purchase", "verified_purchase"),
    ("helpful_vote", "helpful_vote"),
)

META_FIELD_ALIASES: Sequence[CSVColumn] = (
    ("product_main_category", "main_category"),
    ("product_title", "title"),
    ("product_average_rating", "average_rating"),
    ("product_rating_count", "rating_number"),
    ("product_price_usd", "price"),
)


def stringify(value: object) -> object:
    """Convert nested structures to JSON strings so they fit inside CSV cells."""
    if value is None:
        return None
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def load_metadata(path: Path, field_aliases: Sequence[CSVColumn]) -> Dict[str, Dict[str, object]]:
    """Load metadata records keyed by parent_asin and keep only requested fields."""
    meta_by_parent: Dict[str, Dict[str, object]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            parent = payload.get("parent_asin")
            if not parent:
                continue
            cleaned = {alias: payload.get(source_key) for alias, source_key in field_aliases}
            meta_by_parent[parent] = cleaned
    return meta_by_parent


def build_fieldnames(review_fields: Sequence[CSVColumn], meta_fields: Sequence[CSVColumn]) -> List[str]:
    """Construct CSV column names with clear prefixes."""
    names: List[str] = [PARENT_COLUMN[0]]
    names.extend(alias for alias, _ in review_fields)
    names.extend(alias for alias, _ in meta_fields)
    return names


def write_joined_csv(
    review_path: Path,
    meta_by_parent: Dict[str, Dict[str, object]],
    review_fields: Sequence[CSVColumn],
    meta_fields: Sequence[CSVColumn],
    output_path: Path,
    max_rows: Optional[int] = None,
    sample_count: Optional[int] = None,
    total_reviews: Optional[int] = None,
    sample_seed: int = 42,
) -> None:
    """Stream reviews, attach metadata, and write the combined CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = build_fieldnames(review_fields, meta_fields)

    if sample_count is not None and total_reviews is None:
        raise ValueError("total_reviews must be provided when sample_count is set")

    with review_path.open("r", encoding="utf-8") as in_handle, output_path.open(
        "w", encoding="utf-8", newline=""
    ) as out_handle:
        writer = csv.DictWriter(out_handle, fieldnames=fieldnames)
        writer.writeheader()

        rng = random.Random(sample_seed)
        selected = 0

        for idx, line in enumerate(in_handle):
            try:
                review = json.loads(line)
            except json.JSONDecodeError:
                continue

            if sample_count is not None and total_reviews is not None:
                remaining_needed = sample_count - selected
                remaining_records = total_reviews - idx
                if remaining_needed <= 0:
                    break
                # Algorithm S: include current record with P = remaining_needed / remaining_records
                if rng.random() >= (remaining_needed / remaining_records):
                    continue

            parent = review.get("parent_asin")
            row = {PARENT_COLUMN[0]: stringify(parent)}

            for alias, source in review_fields:
                row[alias] = stringify(review.get(source))

            meta_payload = meta_by_parent.get(parent)
            for alias, source in meta_fields:
                row[alias] = stringify(meta_payload.get(alias) if meta_payload else None)

            writer.writerow(row)
            selected += 1

            if max_rows is not None and idx + 1 >= max_rows:
                break


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Join Amazon review and metadata JSONL files")
    parser.add_argument("--reviews", required=True, type=Path, help="Path to the reviews JSONL file")
    parser.add_argument("--meta", required=True, type=Path, help="Path to the metadata JSONL file")
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination CSV (directories are created automatically)",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional limit for the number of review rows to export",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=None,
        help="Uniformly sample this many rows using Algorithm S (requires --total-reviews)",
    )
    parser.add_argument(
        "--total-reviews",
        type=int,
        default=None,
        help="Total number of review lines in the input file (needed for --sample-count)",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="Random seed for the sampler (when --sample-count is used)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    metadata = load_metadata(args.meta, META_FIELD_ALIASES)
    review_fields = REVIEW_FIELD_ALIASES

    write_joined_csv(
        args.reviews,
        metadata,
        review_fields,
        META_FIELD_ALIASES,
        args.output,
        max_rows=args.max_rows,
        sample_count=args.sample_count,
        total_reviews=args.total_reviews,
        sample_seed=args.sample_seed,
    )


if __name__ == "__main__":
    main()