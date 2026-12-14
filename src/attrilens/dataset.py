"""Validate item/image manifests and create reproducible, leakage-safe splits.

Input images must already exist under the dataset root. Source-specific import and
license review happen before this tool; it does not download or infer labels.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected an object")
            rows.append(row)
    return rows


def inspect(root: Path, items: list[dict], images: list[dict]) -> dict:
    errors: list[str] = []
    item_ids: set[str] = set()
    image_ids: set[str] = set()
    hashes: dict[str, list[str]] = defaultdict(list)
    image_counts: Counter = Counter()
    for i, item in enumerate(items, 1):
        ident = item.get("item_id")
        if not isinstance(ident, str) or not ident:
            errors.append(f"item {i}: missing item_id")
            continue
        if ident in item_ids:
            errors.append(f"duplicate item_id: {ident}")
        item_ids.add(ident)
        for key in ("source_id", "source_item_id", "category", "item_type"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                errors.append(f"{ident}: missing {key}")
    for i, image in enumerate(images, 1):
        ident = image.get("image_id")
        if not isinstance(ident, str) or not ident:
            errors.append(f"image {i}: missing image_id")
            continue
        if ident in image_ids:
            errors.append(f"duplicate image_id: {ident}")
        image_ids.add(ident)
        item_id = image.get("item_id")
        if not isinstance(item_id, str) or item_id not in item_ids:
            errors.append(f"{ident}: unknown item_id: {item_id!r}")
            continue
        image_counts[item_id] += 1
        relative = image.get("path")
        if not isinstance(relative, str) or not relative:
            errors.append(f"{ident}: missing path")
            continue
        path = (root / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()):
            errors.append(f"{ident}: path must remain inside dataset root")
            continue
        if not path.is_file():
            errors.append(f"{ident}: image not found: {relative}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if image.get("sha256") and image["sha256"] != digest:
            errors.append(f"{ident}: sha256 mismatch")
        hashes[digest].append(item_id)
    for ident in sorted(item_ids - image_counts.keys()):
        errors.append(f"{ident}: no image records")
    return {"errors": errors, "items": len(items), "images": len(images),
            "item_types": dict(sorted(Counter(str(x.get("item_type", "<missing>")) for x in items).items())),
            "sources": dict(sorted(Counter(str(x.get("source_id", "<missing>")) for x in items).items())),
            "duplicate_groups": [sorted(set(ids)) for ids in hashes.values() if len(set(ids)) > 1]}


def split_items(items: list[dict], duplicate_groups: list[list[str]], seed: int) -> list[dict]:
    """Keep same-source group_id and exact duplicate images together transitively."""
    parent = {item["item_id"]: item["item_id"] for item in items}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        parent[find(a)] = find(b)
    declared = {}
    for item in items:
        group = item.get("group_id")
        if group:
            key = (item["source_id"], str(group))
            if key in declared:
                union(item["item_id"], declared[key])
            else:
                declared[key] = item["item_id"]
    for group in duplicate_groups:
        for ident in group[1:]:
            union(group[0], ident)
    groups = defaultdict(list)
    for item in items:
        groups[find(item["item_id"])].append(item["item_id"])
    # Assign whole groups using a seeded shuffle and the largest relative deficit.
    ordered = sorted((sorted(group) for group in groups.values()), key=lambda g: g[0])
    random.Random(seed).shuffle(ordered)
    targets = {"train": 0.8 * len(items), "validation": 0.1 * len(items), "test": 0.1 * len(items)}
    counts = Counter()
    assignments = {}
    for group in ordered:
        split = max(targets, key=lambda s: (targets[s] - counts[s]) / targets[s])
        counts[split] += len(group)
        assignments.update({ident: split for ident in group})
    return [{**item, "split": assignments[item["item_id"]]} for item in items]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="dataset root containing items.jsonl and images.jsonl")
    parser.add_argument("--assign-splits", action="store_true", help="write items.split.jsonl; never overwrites the input")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        items = read_jsonl(args.root / "items.jsonl")
        images = read_jsonl(args.root / "images.jsonl")
        report = inspect(args.root, items, images)
        if not items or not images:
            report["errors"].append("both manifests must contain at least one record")
        if args.assign_splits and not report["errors"]:
            output = args.root / "items.split.jsonl"
            if output.exists():
                raise ValueError(f"refusing to overwrite {output}")
            result = split_items(items, report["duplicate_groups"], args.seed)
            with output.open("x", encoding="utf-8") as stream:
                for item in result:
                    stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            report["split_counts"] = dict(Counter(item["split"] for item in result))
            report["split_seed"] = args.seed
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if report["errors"]:
            raise SystemExit(1)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
