"""Run the model on a dataset split and print accuracy results.

Usage: uv run python scripts/evaluate_model.py [--split test] [--images data/demo]

True labels come from dataset_metadata.csv, and images are read from
<images>/<spider_group>/<filename>, where download_demo_images.py puts them.
Inference uses the same SpiderClassifier as the web app.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import Counter
from pathlib import Path

from PIL import Image

from dsc.app import PROJECT_ROOT, _path_setting
from dsc.model import SpiderClass, SpiderClassifier, load_labels


def percent(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "n/a"


def print_table(header: list[str], rows: list[list[object]]) -> None:
    """Print rows with the first column left-aligned and the rest right-aligned."""
    table = [header] + [[str(cell) for cell in row] for row in rows]
    widths = [max(len(row[i]) for row in table) for i in range(len(header))]
    for i, (first, *rest) in enumerate(table):
        print("  ".join([first.ljust(widths[0])] + [c.rjust(w) for c, w in zip(rest, widths[1:])]))
        if i == 0:
            print("  ".join("-" * w for w in widths))


def print_report(confusion: Counter[tuple[SpiderClass, SpiderClass]], classes: list[SpiderClass]) -> None:
    """Print metrics from a {(actual, predicted): count} confusion matrix."""
    total = sum(confusion.values())
    correct = sum(confusion[c, c] for c in classes)

    # As in the app, an image counts as dangerous if its top predicted class is dangerous.
    danger: Counter[tuple[bool, bool]] = Counter()
    for (actual, predicted), n in confusion.items():
        danger[actual.dangerous, predicted.dangerous] += n
    danger_correct = danger[True, True] + danger[False, False]
    dangerous_total = danger[True, True] + danger[True, False]
    safe_total = danger[False, False] + danger[False, True]

    print("\nOverall accuracy")
    print_table(
        ["Metric", "Correct", "Total", "Accuracy"],
        [
            ["Species group", correct, total, percent(correct, total)],
            ["Dangerous / not dangerous", danger_correct, total, percent(danger_correct, total)],
        ],
    )

    print("\nDanger errors")
    print_table(
        ["Error", "Count", "Out of", "Rate"],
        [
            ["Dangerous called not dangerous", danger[True, False], dangerous_total,
             percent(danger[True, False], dangerous_total)],
            ["Not dangerous called dangerous", danger[False, True], safe_total,
             percent(danger[False, True], safe_total)],
        ],
    )

    print("\nPer class (recall = share of that class's images identified correctly)")
    rows = []
    for c in classes:
        actual_n = sum(confusion[c, p] for p in classes)
        predicted_n = sum(confusion[a, c] for a in classes)
        hits = confusion[c, c]
        f1 = percent(2 * hits, actual_n + predicted_n)
        name = c.name + (" (!)" if c.dangerous else "")
        rows.append([name, actual_n, hits, percent(hits, actual_n), percent(hits, predicted_n), f1])
    print_table(["Class", "Images", "Correct", "Recall", "Precision", "F1"], rows)
    print("(!) = dangerous")

    print("\nConfusion matrix (rows = actual, columns = predicted)")
    print_table(
        ["Actual"] + [c.name for c in classes],
        [[a.name] + [confusion[a, p] for p in classes] for a in classes],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "dataset_metadata.csv")
    parser.add_argument("--split", default="test")
    parser.add_argument("--images", type=Path, default=_path_setting("DSC_DEMO_DIR", "data/demo"))
    parser.add_argument(
        "--model", type=Path, default=_path_setting("DSC_MODEL_PATH", "models/SpiderModel_mobilenetv2_stage4.pth")
    )
    parser.add_argument("--labels", type=Path, default=_path_setting("DSC_LABELS", "class_labels.csv"))
    parser.add_argument("--device", default=os.environ.get("DSC_DEVICE", "cpu"), help="cpu, cuda or mps")
    parser.add_argument(
        "--ten-crop", action="store_true", help="use 10-crop test-time augmentation (about 10x slower)"
    )
    parser.add_argument(
        "--image-size", type=int, help="model input size; defaults to the checkpoint's, or 224 for a bare state_dict"
    )
    args = parser.parse_args()

    for path in (args.csv, args.model, args.labels):
        if not path.is_file():
            print(f"File not found: {path}", file=sys.stderr)
            return 1

    with open(args.csv, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split]
    if not rows:
        print(f"No rows with split '{args.split}' in {args.csv}", file=sys.stderr)
        return 1

    classes = load_labels(args.labels)
    by_key = {c.key: c for c in classes}
    classifier = SpiderClassifier(
        args.model, classes, device=args.device, ten_crop=args.ten_crop, image_size=args.image_size
    )

    print(f"Model:  {args.model}")
    print(f"Images: {args.images} ({len(rows)} in split '{args.split}')")
    print(f"Device: {args.device}")
    print(f"Input:  {classifier.image_size}px, {'10-crop TTA' if args.ten_crop else 'single view'}")

    confusion: Counter[tuple[SpiderClass, SpiderClass]] = Counter()
    failures: list[str] = []
    start = time.perf_counter()
    for i, row in enumerate(rows, 1):
        path = args.images / row["spider_group"] / row["filename"]
        try:
            with Image.open(path) as image:
                image.load()
                predicted, _ = classifier.predict(image)[0]
        except OSError as exc:  # missing or unreadable image
            failures.append(f"{path}: {exc}")
        else:
            confusion[by_key[row["spider_group"]], predicted] += 1
        if i % 100 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)}", file=sys.stderr)
    elapsed = time.perf_counter() - start

    evaluated = sum(confusion.values())
    for failure in failures[:5]:
        print(f"SKIPPED {failure}", file=sys.stderr)
    if len(failures) > 5:
        print(f"... and {len(failures) - 5} more skipped", file=sys.stderr)
    if not evaluated:
        print(
            "No images could be evaluated. Download them with:\n"
            f"  uv run python scripts/download_demo_images.py --split {args.split} --out \"{args.images}\"",
            file=sys.stderr,
        )
        return 1

    print(f"\nEvaluated {evaluated}/{len(rows)} images in {elapsed:.1f}s ({1000 * elapsed / evaluated:.0f} ms/image)")
    if failures:
        print(f"WARNING: {len(failures)} images skipped, so these results do not cover the full split.")
    print_report(confusion, classes)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
