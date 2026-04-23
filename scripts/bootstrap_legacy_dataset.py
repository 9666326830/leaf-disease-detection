from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]


CLASSIFICATION_SPLITS = {
    "Train": "train",
    "Val": "val",
    "Test": "test",
}

DETECTION_SPLITS = {
    "train": "train",
    "valid": "val",
    "test": "test",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Bootstrap the new multi-plant dataset layout from the legacy apple dataset."
    )
    parser.add_argument(
        "--legacy-classification-root",
        type=Path,
        default=BASE_DIR / "Data",
        help="Legacy classification root with Train/ Val/ Test directories.",
    )
    parser.add_argument(
        "--legacy-detection-root",
        type=Path,
        default=BASE_DIR / "detection_notebook" / "yolov8",
        help="Legacy YOLO dataset root with train/ valid/ test splits.",
    )
    parser.add_argument(
        "--classification-output",
        type=Path,
        default=BASE_DIR / "datasets" / "classification",
        help="Normalized classification dataset output directory.",
    )
    parser.add_argument(
        "--detection-output",
        type=Path,
        default=BASE_DIR / "datasets" / "detection",
        help="Normalized detection dataset output directory.",
    )
    parser.add_argument(
        "--mode",
        choices=["hardlink", "copy"],
        default="hardlink",
        help="Use hardlinks by default to avoid duplicating storage.",
    )
    return parser.parse_args()


def ensure_parent(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def transfer_file(source: Path, destination: Path, mode: str) -> str:
    ensure_parent(destination)
    if destination.exists():
        return "skipped"

    if mode == "hardlink":
        try:
            os.link(source, destination)
            return "linked"
        except OSError:
            shutil.copy2(source, destination)
            return "copied"

    shutil.copy2(source, destination)
    return "copied"


def mirror_tree(source_root: Path, destination_root: Path, mode: str):
    summary = {"linked": 0, "copied": 0, "skipped": 0}
    for source in source_root.rglob("*"):
        if not source.is_file():
            continue
        destination = destination_root / source.relative_to(source_root)
        action = transfer_file(source, destination, mode)
        summary[action] += 1
    return summary


def bootstrap_classification(args):
    summary = {}
    for legacy_split, normalized_split in CLASSIFICATION_SPLITS.items():
        source_root = args.legacy_classification_root / legacy_split
        if not source_root.exists():
            continue
        destination_root = args.classification_output / normalized_split
        summary[normalized_split] = mirror_tree(source_root, destination_root, args.mode)
    return summary


def bootstrap_detection(args):
    summary = {}
    for legacy_split, normalized_split in DETECTION_SPLITS.items():
        source_images = args.legacy_detection_root / legacy_split / "images"
        source_labels = args.legacy_detection_root / legacy_split / "labels"
        if source_images.exists():
            summary[f"images/{normalized_split}"] = mirror_tree(
                source_images,
                args.detection_output / "images" / normalized_split,
                args.mode,
            )
        if source_labels.exists():
            summary[f"labels/{normalized_split}"] = mirror_tree(
                source_labels,
                args.detection_output / "labels" / normalized_split,
                args.mode,
            )
    return summary


def print_summary(title: str, summary: dict[str, dict[str, int]]):
    print(title)
    for name, counts in summary.items():
        print(
            f"  {name}: linked={counts.get('linked', 0)} "
            f"copied={counts.get('copied', 0)} skipped={counts.get('skipped', 0)}"
        )


def main():
    args = parse_args()
    args.classification_output.mkdir(parents=True, exist_ok=True)
    args.detection_output.mkdir(parents=True, exist_ok=True)

    if not args.legacy_classification_root.exists():
        raise SystemExit(f"Legacy classification root not found: {args.legacy_classification_root}")
    if not args.legacy_detection_root.exists():
        raise SystemExit(f"Legacy detection root not found: {args.legacy_detection_root}")

    classification_summary = bootstrap_classification(args)
    detection_summary = bootstrap_detection(args)

    print("Bootstrapped legacy apple data into the new dataset layout.")
    print_summary("Classification:", classification_summary)
    print_summary("Detection:", detection_summary)
    print(f"Classification output: {args.classification_output}")
    print(f"Detection output: {args.detection_output}")


if __name__ == "__main__":
    main()
