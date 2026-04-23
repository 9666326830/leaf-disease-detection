from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


CLASSIFICATION_LAYOUTS = [
    {"train": "train", "val": "val", "test": "test"},
    {"train": "Train", "val": "Val", "test": "Test"},
]


DETECTION_LAYOUTS = [
    {
        "train_images": "images/train",
        "val_images": "images/val",
        "test_images": "images/test",
        "train_labels": "labels/train",
        "val_labels": "labels/val",
        "test_labels": "labels/test",
    },
    {
        "train_images": "train/images",
        "val_images": "valid/images",
        "test_images": "test/images",
        "train_labels": "train/labels",
        "val_labels": "valid/labels",
        "test_labels": "test/labels",
    },
    {
        "train_images": "train/images",
        "val_images": "val/images",
        "test_images": "test/images",
        "train_labels": "train/labels",
        "val_labels": "val/labels",
        "test_labels": "test/labels",
    },
]


def parse_args():
    parser = argparse.ArgumentParser(description="Merge and prepare metadata for a multi-plant dataset.")
    parser.add_argument(
        "--classification-source",
        type=Path,
        action="append",
        default=[],
        help=(
            "Optional classification dataset root to merge into datasets/classification. "
            "May be repeated. Expected layouts: train/val/test or Train/Val/Test."
        ),
    )
    parser.add_argument(
        "--detection-source",
        type=Path,
        action="append",
        default=[],
        help=(
            "Optional YOLO dataset root to merge into datasets/detection. "
            "May be repeated. Supports images/train + labels/train, train/images + train/labels, "
            "or flat Darknet train/ + test/ folders with sibling .txt labels."
        ),
    )
    parser.add_argument(
        "--derive-classification-from-detection",
        action="store_true",
        help=(
            "For flat Darknet detection sources, also hardlink single-class images into "
            "datasets/classification split/class folders."
        ),
    )
    parser.add_argument(
        "--allow-detection-class-map-replacement",
        action="store_true",
        help=(
            "Allow importing a detection source whose class map differs from the existing "
            "datasets/detection/data.yaml. Use only with a clean or intentionally replaced detection root."
        ),
    )
    parser.add_argument(
        "--classification-root",
        type=Path,
        default=BASE_DIR / "datasets" / "classification",
        help="Root folder containing train/ val/ test class folders.",
    )
    parser.add_argument(
        "--detection-root",
        type=Path,
        default=BASE_DIR / "datasets" / "detection",
        help="Root folder containing YOLO images/ and labels/ folders.",
    )
    parser.add_argument(
        "--classifier-labels-output",
        type=Path,
        default=BASE_DIR / "artifacts" / "classifier_labels.json",
        help="Where to save the discovered classifier class names.",
    )
    parser.add_argument(
        "--detector-labels-output",
        type=Path,
        default=BASE_DIR / "artifacts" / "detector_labels.json",
        help="Where to save the detector class names.",
    )
    parser.add_argument(
        "--detection-yaml-output",
        type=Path,
        default=BASE_DIR / "datasets" / "detection" / "data.yaml",
        help="Where to write the YOLO dataset YAML file.",
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=BASE_DIR / "artifacts" / "dataset_manifest.json",
        help="Where to save the dataset summary manifest.",
    )
    parser.add_argument(
        "--mode",
        choices=["hardlink", "copy"],
        default="hardlink",
        help="How to place imported files into datasets/. Hardlinks avoid duplicate storage.",
    )
    return parser.parse_args()


def discover_classes(train_dir: Path) -> list[str]:
    return sorted(path.name for path in train_dir.iterdir() if path.is_dir())


def count_split(split_dir: Path, class_names: list[str]) -> dict[str, int]:
    counts = {}
    for class_name in class_names:
        class_dir = split_dir / class_name
        counts[class_name] = sum(1 for file in class_dir.rglob("*") if file.is_file()) if class_dir.exists() else 0
    return counts


def count_files(path: Path) -> int:
    return sum(1 for file in path.rglob("*") if file.is_file()) if path.exists() else 0


def read_darknet_labels(source_root: Path) -> list[str]:
    labels_path = source_root / "_darknet.labels"
    if not labels_path.exists():
        return []
    return [
        line.strip()
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def read_label_classes(label_path: Path) -> set[int]:
    class_ids = set()
    if not label_path.exists():
        return class_ids
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            class_ids.add(int(parts[0]))
        except ValueError:
            continue
    return class_ids


def resolve_detection_split_layout(detection_root: Path):
    for layout in DETECTION_LAYOUTS:
        if (detection_root / layout["train_images"]).exists() and (detection_root / layout["train_labels"]).exists():
            return {
                "train": layout["train_images"],
                "val": layout["val_images"],
                "test": layout["test_images"],
            }
    return None


def parse_detection_yaml_names(data_yaml: Path) -> list[str]:
    if not data_yaml.exists():
        return []

    names = []
    in_names = False
    for line in data_yaml.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped == "names:":
            in_names = True
            continue
        if not in_names or not stripped:
            continue
        if not line.startswith((" ", "\t")):
            break
        if ":" not in stripped:
            continue
        _, name = stripped.split(":", 1)
        names.append(name.strip().strip("'\""))
    return names


def build_detection_yaml(detection_root: Path, class_names: list[str], output_path: Path, split_layout: dict[str, str]):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = [
        f"path: {detection_root.resolve().as_posix()}",
        f"train: {split_layout['train']}",
        f"val: {split_layout['val']}",
        f"test: {split_layout['test']}",
        "",
        f"nc: {len(class_names)}",
        "names:",
    ]
    for index, class_name in enumerate(class_names):
        content.append(f"  {index}: {class_name}")
    output_path.write_text("\n".join(content) + "\n", encoding="utf-8")


def detection_layout_present(detection_root: Path) -> bool:
    return resolve_detection_split_layout(detection_root) is not None


def detection_root_has_files(detection_root: Path) -> bool:
    for relative in ("images/train", "images/val", "images/test", "labels/train", "labels/val", "labels/test"):
        if count_files(detection_root / relative):
            return True
    return False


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


def merge_tree(source_root: Path, destination_root: Path, mode: str) -> dict[str, int]:
    summary = {"linked": 0, "copied": 0, "skipped": 0}
    for source in source_root.rglob("*"):
        if not source.is_file():
            continue
        destination = destination_root / source.relative_to(source_root)
        action = transfer_file(source, destination, mode)
        summary[action] += 1
    return summary


def resolve_classification_source_layout(source_root: Path) -> dict[str, str] | None:
    for layout in CLASSIFICATION_LAYOUTS:
        if (source_root / layout["train"]).exists() and (source_root / layout["val"]).exists():
            return layout
    return None


def resolve_detection_source_layout(source_root: Path) -> dict[str, str] | None:
    for layout in DETECTION_LAYOUTS:
        if (source_root / layout["train_images"]).exists() and (source_root / layout["train_labels"]).exists():
            return {"kind": "split_dirs", **layout}
    if (source_root / "train").exists() and (source_root / "test").exists() and (source_root / "_darknet.labels").exists():
        return {"kind": "flat_darknet", "train": "train", "val": "test", "test": "test"}
    return None


def merge_classification_sources(
    source_roots: list[Path],
    destination_root: Path,
    mode: str,
) -> list[dict[str, object]]:
    merged_sources = []
    for source_root in source_roots:
        resolved_source = source_root.resolve()
        layout = resolve_classification_source_layout(resolved_source)
        if layout is None:
            raise SystemExit(
                "Classification source must contain train/ and val/ directories "
                f"(or Train/ and Val/). Received: {resolved_source}"
            )

        source_summary = {"source": str(resolved_source), "splits": {}}
        for split_name in ("train", "val", "test"):
            source_split = resolved_source / layout[split_name]
            if not source_split.exists():
                continue
            destination_split = destination_root / split_name
            source_summary["splits"][split_name] = merge_tree(source_split, destination_split, mode)
        merged_sources.append(source_summary)
    return merged_sources


def merge_detection_sources(
    source_roots: list[Path],
    destination_root: Path,
    mode: str,
) -> list[dict[str, object]]:
    merged_sources = []
    for source_root in source_roots:
        resolved_source = source_root.resolve()
        layout = resolve_detection_source_layout(resolved_source)
        if layout is None:
            raise SystemExit(
                "Detection source must contain a YOLO layout like images/train + labels/train, "
                "train/images + train/labels, or flat Darknet train/ + test/ folders. "
                f"Received: {resolved_source}"
            )

        source_summary = {"source": str(resolved_source), "layout": layout["kind"], "splits": {}}
        class_names = read_darknet_labels(resolved_source)
        if class_names:
            source_summary["class_names"] = class_names

        if layout["kind"] == "flat_darknet":
            for source_split_name, destination_split_name in (
                ("train", "train"),
                ("test", "val"),
                ("test", "test"),
            ):
                source_split = resolved_source / layout[source_split_name]
                if not source_split.exists():
                    continue

                split_summary = {"images": {"linked": 0, "copied": 0, "skipped": 0}, "labels": {"linked": 0, "copied": 0, "skipped": 0}, "missing_labels": 0}
                for source_image in source_split.iterdir():
                    if not source_image.is_file() or source_image.suffix.lower() not in IMAGE_EXTENSIONS:
                        continue
                    source_label = source_image.with_suffix(".txt")
                    image_action = transfer_file(
                        source_image,
                        destination_root / "images" / destination_split_name / source_image.name,
                        mode,
                    )
                    split_summary["images"][image_action] += 1
                    if source_label.exists():
                        label_action = transfer_file(
                            source_label,
                            destination_root / "labels" / destination_split_name / source_label.name,
                            mode,
                        )
                        split_summary["labels"][label_action] += 1
                    else:
                        split_summary["missing_labels"] += 1
                source_summary["splits"][destination_split_name] = split_summary

            merged_sources.append(source_summary)
            continue

        for split_name in ("train", "val", "test"):
            source_images = resolved_source / layout[f"{split_name}_images"]
            source_labels = resolved_source / layout[f"{split_name}_labels"]
            if source_images.exists():
                destination_images = destination_root / "images" / split_name
                source_summary["splits"][f"images/{split_name}"] = merge_tree(source_images, destination_images, mode)
            if source_labels.exists():
                destination_labels = destination_root / "labels" / split_name
                source_summary["splits"][f"labels/{split_name}"] = merge_tree(source_labels, destination_labels, mode)
        merged_sources.append(source_summary)
    return merged_sources


def derive_classification_from_flat_detection_sources(
    source_roots: list[Path],
    destination_root: Path,
    mode: str,
) -> list[dict[str, object]]:
    derived_sources = []
    for source_root in source_roots:
        resolved_source = source_root.resolve()
        layout = resolve_detection_source_layout(resolved_source)
        if layout is None or layout["kind"] != "flat_darknet":
            continue

        class_names = read_darknet_labels(resolved_source)
        if not class_names:
            continue

        source_summary = {
            "source": str(resolved_source),
            "splits": {},
            "skipped_multi_class_images": 0,
            "skipped_unlabeled_images": 0,
            "skipped_invalid_class_ids": 0,
        }
        for source_split_name, destination_split_name in (
            ("train", "train"),
            ("test", "val"),
            ("test", "test"),
        ):
            source_split = resolved_source / layout[source_split_name]
            if not source_split.exists():
                continue
            split_summary = {"linked": 0, "copied": 0, "skipped": 0}
            for source_image in source_split.iterdir():
                if not source_image.is_file() or source_image.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                label_classes = read_label_classes(source_image.with_suffix(".txt"))
                if not label_classes:
                    source_summary["skipped_unlabeled_images"] += 1
                    continue
                if len(label_classes) > 1:
                    source_summary["skipped_multi_class_images"] += 1
                    continue
                class_id = next(iter(label_classes))
                if class_id < 0 or class_id >= len(class_names):
                    source_summary["skipped_invalid_class_ids"] += 1
                    continue
                class_name = class_names[class_id]
                destination = destination_root / destination_split_name / class_name / source_image.name
                action = transfer_file(source_image, destination, mode)
                split_summary[action] += 1
            source_summary["splits"][destination_split_name] = split_summary
        derived_sources.append(source_summary)
    return derived_sources


def detector_class_names_from_sources(merged_sources: list[dict[str, object]], detection_yaml: Path) -> list[str]:
    source_class_names = [source.get("class_names") for source in merged_sources if source.get("class_names")]
    if source_class_names:
        first = source_class_names[0]
        for class_names in source_class_names[1:]:
            if class_names != first:
                raise SystemExit("Detection sources use different class maps; merge them separately or remap labels first.")
        return list(first)
    return parse_detection_yaml_names(detection_yaml)


def detection_source_class_names(source_roots: list[Path]) -> list[str]:
    class_maps = []
    for source_root in source_roots:
        class_names = read_darknet_labels(source_root.resolve())
        if class_names:
            class_maps.append(class_names)
    if not class_maps:
        return []
    first = class_maps[0]
    for class_names in class_maps[1:]:
        if class_names != first:
            raise SystemExit("Detection sources use different class maps; merge them separately or remap labels first.")
    return first


def main():
    args = parse_args()
    classification_root = args.classification_root.resolve()
    detection_root = args.detection_root.resolve()
    classification_root.mkdir(parents=True, exist_ok=True)
    detection_root.mkdir(parents=True, exist_ok=True)

    had_detection_files_before_merge = detection_root_has_files(detection_root)
    incoming_detector_classes = detection_source_class_names(args.detection_source)
    existing_detector_classes = parse_detection_yaml_names(args.detection_yaml_output)
    if (
        incoming_detector_classes
        and existing_detector_classes
        and incoming_detector_classes != existing_detector_classes
        and had_detection_files_before_merge
        and not args.allow_detection_class_map_replacement
    ):
        raise SystemExit(
            "Refusing to merge detection data with a different class map into a non-empty detection root. "
            "Use a clean --detection-root or pass --allow-detection-class-map-replacement only after "
            "intentionally removing/replacing the old detector files."
        )

    merged_classification_sources = merge_classification_sources(
        args.classification_source,
        classification_root,
        args.mode,
    )
    merged_detection_sources = merge_detection_sources(
        args.detection_source,
        detection_root,
        args.mode,
    )
    derived_classification_sources = []
    if args.derive_classification_from_detection:
        derived_classification_sources = derive_classification_from_flat_detection_sources(
            args.detection_source,
            classification_root,
            args.mode,
        )

    train_dir = classification_root / "train"
    val_dir = classification_root / "val"
    test_dir = classification_root / "test"

    if not train_dir.exists() or not val_dir.exists():
        raise SystemExit(
            "Classification dataset must contain at least train/ and val/ directories. "
            f"Received: {classification_root}"
        )

    class_names = discover_classes(train_dir)
    if not class_names:
        raise SystemExit(f"No class folders found inside {train_dir}")

    args.classifier_labels_output.parent.mkdir(parents=True, exist_ok=True)
    args.detector_labels_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)

    classifier_labels = {
        "classes": class_names,
        "num_classes": len(class_names),
        "classification_root": str(classification_root),
    }
    args.classifier_labels_output.write_text(json.dumps(classifier_labels, indent=2), encoding="utf-8")

    split_layout = resolve_detection_split_layout(detection_root)
    detector_ready = split_layout is not None
    if detector_ready:
        detector_class_names = detector_class_names_from_sources(merged_detection_sources, args.detection_yaml_output)
        if not detector_class_names:
            detector_class_names = class_names
        if merged_detection_sources and had_detection_files_before_merge and not detector_class_names_from_sources([], args.detection_yaml_output):
            print("Warning: existing detection files were present and no detector class map was found.")
        detector_labels = {
            "classes": detector_class_names,
            "num_classes": len(detector_class_names),
            "detection_root": str(detection_root),
        }
        build_detection_yaml(detection_root, detector_class_names, args.detection_yaml_output, split_layout)
        args.detector_labels_output.write_text(json.dumps(detector_labels, indent=2), encoding="utf-8")
    else:
        detector_class_names = []

    manifest = {
        "classification_root": str(classification_root),
        "classes": class_names,
        "import_mode": args.mode,
        "merged_classification_sources": merged_classification_sources,
        "merged_detection_sources": merged_detection_sources,
        "derived_classification_sources": derived_classification_sources,
        "classification_counts": {
            "train": count_split(train_dir, class_names),
            "val": count_split(val_dir, class_names),
            "test": count_split(test_dir, class_names) if test_dir.exists() else {},
        },
        "detector_classes": detector_class_names,
        "detection_root": str(detection_root),
        "detection_yaml": str(args.detection_yaml_output.resolve()) if detector_ready else None,
        "detection_layout_ready": detector_ready,
    }
    args.manifest_output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("Prepared multi-plant dataset metadata.")
    print(f"Classes: {', '.join(class_names)}")
    print(f"Classifier labels: {args.classifier_labels_output}")
    if merged_classification_sources:
        print(f"Merged classification sources: {len(merged_classification_sources)}")
    if merged_detection_sources:
        print(f"Merged detection sources: {len(merged_detection_sources)}")
    if derived_classification_sources:
        print(f"Derived classification sources: {len(derived_classification_sources)}")
    if detector_ready:
        print(f"Detector YAML: {args.detection_yaml_output}")
    else:
        print("Detector YAML was not generated because the YOLO folder layout was not found yet.")


if __name__ == "__main__":
    main()
