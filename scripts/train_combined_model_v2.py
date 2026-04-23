from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image


BASE_DIR = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_DIR_NAMES = ("train", "val", "valid", "validation", "test", "Train", "Val", "Valid", "Validation", "Test")
DEFAULT_LABEL_ALIASES = {
    "Apple Scab Leaf": "Apple Scab",
    "Apple rust leaf": "Cedar Apple Rust",
    "Apple leaf": "Healthy",
    "Soyabean leaf": "Soybean leaf",
}

# Keras 3 can run on the installed Torch backend in this workspace.
os.environ.setdefault("KERAS_BACKEND", "torch")


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    label: str
    source: str


@dataclass
class SourceSummary:
    source: str
    layout: str
    loaded: int = 0
    skipped_unlabeled: int = 0
    skipped_multi_class: int = 0
    skipped_invalid_class_id: int = 0


@dataclass
class DedupeSummary:
    kept: int
    removed_exact_duplicates: int = 0
    skipped_conflicting_duplicates: int = 0


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train model_v2.h5 from datasets/classification, datasets/detection, "
            "and datasets/PlantDiseases100x100 combined into one image-classification dataset."
        )
    )
    parser.add_argument("--classification-root", type=Path, default=BASE_DIR / "datasets" / "classification")
    parser.add_argument("--detection-root", type=Path, default=BASE_DIR / "datasets" / "detection")
    parser.add_argument("--plant100-root", type=Path, default=BASE_DIR / "datasets" / "PlantDiseases100x100")
    parser.add_argument(
        "--framework",
        choices=["torch", "keras"],
        default="torch",
        help="Training framework. Torch is the default in this workspace because TensorFlow is not installed.",
    )
    parser.add_argument(
        "--output-model",
        type=Path,
        default=None,
        help="Output path. Defaults to model_v2.pth for torch or model_v2.h5 for keras.",
    )
    parser.add_argument("--labels-output", type=Path, default=BASE_DIR / "artifacts" / "model_v2_labels.json")
    parser.add_argument("--manifest-output", type=Path, default=BASE_DIR / "artifacts" / "model_v2_manifest.json")
    parser.add_argument("--classification-report-output", type=Path, default=BASE_DIR / "artifacts" / "model_v2_classification_report.json")
    parser.add_argument("--confusion-matrix-output", type=Path, default=BASE_DIR / "artifacts" / "model_v2_confusion_matrix.json")
    parser.add_argument(
        "--existing-model",
        type=Path,
        default=None,
        help="Optional Keras .h5 model to fine-tune. If omitted, model_v2.h5/dense.h5/res.h5/xec.h5 are tried.",
    )
    parser.add_argument(
        "--weights-path",
        type=Path,
        default=BASE_DIR / "model.h5",
        help="Optional weights file to load into the model before fine-tuning.",
    )
    parser.add_argument(
        "--trainable-tail-layers",
        type=int,
        default=3,
        help="Freeze all layers except this many final layers when fine-tuning.",
    )
    parser.add_argument(
        "--no-freeze",
        action="store_true",
        help="Do not freeze early layers when fine-tuning an existing model or loaded weights.",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--balance-strategy",
        choices=["none", "weighted-loss", "weighted-sampler"],
        default="weighted-loss",
        help="Handle class imbalance with class-weighted loss or a weighted training sampler.",
    )
    parser.add_argument(
        "--class-weight-power",
        type=float,
        default=0.5,
        help="Exponent for inverse-frequency class weights. 0.5 is sqrt inverse frequency.",
    )
    parser.add_argument(
        "--max-class-weight",
        type=float,
        default=6.0,
        help="Cap class weights to avoid unstable minority-class gradients.",
    )
    parser.add_argument(
        "--label-aliases",
        type=Path,
        default=None,
        help="Optional JSON object mapping source labels to canonical labels.",
    )
    parser.add_argument(
        "--no-default-label-aliases",
        action="store_true",
        help="Disable built-in aliases such as 'Apple Scab Leaf' -> 'Apple Scab'.",
    )
    parser.add_argument(
        "--no-dedupe",
        action="store_true",
        help="Do not remove exact duplicate image files before splitting train/validation.",
    )
    parser.add_argument("--eval-only", action="store_true", help="Load the saved PyTorch model and evaluate the validation split.")
    parser.add_argument("--dry-run", action="store_true", help="Only scan and print dataset counts; do not train.")
    return parser.parse_args()


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def unique_existing_dirs(paths: list[Path]) -> list[Path]:
    unique_dirs = []
    seen = set()
    for path in paths:
        if not path.is_dir():
            continue
        key = str(path.resolve()).casefold()
        if key in seen:
            continue
        seen.add(key)
        unique_dirs.append(path)
    return unique_dirs


def parse_yolo_names(data_yaml: Path) -> list[str]:
    if not data_yaml.exists():
        return []
    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = payload.get("names", [])
    if isinstance(names, dict):
        return [name for _, name in sorted(names.items(), key=lambda item: int(item[0]))]
    return list(names)


def parse_darknet_names(labels_file: Path) -> list[str]:
    if not labels_file.exists():
        return []
    return [line.strip() for line in labels_file.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_yolo_class_ids(label_path: Path) -> set[int]:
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


def load_label_aliases(args) -> dict[str, str]:
    aliases = {} if args.no_default_label_aliases else dict(DEFAULT_LABEL_ALIASES)
    if args.label_aliases is None:
        return aliases

    payload = json.loads(args.label_aliases.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit("--label-aliases must point to a JSON object like {'raw label': 'canonical label'}.")
    aliases.update({str(source): str(target) for source, target in payload.items()})
    return aliases


def apply_label_aliases(records: list[ImageRecord], aliases: dict[str, str]) -> tuple[list[ImageRecord], Counter]:
    if not aliases:
        return records, Counter()

    alias_counts = Counter()
    normalized_records = []
    for record in records:
        label = aliases.get(record.label, record.label)
        if label != record.label:
            alias_counts[f"{record.label} -> {label}"] += 1
        normalized_records.append(ImageRecord(record.path, label, record.source))
    return normalized_records, alias_counts


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dedupe_records(records: list[ImageRecord]) -> tuple[list[ImageRecord], DedupeSummary]:
    size_counts = Counter(record.path.stat().st_size for record in records)
    by_hash: dict[str, ImageRecord] = {}
    deduped = []
    removed_exact_duplicates = 0
    skipped_conflicting_duplicates = 0

    for record in records:
        if size_counts[record.path.stat().st_size] == 1:
            deduped.append(record)
            continue

        image_hash = file_sha256(record.path)
        existing = by_hash.get(image_hash)
        if existing is None:
            by_hash[image_hash] = record
            deduped.append(record)
            continue
        if existing.label == record.label:
            removed_exact_duplicates += 1
        else:
            skipped_conflicting_duplicates += 1

    return deduped, DedupeSummary(
        kept=len(deduped),
        removed_exact_duplicates=removed_exact_duplicates,
        skipped_conflicting_duplicates=skipped_conflicting_duplicates,
    )


def scan_folder_classification(root: Path, source_name: str) -> tuple[list[ImageRecord], SourceSummary]:
    records: list[ImageRecord] = []
    summary = SourceSummary(source=source_name, layout="folder_classification")

    split_dirs = unique_existing_dirs([root / split for split in SPLIT_DIR_NAMES])
    class_parents = split_dirs if split_dirs else [root]

    for class_parent in class_parents:
        for class_dir in class_parent.iterdir():
            if not class_dir.is_dir():
                continue
            label = class_dir.name
            for image_path in class_dir.rglob("*"):
                if is_image_file(image_path):
                    records.append(ImageRecord(image_path.resolve(), label, source_name))

    summary.loaded = len(records)
    return records, summary


def scan_yolo_detection(root: Path, source_name: str) -> tuple[list[ImageRecord], SourceSummary]:
    records: list[ImageRecord] = []
    summary = SourceSummary(source=source_name, layout="yolo_detection")
    class_names = parse_yolo_names(root / "data.yaml")
    images_root = root / "images"
    labels_root = root / "labels"

    if not class_names or not images_root.exists() or not labels_root.exists():
        return records, summary

    for image_split_dir in images_root.iterdir():
        if not image_split_dir.is_dir():
            continue
        label_split_dir = labels_root / image_split_dir.name
        for image_path in image_split_dir.rglob("*"):
            if not is_image_file(image_path):
                continue
            label_path = label_split_dir / image_path.relative_to(image_split_dir).with_suffix(".txt")
            class_ids = read_yolo_class_ids(label_path)
            if not class_ids:
                summary.skipped_unlabeled += 1
                continue
            if len(class_ids) > 1:
                summary.skipped_multi_class += 1
                continue
            class_id = next(iter(class_ids))
            if class_id < 0 or class_id >= len(class_names):
                summary.skipped_invalid_class_id += 1
                continue
            records.append(ImageRecord(image_path.resolve(), class_names[class_id], source_name))

    summary.loaded = len(records)
    return records, summary


def scan_flat_darknet(root: Path, source_name: str) -> tuple[list[ImageRecord], SourceSummary]:
    records: list[ImageRecord] = []
    summary = SourceSummary(source=source_name, layout="flat_darknet")
    class_names = parse_darknet_names(root / "_darknet.labels")

    if not class_names:
        return records, summary

    split_dirs = unique_existing_dirs([root / split for split in SPLIT_DIR_NAMES])
    for split_dir in split_dirs:
        for image_path in split_dir.iterdir():
            if not is_image_file(image_path):
                continue
            class_ids = read_yolo_class_ids(image_path.with_suffix(".txt"))
            if not class_ids:
                summary.skipped_unlabeled += 1
                continue
            if len(class_ids) > 1:
                summary.skipped_multi_class += 1
                continue
            class_id = next(iter(class_ids))
            if class_id < 0 or class_id >= len(class_names):
                summary.skipped_invalid_class_id += 1
                continue
            records.append(ImageRecord(image_path.resolve(), class_names[class_id], source_name))

    summary.loaded = len(records)
    return records, summary


def scan_source(root: Path, source_name: str) -> tuple[list[ImageRecord], SourceSummary]:
    root = root.resolve()
    if (root / "data.yaml").exists() and (root / "images").exists() and (root / "labels").exists():
        return scan_yolo_detection(root, source_name)
    if (root / "_darknet.labels").exists():
        return scan_flat_darknet(root, source_name)
    return scan_folder_classification(root, source_name)


def load_all_records(args) -> tuple[list[ImageRecord], list[SourceSummary]]:
    sources = [
        (args.classification_root, "classification"),
        (args.detection_root, "detection"),
        (args.plant100_root, "PlantDiseases100x100"),
    ]
    all_records: list[ImageRecord] = []
    summaries: list[SourceSummary] = []

    for root, source_name in sources:
        if not root.exists():
            summaries.append(SourceSummary(source=source_name, layout="missing"))
            continue
        records, summary = scan_source(root, source_name)
        all_records.extend(records)
        summaries.append(summary)

    return all_records, summaries


def resolve_class_names(records: list[ImageRecord], labels_output: Path) -> list[str]:
    discovered = sorted({record.label for record in records})
    if labels_output.exists():
        try:
            payload = json.loads(labels_output.read_text(encoding="utf-8"))
            previous_classes = payload.get("classes", [])
            if set(previous_classes) == set(discovered):
                return list(previous_classes)
        except (json.JSONDecodeError, OSError):
            pass
    return discovered


def stratified_split(
    records: list[ImageRecord],
    validation_split: float,
    seed: int,
) -> tuple[list[ImageRecord], list[ImageRecord]]:
    rng = random.Random(seed)
    by_label: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        by_label[record.label].append(record)

    train_records: list[ImageRecord] = []
    val_records: list[ImageRecord] = []
    for label_records in by_label.values():
        rng.shuffle(label_records)
        if len(label_records) < 2:
            train_records.extend(label_records)
            continue
        val_count = max(1, int(round(len(label_records) * validation_split)))
        val_count = min(val_count, len(label_records) - 1)
        val_records.extend(label_records[:val_count])
        train_records.extend(label_records[val_count:])

    rng.shuffle(train_records)
    rng.shuffle(val_records)
    return train_records, val_records


class ImagePathDataset:
    def __init__(
        self,
        records: list[ImageRecord],
        class_to_index: dict[str, int],
        num_classes: int,
        image_size: int,
        batch_size: int,
        shuffle: bool,
        seed: int,
    ):
        import keras

        class _Dataset(keras.utils.PyDataset):
            def __init__(self, outer):
                super().__init__()
                self.outer = outer

            def __len__(self):
                return math.ceil(len(self.outer.records) / self.outer.batch_size)

            def __getitem__(self, index):
                return self.outer.get_batch(index)

            def on_epoch_end(self):
                self.outer.on_epoch_end()

        self.records = list(records)
        self.class_to_index = class_to_index
        self.num_classes = num_classes
        self.image_size = image_size
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = random.Random(seed)
        self.keras_dataset = _Dataset(self)
        self.on_epoch_end()

    def __len__(self):
        return len(self.keras_dataset)

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.records)

    def get_batch(self, index):
        start = index * self.batch_size
        batch = self.records[start : start + self.batch_size]
        x = np.empty((len(batch), self.image_size, self.image_size, 3), dtype=np.float32)
        y = np.zeros((len(batch), self.num_classes), dtype=np.float32)

        for row, record in enumerate(batch):
            with Image.open(record.path) as image:
                image = image.convert("RGB")
                image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
                x[row] = np.asarray(image, dtype=np.float32) / 255.0
            y[row, self.class_to_index[record.label]] = 1.0
        return x, y


class TorchImageDataset:
    def __init__(self, records: list[ImageRecord], class_to_index: dict[str, int], image_size: int):
        self.records = list(records)
        self.class_to_index = class_to_index
        self.image_size = image_size

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import torch

        record = self.records[index]
        with Image.open(record.path) as image:
            image = image.convert("RGB")
            image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        target = torch.tensor(self.class_to_index[record.label], dtype=torch.long)
        return tensor, target


def build_torch_classifier(num_classes: int):
    from torch import nn

    class PlantDiseaseCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(128, 256, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.35),
                nn.Linear(256, num_classes),
            )

        def forward(self, inputs):
            return self.classifier(self.features(inputs))

    return PlantDiseaseCNN()


def find_existing_model(args) -> Path | None:
    candidates = []
    if args.existing_model is not None:
        candidates.append(args.existing_model)
    candidates.extend(
        [
            args.output_model,
            BASE_DIR / "dense.h5",
            BASE_DIR / "res.h5",
            BASE_DIR / "xec.h5",
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def freeze_early_layers(model, trainable_tail_layers: int):
    if trainable_tail_layers <= 0:
        for layer in model.layers:
            layer.trainable = False
        return

    freeze_until = max(0, len(model.layers) - trainable_tail_layers)
    for layer in model.layers[:freeze_until]:
        layer.trainable = False
    for layer in model.layers[freeze_until:]:
        layer.trainable = True


def build_new_model(keras, image_size: int, num_classes: int):
    inputs = keras.Input(shape=(image_size, image_size, 3), name="image")
    x = keras.layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPooling2D()(x)
    x = keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPooling2D()(x)
    x = keras.layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPooling2D()(x)
    x = keras.layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.35)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", name="class_predictions")(x)
    return keras.Model(inputs, outputs, name="plant_disease_model_v2")


def output_units(model) -> int | None:
    shape = model.output_shape
    if isinstance(shape, list):
        shape = shape[0]
    if not shape or shape[-1] is None:
        return None
    return int(shape[-1])


def load_weights_safely(model, weights_path: Path) -> tuple[bool, str]:
    try:
        model.load_weights(weights_path)
        return True, "loaded_all_weights"
    except Exception as full_load_error:
        try:
            model.load_weights(weights_path, skip_mismatch=True)
            return True, "loaded_weights_skip_mismatch"
        except TypeError:
            try:
                model.load_weights(weights_path, by_name=True, skip_mismatch=True)
                return True, "loaded_weights_by_name_skip_mismatch"
            except Exception as by_name_error:
                return False, f"{full_load_error}; by_name/skip_mismatch failed: {by_name_error}"
        except Exception as skip_error:
            return False, f"{full_load_error}; skip_mismatch failed: {skip_error}"


def load_or_build_model(args, num_classes: int):
    import keras

    existing_model = find_existing_model(args)
    loaded_weights = False
    if existing_model is None:
        model = build_new_model(keras, args.image_size, num_classes)
        if args.weights_path.exists():
            loaded_weights, load_mode = load_weights_safely(model, args.weights_path)
            if loaded_weights:
                print(f"Loaded weights from: {args.weights_path} ({load_mode})")
            else:
                print(f"Could not load weights from {args.weights_path.name}: {load_mode}")
        if loaded_weights and not args.no_freeze:
            freeze_early_layers(model, args.trainable_tail_layers)
            print(f"Frozen early layers. Training only the last {args.trainable_tail_layers} layers.")
            return model, "fine_tune_loaded_weights"
        print("No compatible existing Keras model found. Training model_v2 from scratch.")
        return model, "scratch"

    try:
        model = keras.models.load_model(existing_model, compile=False)
    except Exception as exc:
        print(f"Existing model found but could not be loaded ({existing_model.name}): {exc}")
        model = build_new_model(keras, args.image_size, num_classes)
        if args.weights_path.exists():
            loaded_weights, load_mode = load_weights_safely(model, args.weights_path)
            if loaded_weights:
                print(f"Loaded weights from: {args.weights_path} ({load_mode})")
                if not args.no_freeze:
                    freeze_early_layers(model, args.trainable_tail_layers)
                    print(f"Frozen early layers. Training only the last {args.trainable_tail_layers} layers.")
                return model, "fine_tune_loaded_weights"
        print("Training model_v2 from scratch instead.")
        return model, "scratch_load_failed"

    loaded_units = output_units(model)
    if loaded_units == num_classes:
        print(f"Fine-tuning existing model: {existing_model}")
        if not args.no_freeze:
            freeze_early_layers(model, args.trainable_tail_layers)
            print(f"Frozen early layers. Training only the last {args.trainable_tail_layers} layers.")
        return model, "fine_tune"

    try:
        print("Output layer mismatch detected:")
        print(f"- model.output_shape: {model.output_shape}")
        print(f"- num_classes: {num_classes}")
        base_output = model.layers[-2].output
        outputs = keras.layers.Dense(num_classes, activation="softmax", name="class_predictions_v2")(base_output)
        updated_model = keras.Model(model.input, outputs, name="plant_disease_model_v2")
        print(
            f"Existing model has {loaded_units} output classes, but combined data has {num_classes}. "
            "Replaced the final classifier layer and fine-tuning the remaining network."
        )
        if not args.no_freeze:
            freeze_early_layers(updated_model, args.trainable_tail_layers)
            print(f"Frozen early layers. Training only the last {args.trainable_tail_layers} layers.")
        return updated_model, "fine_tune_replaced_head"
    except Exception as exc:
        print(f"Could not adapt existing model head: {exc}")
        print("Training model_v2 from scratch instead.")
        return build_new_model(keras, args.image_size, num_classes), "scratch_head_mismatch"


def print_dataset_summary(
    records: list[ImageRecord],
    summaries: list[SourceSummary],
    train_records: list[ImageRecord],
    val_records: list[ImageRecord],
    alias_counts: Counter,
    dedupe_summary: DedupeSummary,
):
    print("\n=== DETECTION SOURCE CHECK ===")
    for summary in summaries:
        if summary.layout in {"yolo_detection", "flat_darknet"}:
            print(
                f"{summary.source}: {summary.layout}; converted only images with exactly one unique YOLO class id."
            )
            print(
                f"{summary.source}: loaded={summary.loaded}, "
                f"skipped_unlabeled={summary.skipped_unlabeled}, "
                f"skipped_multi_class={summary.skipped_multi_class}, "
                f"skipped_invalid_class_id={summary.skipped_invalid_class_id}"
            )

    print("\nImages loaded by source:")
    for summary in summaries:
        print(f"- {summary.source}: {summary.loaded} images ({summary.layout})")
        skipped = summary.skipped_unlabeled + summary.skipped_multi_class + summary.skipped_invalid_class_id
        if skipped:
            print(
                f"  skipped: {skipped} "
                f"(unlabeled={summary.skipped_unlabeled}, "
                f"multi_class={summary.skipped_multi_class}, "
                f"invalid_class_id={summary.skipped_invalid_class_id})"
            )

    if alias_counts:
        print("\nLabel aliases applied:")
        for alias, count in alias_counts.items():
            print(f"- {alias}: {count}")

    print("\nDuplicate filtering:")
    print(f"- kept images: {dedupe_summary.kept}")
    print(f"- removed exact duplicates with same label: {dedupe_summary.removed_exact_duplicates}")
    print(f"- skipped duplicate images with conflicting labels: {dedupe_summary.skipped_conflicting_duplicates}")

    print("\n=== DATASET INFO ===")
    num_classes = len(set(record.label for record in records))
    print(f"Number of classes: {num_classes}")
    print(f"Train samples: {len(train_records)}")
    print(f"Validation samples: {len(val_records)}")
    print(f"Random baseline accuracy: {1 / max(num_classes, 1):.4f}")

    print(f"\nCombined images loaded: {len(records)}")
    print(f"Training images after shuffle/split: {len(train_records)}")
    print(f"Validation images after shuffle/split: {len(val_records)}")
    print(f"Total classes: {len(set(record.label for record in records))}")

    print("\nTop class counts:")
    for label, count in Counter(record.label for record in records).most_common(20):
        print(f"- {label}: {count}")


def print_model_config(model, num_classes: int, learning_rate: float):
    print("\n=== MODEL CONFIG ===")
    print(f"model.output_shape: {model.output_shape}")
    print(f"num_classes: {num_classes}")
    print(f"Total layers: {len(model.layers)}")
    print(f"Trainable layers: {sum(layer.trainable for layer in model.layers)}")
    print(f"Learning rate: {learning_rate}")
    print("Model will be compiled after freezing/head changes, so optimizer state is reset.")


def print_torch_model_config(model, num_classes: int, learning_rate: float):
    trainable_modules = sum(any(parameter.requires_grad for parameter in module.parameters(recurse=False)) for module in model.modules())
    total_modules = sum(1 for _ in model.modules())
    print("\n=== MODEL CONFIG ===")
    print(f"model.output_shape: (None, {num_classes})")
    print(f"num_classes: {num_classes}")
    print(f"Total layers/modules: {total_modules}")
    print(f"Trainable layers/modules: {trainable_modules}")
    print(f"Learning rate: {learning_rate}")
    print("PyTorch optimizer is created after freezing/head changes, so optimizer state is reset.")


def effective_learning_rate(args, mode: str) -> float:
    if mode.startswith("fine_tune") and args.learning_rate > 1e-4:
        print(
            f"Fine-tuning learning rate {args.learning_rate} is high; using 0.0001 to protect pretrained features."
        )
        return 1e-4
    return args.learning_rate


def compute_class_weights(
    records: list[ImageRecord],
    class_names: list[str],
    power: float,
    max_weight: float,
) -> tuple[list[float], dict[str, int]]:
    counts = Counter(record.label for record in records)
    max_count = max(counts.values()) if counts else 1
    raw_weights = []
    for class_name in class_names:
        count = max(counts.get(class_name, 0), 1)
        weight = (max_count / count) ** power
        raw_weights.append(min(weight, max_weight))

    mean_weight = sum(raw_weights) / max(len(raw_weights), 1)
    normalized_weights = [weight / mean_weight for weight in raw_weights]
    return normalized_weights, {class_name: counts.get(class_name, 0) for class_name in class_names}


def print_balance_config(args, class_names: list[str], class_weights: list[float], class_counts: dict[str, int]):
    print("\n=== BALANCE CONFIG ===")
    print(f"Strategy: {args.balance_strategy}")
    print(f"Class weight power: {args.class_weight_power}")
    print(f"Max class weight cap: {args.max_class_weight}")
    if args.balance_strategy == "none":
        return

    weighted_rows = [
        (class_weights[index], class_counts[class_name], class_name)
        for index, class_name in enumerate(class_names)
    ]
    weighted_rows.sort(reverse=True)
    print("Highest class weights:")
    for weight, count, class_name in weighted_rows[:10]:
        print(f"- {class_name}: weight={weight:.3f}, train_count={count}")


def save_metadata(
    args,
    class_names,
    summaries,
    train_records,
    val_records,
    mode,
    alias_counts,
    dedupe_summary,
    learning_rate,
    balance_payload=None,
):
    args.labels_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)

    labels_payload = {
        "classes": class_names,
        "num_classes": len(class_names),
        "image_size": args.image_size,
        "normalization": "pixel values scaled to [0, 1]",
        "loss": "categorical_crossentropy",
        "model_path": str(args.output_model.resolve()),
    }
    args.labels_output.write_text(json.dumps(labels_payload, indent=2), encoding="utf-8")

    manifest = {
        "sources": [summary.__dict__ for summary in summaries],
        "combined_images": len(train_records) + len(val_records),
        "train_images": len(train_records),
        "validation_images": len(val_records),
        "classes": class_names,
        "training_mode": mode,
        "frozen_early_layers": not args.no_freeze and mode.startswith("fine_tune"),
        "trainable_tail_layers": args.trainable_tail_layers,
        "learning_rate": learning_rate,
        "balance": balance_payload or {"strategy": "none"},
        "label_aliases_applied": dict(alias_counts),
        "dedupe": dedupe_summary.__dict__,
        "output_model": str(args.output_model.resolve()),
        "labels_output": str(args.labels_output.resolve()),
    }
    args.manifest_output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def classification_report_from_confusion(confusion: np.ndarray, class_names: list[str]) -> dict[str, object]:
    per_class = {}
    total = int(confusion.sum())
    correct = int(np.trace(confusion))
    weighted_precision = 0.0
    weighted_recall = 0.0
    weighted_f1 = 0.0
    macro_precision = 0.0
    macro_recall = 0.0
    macro_f1 = 0.0

    for index, class_name in enumerate(class_names):
        tp = int(confusion[index, index])
        fp = int(confusion[:, index].sum() - tp)
        fn = int(confusion[index, :].sum() - tp)
        support = int(confusion[index, :].sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[class_name] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": support,
        }
        macro_precision += precision
        macro_recall += recall
        macro_f1 += f1
        weighted_precision += precision * support
        weighted_recall += recall * support
        weighted_f1 += f1 * support

    class_count = max(len(class_names), 1)
    return {
        "accuracy": correct / total if total else 0.0,
        "macro_avg": {
            "precision": macro_precision / class_count,
            "recall": macro_recall / class_count,
            "f1_score": macro_f1 / class_count,
            "support": total,
        },
        "weighted_avg": {
            "precision": weighted_precision / total if total else 0.0,
            "recall": weighted_recall / total if total else 0.0,
            "f1_score": weighted_f1 / total if total else 0.0,
            "support": total,
        },
        "per_class": per_class,
    }


def print_classification_report(report: dict[str, object]):
    print("\n=== CLASSIFICATION REPORT ===")
    print(f"{'class':35s} {'precision':>10s} {'recall':>10s} {'f1':>10s} {'support':>10s}")
    for class_name, metrics in report["per_class"].items():
        print(
            f"{class_name[:35]:35s} "
            f"{metrics['precision']:10.4f} "
            f"{metrics['recall']:10.4f} "
            f"{metrics['f1_score']:10.4f} "
            f"{metrics['support']:10d}"
        )
    print(f"\naccuracy: {report['accuracy']:.4f}")
    print(
        "macro avg: "
        f"precision={report['macro_avg']['precision']:.4f} "
        f"recall={report['macro_avg']['recall']:.4f} "
        f"f1={report['macro_avg']['f1_score']:.4f}"
    )
    print(
        "weighted avg: "
        f"precision={report['weighted_avg']['precision']:.4f} "
        f"recall={report['weighted_avg']['recall']:.4f} "
        f"f1={report['weighted_avg']['f1_score']:.4f}"
    )


def print_top_confusions(confusion: np.ndarray, class_names: list[str], limit: int = 15):
    pairs = []
    for true_index, true_name in enumerate(class_names):
        for pred_index, pred_name in enumerate(class_names):
            if true_index == pred_index:
                continue
            count = int(confusion[true_index, pred_index])
            if count:
                pairs.append((count, true_name, pred_name))
    pairs.sort(reverse=True)

    print("\n=== TOP CONFUSIONS ===")
    if not pairs:
        print("No off-diagonal validation confusions.")
        return
    for count, true_name, pred_name in pairs[:limit]:
        print(f"- {true_name} -> {pred_name}: {count}")


def evaluate_saved_torch_model(args, class_names, val_records):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    if not args.output_model.exists():
        raise SystemExit(f"Cannot evaluate because model file does not exist: {args.output_model}")

    checkpoint = torch.load(args.output_model, map_location="cpu")
    model_classes = checkpoint.get("classes") or class_names
    if set(model_classes) != set(class_names):
        raise SystemExit("Saved model classes do not match the current validation dataset labels.")

    class_to_index = {class_name: index for index, class_name in enumerate(model_classes)}
    model = build_torch_classifier(len(model_classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    loader = DataLoader(
        TorchImageDataset(val_records, class_to_index, args.image_size),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    criterion = nn.CrossEntropyLoss()
    confusion = np.zeros((len(model_classes), len(model_classes)), dtype=np.int64)
    total_loss = 0.0
    total_seen = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            predictions = outputs.argmax(dim=1)
            total_loss += loss.item() * inputs.size(0)
            total_seen += inputs.size(0)
            for true_index, pred_index in zip(targets.cpu().numpy(), predictions.cpu().numpy()):
                confusion[int(true_index), int(pred_index)] += 1

    y_true_distribution = {
        model_classes[index]: int(confusion[index, :].sum())
        for index in range(len(model_classes))
    }
    report = classification_report_from_confusion(confusion, model_classes)
    report["validation_loss"] = total_loss / max(total_seen, 1)

    print("\n=== VALIDATION CLASS DISTRIBUTION ===")
    for class_name, count in sorted(y_true_distribution.items(), key=lambda item: item[1], reverse=True):
        print(f"- {class_name}: {count}")

    print_classification_report(report)
    print_top_confusions(confusion, model_classes)

    args.classification_report_output.parent.mkdir(parents=True, exist_ok=True)
    args.confusion_matrix_output.parent.mkdir(parents=True, exist_ok=True)
    args.classification_report_output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.confusion_matrix_output.write_text(
        json.dumps(
            {
                "classes": model_classes,
                "matrix": confusion.tolist(),
                "rows": "true labels",
                "columns": "predicted labels",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nValidation loss: {report['validation_loss']:.4f}")
    print(f"Saved classification report to: {args.classification_report_output}")
    print(f"Saved confusion matrix to: {args.confusion_matrix_output}")


def train_torch_model(args, class_names, class_to_index, train_records, val_records, summaries, alias_counts, dedupe_summary):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, WeightedRandomSampler

    def load_torch_checkpoint(model):
        candidate = args.output_model
        if not candidate.exists() or candidate.suffix.lower() not in {".pkl", ".pt", ".pth"}:
            return "scratch"
        checkpoint = torch.load(candidate, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint)
        classes = checkpoint.get("classes", [])
        if classes and len(classes) != len(class_names):
            compatible_state = {
                key: value
                for key, value in state_dict.items()
                if not key.startswith("classifier.2.")
            }
            model.load_state_dict(compatible_state, strict=False)
            print(
                f"Existing torch model has {len(classes)} classes, but combined data has {len(class_names)}. "
                "Loaded matching weights and rebuilt the final classifier layer."
            )
            return "fine_tune_replaced_head"
        model.load_state_dict(state_dict, strict=False)
        print(f"Fine-tuning existing torch model: {candidate}")
        return "fine_tune"

    def freeze_for_fine_tuning(model, mode):
        if args.no_freeze or not mode.startswith("fine_tune"):
            return
        modules = [module for module in model.children()]
        freeze_until = max(0, len(modules) - args.trainable_tail_layers)
        for module in modules[:freeze_until]:
            for parameter in module.parameters():
                parameter.requires_grad = False
        for module in modules[freeze_until:]:
            for parameter in module.parameters():
                parameter.requires_grad = True
        print(f"Frozen early modules. Training only the last {args.trainable_tail_layers} top-level modules.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_torch_classifier(len(class_names))
    mode = load_torch_checkpoint(model)
    freeze_for_fine_tuning(model, mode)
    learning_rate = effective_learning_rate(args, mode)
    print_torch_model_config(model, len(class_names), learning_rate)
    print(f"Device: {device}")

    model.to(device)
    class_weights, class_counts = compute_class_weights(
        train_records,
        class_names,
        args.class_weight_power,
        args.max_class_weight,
    )
    print_balance_config(args, class_names, class_weights, class_counts)

    sampler = None
    shuffle_train = True
    if args.balance_strategy == "weighted-sampler":
        sample_weights = [
            class_weights[class_to_index[record.label]]
            for record in train_records
        ]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        shuffle_train = False

    train_loader = DataLoader(
        TorchImageDataset(train_records, class_to_index, args.image_size),
        batch_size=args.batch_size,
        shuffle=shuffle_train,
        sampler=sampler,
        num_workers=0,
    )
    val_loader = DataLoader(
        TorchImageDataset(val_records, class_to_index, args.image_size),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    loss_weights = None
    if args.balance_strategy == "weighted-loss":
        loss_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=loss_weights)
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
    )
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    best_val_accuracy = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_seen = 0
        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)
            train_correct += (outputs.argmax(dim=1) == targets).sum().item()
            train_seen += inputs.size(0)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_seen = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
                val_correct += (outputs.argmax(dim=1) == targets).sum().item()
                val_seen += inputs.size(0)

        epoch_summary = {
            "epoch": epoch,
            "train_loss": train_loss / max(train_seen, 1),
            "train_accuracy": train_correct / max(train_seen, 1),
            "val_loss": val_loss / max(val_seen, 1),
            "val_accuracy": val_correct / max(val_seen, 1),
        }
        history.append(epoch_summary)
        print(
            f"Epoch {epoch}/{args.epochs} "
            f"train_loss={epoch_summary['train_loss']:.4f} "
            f"train_acc={epoch_summary['train_accuracy']:.4f} "
            f"val_loss={epoch_summary['val_loss']:.4f} "
            f"val_acc={epoch_summary['val_accuracy']:.4f}"
        )

        if epoch_summary["val_accuracy"] > best_val_accuracy:
            best_val_accuracy = epoch_summary["val_accuracy"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "framework": "torch",
            "model_name": "PlantDiseaseCNN",
            "image_size": args.image_size,
            "classes": class_names,
            "state_dict": model.cpu().state_dict(),
            "history": history,
            "balance_strategy": args.balance_strategy,
        },
        args.output_model,
    )
    balance_payload = {
        "strategy": args.balance_strategy,
        "class_weight_power": args.class_weight_power,
        "max_class_weight": args.max_class_weight,
        "class_weights": {
            class_name: class_weights[index]
            for index, class_name in enumerate(class_names)
        },
        "train_class_counts": class_counts,
    }
    save_metadata(
        args,
        class_names,
        summaries,
        train_records,
        val_records,
        mode,
        alias_counts,
        dedupe_summary,
        learning_rate,
        balance_payload,
    )

    print(f"\nSaved updated model to: {args.output_model}")
    print(f"Saved labels to: {args.labels_output}")
    print(f"Saved manifest to: {args.manifest_output}")
    evaluate_saved_torch_model(args, class_names, val_records)


def main():
    args = parse_args()
    if args.output_model is None:
        args.output_model = BASE_DIR / ("model_v2.pth" if args.framework == "torch" else "model_v2.h5")
    if not 0 < args.validation_split < 1:
        raise SystemExit("--validation-split must be between 0 and 1.")

    records, summaries = load_all_records(args)
    if not records:
        raise SystemExit("No images were loaded from the configured dataset folders.")

    aliases = load_label_aliases(args)
    records, alias_counts = apply_label_aliases(records, aliases)
    if args.no_dedupe:
        dedupe_summary = DedupeSummary(kept=len(records))
    else:
        records, dedupe_summary = dedupe_records(records)

    class_names = resolve_class_names(records, args.labels_output)
    class_to_index = {class_name: index for index, class_name in enumerate(class_names)}
    train_records, val_records = stratified_split(records, args.validation_split, args.seed)
    print_dataset_summary(records, summaries, train_records, val_records, alias_counts, dedupe_summary)

    if args.dry_run:
        print("\nDry run complete. No model was trained or saved.")
        return

    if args.eval_only:
        if args.framework != "torch":
            raise SystemExit("--eval-only currently supports the PyTorch checkpoint path.")
        evaluate_saved_torch_model(args, class_names, val_records)
        return

    if args.framework == "torch":
        train_torch_model(args, class_names, class_to_index, train_records, val_records, summaries, alias_counts, dedupe_summary)
        return

    train_dataset = ImagePathDataset(
        train_records,
        class_to_index,
        len(class_names),
        args.image_size,
        args.batch_size,
        shuffle=True,
        seed=args.seed,
    ).keras_dataset
    val_dataset = ImagePathDataset(
        val_records,
        class_to_index,
        len(class_names),
        args.image_size,
        args.batch_size,
        shuffle=False,
        seed=args.seed,
    ).keras_dataset

    model, mode = load_or_build_model(args, len(class_names))
    learning_rate = effective_learning_rate(args, mode)
    print_model_config(model, len(class_names), learning_rate)

    import keras

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
    ]
    model.fit(train_dataset, validation_data=val_dataset, epochs=args.epochs, callbacks=callbacks)

    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output_model)
    save_metadata(args, class_names, summaries, train_records, val_records, mode, alias_counts, dedupe_summary, learning_rate)

    print(f"\nSaved updated model to: {args.output_model}")
    print(f"Saved labels to: {args.labels_output}")
    print(f"Saved manifest to: {args.manifest_output}")


if __name__ == "__main__":
    main()
