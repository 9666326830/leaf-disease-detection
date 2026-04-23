from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import yaml


BASE_DIR = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".yolo_config"))


class SequentialThreadPool:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def imap(self, func, iterable):
        for item in iterable:
            yield func(item)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a multi-plant YOLO detector.")
    parser.add_argument("--data", type=Path, default=BASE_DIR / "datasets" / "detection" / "data.yaml")
    parser.add_argument(
        "--model",
        default="yolov8n.yaml",
        help="YOLO model config or weights. Use .yaml to train from scratch or .pt to fine-tune.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", type=Path, default=BASE_DIR / "runs" / "detection")
    parser.add_argument("--name", default="multiplant")
    parser.add_argument("--output-model", type=Path, default=BASE_DIR / "models" / "detector.pt")
    parser.add_argument(
        "--labels-output",
        type=Path,
        default=BASE_DIR / "artifacts" / "detector_labels.json",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=BASE_DIR / "artifacts" / "detector_training_summary.json",
    )
    return parser.parse_args()


def parse_detector_classes(data_yaml: Path) -> list[str]:
    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = payload.get("names", [])
    if isinstance(names, dict):
        return [name for _, name in sorted(names.items(), key=lambda item: int(item[0]))]
    return list(names)


def main():
    args = parse_args()
    if not args.data.exists():
        raise SystemExit(f"Detection data YAML not found: {args.data}")

    from ultralytics import YOLO
    import ultralytics.data.dataset as dataset_module

    dataset_module.ThreadPool = SequentialThreadPool

    model = YOLO(str(args.model))
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        project=str(args.project),
        name=args.name,
    )

    save_dir = Path(getattr(results, "save_dir", args.project / args.name))
    best_path = save_dir / "weights" / "best.pt"
    if hasattr(model, "trainer") and getattr(model.trainer, "best", None):
        best_path = Path(model.trainer.best)
    if not best_path.exists():
        raise SystemExit(f"Training completed but best weights were not found at {best_path}")

    classes = parse_detector_classes(args.data)
    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    args.labels_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(best_path, args.output_model)
    args.labels_output.write_text(
        json.dumps({"classes": classes, "num_classes": len(classes)}, indent=2),
        encoding="utf-8",
    )
    args.summary_output.write_text(
        json.dumps(
            {
                "source_best_weights": str(best_path.resolve()),
                "exported_model": str(args.output_model.resolve()),
                "data_yaml": str(args.data.resolve()),
                "classes": classes,
                "epochs": args.epochs,
                "imgsz": args.imgsz,
                "batch": args.batch,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Saved detector weights to {args.output_model}")
    print(f"Saved detector labels to {args.labels_output}")


if __name__ == "__main__":
    main()
