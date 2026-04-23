from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


BASE_DIR = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Train a multi-plant image classifier.")
    parser.add_argument("--data-root", type=Path, default=BASE_DIR / "datasets" / "classification")
    parser.add_argument("--output-model", type=Path, default=BASE_DIR / "models" / "classifier.pt")
    parser.add_argument(
        "--labels-output",
        type=Path,
        default=BASE_DIR / "artifacts" / "classifier_labels.json",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=BASE_DIR / "artifacts" / "classifier_training_summary.json",
    )
    parser.add_argument("--model-name", default="resnet18", choices=["resnet18", "resnet50", "efficientnet_b0", "mobilenet_v3_small"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pretrained", action="store_true", help="Use torchvision pretrained weights if available.")
    return parser.parse_args()


def resolve_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_model(model_name: str, num_classes: int, pretrained: bool):
    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    if model_name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model
    raise ValueError(f"Unsupported classifier architecture: {model_name}")


def create_dataloaders(data_root: Path, image_size: int, batch_size: int, num_workers: int):
    train_dir = data_root / "train"
    val_dir = data_root / "val"
    test_dir = data_root / "test"

    if not train_dir.exists() or not val_dir.exists():
        raise ValueError(f"Expected train/ and val/ folders inside {data_root}")

    train_tfms = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
        ]
    )
    eval_tfms = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )

    train_ds = datasets.ImageFolder(train_dir, transform=train_tfms)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_tfms)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tfms) if test_dir.exists() else None

    if train_ds.classes != val_ds.classes:
        raise ValueError("train/ and val/ class folders do not match.")
    if test_ds is not None and train_ds.classes != test_ds.classes:
        raise ValueError("train/ and test/ class folders do not match.")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = None
    if test_ds is not None:
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_ds.classes, train_loader, val_loader, test_loader


def run_epoch(model, loader, criterion, device, optimizer=None):
    is_training = optimizer is not None
    model.train(mode=is_training)
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            if is_training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        predictions = outputs.argmax(dim=1)
        total_correct += (predictions == targets).sum().item()
        total_examples += inputs.size(0)

    return {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": total_correct / max(total_examples, 1),
    }


def evaluate(model, loader, criterion, device):
    if loader is None:
        return None
    return run_epoch(model, loader, criterion, device, optimizer=None)


def main():
    args = parse_args()
    device = resolve_device(args.device)

    classes, train_loader, val_loader, test_loader = create_dataloaders(
        args.data_root,
        args.image_size,
        args.batch_size,
        args.num_workers,
    )
    model = build_model(args.model_name, len(classes), args.pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    best_state = copy.deepcopy(model.state_dict())
    best_val_accuracy = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_metrics = evaluate(model, val_loader, criterion, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
            }
        )
        print(
            f"Epoch {epoch}/{args.epochs} "
            f"train_acc={train_metrics['accuracy']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f}"
        )

        if val_metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = val_metrics["accuracy"]
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, criterion, device)

    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    args.labels_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_name": args.model_name,
        "image_size": args.image_size,
        "classes": classes,
        "state_dict": model.cpu().state_dict(),
    }
    torch.save(checkpoint, args.output_model)

    labels_payload = {
        "classes": classes,
        "num_classes": len(classes),
        "model_name": args.model_name,
        "image_size": args.image_size,
    }
    args.labels_output.write_text(json.dumps(labels_payload, indent=2), encoding="utf-8")

    summary = {
        "model_name": args.model_name,
        "image_size": args.image_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "device": device,
        "best_val_accuracy": best_val_accuracy,
        "test_metrics": test_metrics,
        "history": history,
        "output_model": str(args.output_model.resolve()),
    }
    args.summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved classifier checkpoint to {args.output_model}")
    print(f"Saved class labels to {args.labels_output}")


if __name__ == "__main__":
    main()
