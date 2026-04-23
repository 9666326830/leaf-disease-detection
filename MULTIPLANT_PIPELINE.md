# Multi-Plant Pipeline

This project is now wired to use modern multi-plant artifacts when they exist:

- `models/classifier.pt`
- `models/detector.pt`
- `artifacts/classifier_labels.json`
- `artifacts/detector_labels.json`

If those files are missing, the app falls back to the old apple-only demo models.

## 1. Classification dataset layout

Store classification images like this:

```text
datasets/classification/
  train/
    Tomato Early Blight/
    Tomato Healthy/
    Potato Late Blight/
  val/
    Tomato Early Blight/
    Tomato Healthy/
    Potato Late Blight/
  test/
    Tomato Early Blight/
    Tomato Healthy/
    Potato Late Blight/
```

## 2. Detection dataset layout

Store YOLO detection data like this:

```text
datasets/detection/
  images/
    train/
    val/
    test/
  labels/
    train/
    val/
    test/
```

## 3. Merge data, generate labels, and write dataset metadata

If your new datasets are already copied into `datasets/classification` and `datasets/detection`, run:

```powershell
python scripts/prepare_multiplant_dataset.py
```

If your real multi-plant datasets live somewhere else, you can merge them directly into `datasets/` first and generate metadata in the same command:

```powershell
python scripts/prepare_multiplant_dataset.py `
  --classification-source path\to\classification_dataset `
  --detection-source path\to\yolo_dataset
```

Flat Darknet-style detection datasets are also supported when they have this shape:

```text
source_dataset/
  _darknet.labels
  train/
    image_001.jpg
    image_001.txt
  test/
    image_002.jpg
    image_002.txt
```

For these sources, you can also derive a classification dataset from images whose labels contain exactly one unique class:

```powershell
python scripts/prepare_multiplant_dataset.py `
  --detection-source datasets\PlantDiseases100x100 `
  --derive-classification-from-detection
```

Notes:

- repeat `--classification-source` or `--detection-source` to merge multiple sources
- the script uses hardlinks by default, so it usually does not duplicate storage
- add `--mode copy` if hardlinks are not suitable on your machine
- do not merge detector datasets with different class maps into the same `datasets/detection` folder; prepare a clean detection root first, otherwise YOLO class IDs will point to the wrong labels

This writes:

- `artifacts/classifier_labels.json`
- `artifacts/detector_labels.json` if the YOLO layout exists
- `datasets/detection/data.yaml` if the YOLO layout exists
- `artifacts/dataset_manifest.json`

## Optional: bootstrap your current apple data into the new layout

If you want a starter baseline from the dataset already in this repo:

```powershell
python scripts/bootstrap_legacy_dataset.py
```

By default it uses hardlinks so it does not duplicate file storage.

## 4. Train the classifier

```powershell
python scripts/train_classifier.py --data-root datasets/classification --model-name resnet18 --epochs 10
```

Optional:

- add `--pretrained` to use torchvision pretrained weights when available
- use `--model-name efficientnet_b0` or `mobilenet_v3_small`

## 5. Train the detector

```powershell
python scripts/train_detector.py --data datasets/detection/data.yaml --model yolov8n.yaml --epochs 50
```

Notes:

- `yolov8n.yaml` trains from scratch and avoids downloading base weights
- you can pass a local `.pt` file instead if you want fine-tuning

## 6. Run the app

After training, the Flask app will automatically prefer the new artifacts in `models/`.
