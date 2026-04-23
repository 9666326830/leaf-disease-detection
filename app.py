from __future__ import annotations

import io
import json
import logging
import os
import random
import sqlite3
import smtplib
import time
from email.message import EmailMessage
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, UnidentifiedImageError
from flask import Flask, Response, g, jsonify, redirect, render_template, request, session, url_for
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from services.disease_info import get_disease_info
from services.language_service import LANGUAGES, build_advisory_text, language_code
from services.voice_service import generate_audio
from services.weather_service import get_weather


BASE_DIR = Path(__file__).resolve().parent
try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass

MODELS_DIR = BASE_DIR / "models"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
AUDIO_FOLDER = BASE_DIR / "static" / "audio"
DETECTION_OUTPUT = BASE_DIR / "static" / "image0.jpg"
CLASSIFIER_MODEL_PATH = MODELS_DIR / "classifier.pt"
MODEL_V2_PTH_CLASSIFIER_MODEL_PATH = BASE_DIR / "model_v2.pth"
MODEL_V2_PKL_CLASSIFIER_MODEL_PATH = BASE_DIR / "model_v2.pkl"
DETECTOR_MODEL_PATH = MODELS_DIR / "detector.pt"
CLASSIFIER_LABELS_PATH = ARTIFACTS_DIR / "classifier_labels.json"
MODEL_V2_LABELS_PATH = ARTIFACTS_DIR / "model_v2_labels.json"
DETECTOR_LABELS_PATH = ARTIFACTS_DIR / "detector_labels.json"
LEGACY_CLASSIFIER_MODEL_PATH = BASE_DIR / "dense.h5"
LEGACY_DETECTOR_MODEL_PATH = BASE_DIR / "best.pt"
DATABASE_PATH = BASE_DIR / "signup.db"

PROJECT_TITLE = "Plant Leaf Disease Detection"
PROJECT_TAGLINE = "Plant Leaf Disease Detection Using Deep Learning"
PROJECT_DESCRIPTION = (
    "This application uses deep learning to analyze leaf images for disease "
    "classification and detection."
)
MODEL_SCOPE_NOTE = (
    "This app is ready for a real multi-plant training pipeline. Train and "
    "export modern artifacts into models/classifier.pt and models/detector.pt "
    "to replace the legacy apple-only demo models."
)
CLASSIFICATION_LABELS = [
    "Apple Scab",
    "Apple Black Rot",
    "Apple Cedar Rust",
    "Healthy",
]
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-key-change-me")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

MAIL_USERNAME = os.getenv("MAIL_USERNAME")
MAIL_PASSWORD = os.getenv("MAIL_PASSWORD")

# Keep Ultralytics writes inside the project workspace.
os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".yolo_config"))
# Prefer a backend that can exist on Python 3.14 if Keras is available.
os.environ.setdefault("KERAS_BACKEND", "torch")

for directory in (UPLOAD_FOLDER, AUDIO_FOLDER, MODELS_DIR, ARTIFACTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

CLASSIFIER_STATE = {
    "attempted": False,
    "model": None,
    "backend": None,
    "classes": CLASSIFICATION_LABELS,
    "image_size": 224,
    "error": None,
}
DETECTOR_STATE = {
    "attempted": False,
    "model": None,
    "backend": None,
    "classes": CLASSIFICATION_LABELS,
    "error": None,
}


@app.before_request
def start_request_timer():
    g.request_started_at = time.perf_counter()


@app.after_request
def log_request_timing(response):
    started_at = getattr(g, "request_started_at", None)
    if started_at is not None:
        elapsed = time.perf_counter() - started_at
        logger.info(
            "[PERF] %s %s status=%s duration=%.2fs",
            request.method,
            request.path,
            response.status_code,
            elapsed,
        )
    return response


@app.errorhandler(RequestEntityTooLarge)
def handle_large_upload(_error):
    max_mb = MAX_UPLOAD_BYTES / (1024 * 1024)
    return render_template(
        "result.html",
        pred_output=f"Uploaded file is too large. Maximum allowed size is {max_mb:.1f} MB.",
        img_src=None,
    ), 413


@app.context_processor
def inject_project_content():
    return {
        "project_title": PROJECT_TITLE,
        "project_tagline": PROJECT_TAGLINE,
        "project_description": PROJECT_DESCRIPTION,
        "model_scope_note": MODEL_SCOPE_NOTE,
        "supported_languages": list(LANGUAGES.keys()),
    }


def get_db_connection():
    return sqlite3.connect(DATABASE_PATH)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_json_file(path: Path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_uploaded_file(file_storage) -> tuple[Optional[Path], Optional[str], Optional[str]]:
    if file_storage is None or not file_storage.filename:
        return None, None, "Please choose an image file first."
    if not allowed_file(file_storage.filename):
        return None, None, "Only PNG, JPG, and JPEG files are supported."

    safe_name = secure_filename(file_storage.filename)
    if not safe_name:
        return None, None, "Invalid upload filename."
    filename = f"{random.randint(100000, 999999)}_{safe_name}"
    file_path = UPLOAD_FOLDER / filename
    file_storage.save(file_path)
    return file_path, filename, None


def format_classifier_error(exc: Exception) -> str:
    message = str(exc)
    if "cannot contain character `/" in message or "cannot contain character `/`" in message:
        return (
            "The legacy dense.h5 classifier was saved with TensorFlow-era layer names "
            "and is not directly compatible with Keras 3 on Python 3.14. "
            "Run it in a Python 3.11 + TensorFlow environment or export a new model."
        )
    return f"Classifier load failed: {message}"


def format_detector_error(exc: Exception) -> str:
    message = str(exc)
    if "YOLOv5 model" in message:
        return (
            "The current best.pt file is a legacy YOLOv5 checkpoint and is not forward-"
            "compatible with the installed Ultralytics runtime. Use a yolov5-compatible "
            "runtime or export new weights."
        )
    return f"Detector load failed: {message}"


def build_torch_classifier(model_name: str, num_classes: int):
    import torch.nn as nn
    from torchvision import models

    model_name = model_name.lower()
    if model_name in {"plantdiseasecnn", "plant_disease_cnn"}:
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
    if model_name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_name == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    if model_name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model
    raise ValueError(f"Unsupported classifier architecture: {model_name}")


def resolve_modern_classifier_path() -> Path | None:
    for path in (CLASSIFIER_MODEL_PATH, MODEL_V2_PTH_CLASSIFIER_MODEL_PATH, MODEL_V2_PKL_CLASSIFIER_MODEL_PATH):
        if path.exists():
            return path
    return None


def torch_output_class_count(model) -> int | None:
    import torch.nn as nn

    if hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
        return int(model.fc.out_features)
    for module in reversed(list(model.modules())):
        if isinstance(module, nn.Linear):
            return int(module.out_features)
    return None


def log_process_memory(context: str):
    try:
        import psutil

        memory_mb = psutil.Process().memory_info().rss / (1024**2)
        logger.info("[MEM] %s rss=%.2fMB", context, memory_mb)
    except ImportError:
        logger.debug("psutil is not installed; skipping memory log.")


def load_torch_classifier_bundle():
    import torch

    model_path = resolve_modern_classifier_path()
    if model_path is None:
        raise FileNotFoundError("No modern PyTorch classifier checkpoint was found.")

    checkpoint = torch.load(model_path, map_location="cpu")
    classes = checkpoint.get("classes") or CLASSIFICATION_LABELS
    model_name = checkpoint.get("model_name", "resnet18")
    image_size = int(checkpoint.get("image_size", 224))
    state_dict = checkpoint["state_dict"]

    model = build_torch_classifier(model_name, len(classes))
    model.load_state_dict(state_dict)
    model.eval()

    labels_path = MODEL_V2_LABELS_PATH if model_path in {MODEL_V2_PTH_CLASSIFIER_MODEL_PATH, MODEL_V2_PKL_CLASSIFIER_MODEL_PATH} else CLASSIFIER_LABELS_PATH
    labels_payload = load_json_file(labels_path)
    if (
        isinstance(labels_payload, dict)
        and labels_payload.get("classes")
        and len(labels_payload["classes"]) == len(classes)
    ):
        classes = labels_payload["classes"]

    output_classes = torch_output_class_count(model)
    if output_classes is not None and output_classes != len(classes):
        raise ValueError(
            f"Classifier output count ({output_classes}) does not match labels ({len(classes)})."
        )
    log_process_memory("classifier_loaded")

    return {
        "backend": "torch",
        "model": model,
        "classes": classes,
        "image_size": image_size,
        "model_name": model_name,
        "model_path": str(model_path),
    }


def get_classifier_model():
    if CLASSIFIER_STATE["model"] is not None:
        return CLASSIFIER_STATE, None
    if CLASSIFIER_STATE["attempted"]:
        return None, CLASSIFIER_STATE["error"]

    CLASSIFIER_STATE["attempted"] = True
    modern_classifier_path = resolve_modern_classifier_path()
    if modern_classifier_path is not None:
        try:
            bundle = load_torch_classifier_bundle()
            CLASSIFIER_STATE.update(bundle)
            return CLASSIFIER_STATE, None
        except Exception as exc:
            CLASSIFIER_STATE["error"] = format_classifier_error(exc)
            return None, CLASSIFIER_STATE["error"]

    if not LEGACY_CLASSIFIER_MODEL_PATH.exists():
        CLASSIFIER_STATE["error"] = (
            f"Missing classifier model. Expected {CLASSIFIER_MODEL_PATH.name}, "
            f"{MODEL_V2_PTH_CLASSIFIER_MODEL_PATH.name}, {MODEL_V2_PKL_CLASSIFIER_MODEL_PATH.name}, "
            f"or legacy {LEGACY_CLASSIFIER_MODEL_PATH.name}."
        )
        return None, CLASSIFIER_STATE["error"]

    try:
        import keras

        model = keras.models.load_model(LEGACY_CLASSIFIER_MODEL_PATH, compile=False)
        CLASSIFIER_STATE.update(
            {
                "backend": "keras",
                "model": model,
                "classes": CLASSIFICATION_LABELS,
                "image_size": 224,
            }
        )
        return CLASSIFIER_STATE, None
    except Exception as exc:
        CLASSIFIER_STATE["error"] = format_classifier_error(exc)
        return None, CLASSIFIER_STATE["error"]


def load_detector_classes():
    payload = load_json_file(DETECTOR_LABELS_PATH)
    if isinstance(payload, dict) and payload.get("classes"):
        return payload["classes"]
    return CLASSIFICATION_LABELS


def get_detector_model():
    if DETECTOR_STATE["model"] is not None:
        return DETECTOR_STATE, None
    if DETECTOR_STATE["attempted"]:
        return None, DETECTOR_STATE["error"]

    DETECTOR_STATE["attempted"] = True
    model_path = DETECTOR_MODEL_PATH if DETECTOR_MODEL_PATH.exists() else LEGACY_DETECTOR_MODEL_PATH
    if not model_path.exists():
        DETECTOR_STATE["error"] = (
            f"Missing detector model. Expected {DETECTOR_MODEL_PATH.name} "
            f"or legacy {LEGACY_DETECTOR_MODEL_PATH.name}."
        )
        return None, DETECTOR_STATE["error"]

    try:
        from ultralytics import YOLO

        model = YOLO(str(model_path))
        DETECTOR_STATE.update(
            {
                "model": model,
                "backend": "ultralytics",
                "classes": load_detector_classes(),
            }
        )
        return DETECTOR_STATE, None
    except Exception as exc:
        DETECTOR_STATE["error"] = format_detector_error(exc)
        return None, DETECTOR_STATE["error"]


def model_predict2(image_path: Path, classifier_bundle) -> tuple[str, str]:
    image_size = int(classifier_bundle.get("image_size", 224))
    classes = classifier_bundle.get("classes") or CLASSIFICATION_LABELS

    if classifier_bundle.get("backend") == "torch":
        import torch

        image = Image.open(image_path).convert("RGB")
        array = np.asarray(image.resize((image_size, image_size)), dtype="float32") / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            logits = classifier_bundle["model"](tensor)
            result = int(torch.argmax(logits, dim=1).item())
    else:
        image = Image.open(image_path).convert("RGB").resize((image_size, image_size))
        array = np.asarray(image, dtype="float32") / 255.0
        array = np.expand_dims(array, axis=0)
        predictions = classifier_bundle["model"].predict(array, verbose=0)
        result = int(np.argmax(predictions, axis=1)[0])

    if 0 <= result < len(classes):
        return f"Predicted class: {classes[result]}", "result.html"
    return "Prediction unavailable", "result.html"


def build_prediction_advisory(prediction_text: str, city: str, language_name: str) -> dict[str, object]:
    code = language_code(language_name)
    try:
        disease_info = get_disease_info(prediction_text, code)
    except Exception as exc:
        logger.exception("Disease info lookup failed: %s", exc)
        disease_info = {
            "label": prediction_text.replace("Predicted class:", "").strip(),
            "description": "The model returned this prediction.",
            "treatment": "Please inspect the plant and consult local agricultural guidance.",
        }

    weather = None
    if city:
        try:
            weather = get_weather(city)
        except Exception as exc:
            logger.exception("Weather service failed: %s", exc)
            weather = {"available": False, "error": "Weather service is temporarily unavailable."}

    try:
        advisory_text, code = build_advisory_text(disease_info, weather, language_name)
    except Exception as exc:
        logger.exception("Advisory generation failed: %s", exc)
        advisory_text = f"{disease_info['description']}\n{disease_info['treatment']}"

    return {
        "disease_info": disease_info,
        "weather": weather,
        "advisory_text": advisory_text,
        "selected_language": language_name,
        "audio_language_code": code,
    }


def run_detection_on_image(image_bytes: bytes) -> tuple[bool, str]:
    detector_bundle, error = get_detector_model()
    if error:
        return False, error

    try:
        source = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        results = detector_bundle["model"].predict(source=np.asarray(source), conf=0.5, verbose=False)
        annotated = results[0].plot()
        if annotated.ndim == 3:
            annotated = annotated[:, :, ::-1]
        Image.fromarray(annotated).save(DETECTION_OUTPUT, format="JPEG")
        return True, "Detection completed."
    except UnidentifiedImageError:
        return False, "The uploaded file is not a valid image."
    except Exception as exc:
        return False, f"Detection failed: {exc}"


def send_otp_email(email: str, otp: str) -> tuple[bool, str]:
    if not MAIL_USERNAME or not MAIL_PASSWORD:
        return False, "Email is not configured, so a demo OTP is being shown on the page."

    msg = EmailMessage()
    msg.set_content(f"Your OTP is: {otp}")
    msg["Subject"] = "OTP Verification"
    msg["From"] = MAIL_USERNAME
    msg["To"] = email

    try:
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as smtp:
            smtp.starttls()
            smtp.login(MAIL_USERNAME, MAIL_PASSWORD)
            smtp.send_message(msg)
        return True, "An OTP was sent to your email address."
    except Exception as exc:
        return False, f"OTP email failed, so a demo OTP is being shown on the page. Details: {exc}"


def username_exists(username: str) -> bool:
    with get_db_connection() as con:
        cur = con.cursor()
        cur.execute("select 1 from info where user = ?", (username,))
        return cur.fetchone() is not None


def verify_password(stored_password: str, submitted_password: str) -> bool:
    if not stored_password:
        return False
    if stored_password == submitted_password:
        return True
    try:
        return check_password_hash(stored_password, submitted_password)
    except ValueError:
        return False


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/")
@app.route("/home")
def home():
    return render_template("home.html")


@app.route("/logon")
def logon():
    return render_template("signup.html")


@app.route("/login")
def login():
    return render_template("signin.html")


@app.route("/index")
def index():
    return render_template("index.html")


@app.route("/index1")
def index1():
    return render_template("index1.html")


@app.route("/health")
def health():
    classifier_ready = CLASSIFIER_STATE["model"] is not None
    detector_ready = DETECTOR_STATE["model"] is not None
    return jsonify(
        {
            "project": PROJECT_TITLE,
            "classifier": {
                "attempted": CLASSIFIER_STATE["attempted"],
                "ready": classifier_ready,
                "backend": CLASSIFIER_STATE["backend"],
                "model_path": str(
                    resolve_modern_classifier_path() or LEGACY_CLASSIFIER_MODEL_PATH
                ),
                "classes": CLASSIFIER_STATE["classes"],
                "error": CLASSIFIER_STATE["error"],
            },
            "detector": {
                "attempted": DETECTOR_STATE["attempted"],
                "ready": detector_ready,
                "backend": DETECTOR_STATE["backend"],
                "model_path": str(
                    DETECTOR_MODEL_PATH if DETECTOR_MODEL_PATH.exists() else LEGACY_DETECTOR_MODEL_PATH
                ),
                "classes": DETECTOR_STATE["classes"],
                "error": DETECTOR_STATE["error"],
            },
        }
    )


@app.route("/predict2", methods=["GET", "POST"])
def predict2():
    if request.method == "GET":
        return redirect(url_for("index"))

    city = request.form.get("city", "").strip()
    language_name = request.form.get("language", "English")
    if language_name not in LANGUAGES:
        language_name = "English"

    file_path, filename, error = save_uploaded_file(request.files.get("file"))
    if error:
        return render_template("result.html", pred_output=error, img_src=None), 400

    classifier, load_error = get_classifier_model()
    img_src = f"static/uploads/{filename}"
    if load_error:
        return render_template(
            "result.html",
            pred_output=f"Classifier unavailable: {load_error}",
            img_src=img_src,
            filename=filename,
        ), 503

    pred, output_page = model_predict2(file_path, classifier)
    advisory = build_prediction_advisory(pred, city, language_name)
    return render_template(
        output_page,
        pred_output=pred,
        img_src=img_src,
        filename=filename,
        city=city,
        **advisory,
    )


@app.route("/advisory-audio", methods=["POST"])
def advisory_audio():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    code = str(payload.get("language_code", "en")).strip() or "en"
    if not text:
        return jsonify({"ok": False, "error": "No advisory text was provided."}), 400

    try:
        audio_filename, audio_error = generate_audio(text[:3000], code, AUDIO_FOLDER)
    except Exception as exc:
        logger.exception("Audio generation failed: %s", exc)
        return jsonify({"ok": False, "error": "Voice service is temporarily unavailable."}), 503

    if audio_error:
        return jsonify({"ok": False, "error": audio_error}), 503
    return jsonify({"ok": True, "audio_src": url_for("static", filename=f"audio/{audio_filename}")})


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "GET":
        return render_template("signup.html")

    username = request.form.get("user", "").strip()
    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip()
    number = request.form.get("mobile", "").strip()
    password = request.form.get("password", "")

    if not all([username, name, email, number, password]):
        return render_template("signup.html", error_message="All signup fields are required."), 400

    if username_exists(username):
        return render_template("signup.html", error_message="That username already exists."), 409

    otp = str(random.randint(1000, 9999))
    session["pending_signup"] = {
        "user": username,
        "name": name,
        "email": email,
        "mobile": number,
        "password": password,
    }
    session["signup_otp"] = otp

    sent, message = send_otp_email(email, otp)
    return render_template(
        "val.html",
        info_message=message,
        otp_hint=None if sent else otp,
    )


@app.route("/predict_lo", methods=["POST"])
def predict_lo():
    pending = session.get("pending_signup")
    expected_otp = session.get("signup_otp")
    submitted_otp = request.form.get("message", "").strip()

    if not pending or not expected_otp:
        return render_template("signup.html", error_message="Signup session expired. Please try again."), 400

    if submitted_otp != expected_otp:
        return render_template(
            "val.html",
            error_message="Invalid OTP. Please try again.",
            otp_hint=expected_otp if not (MAIL_USERNAME and MAIL_PASSWORD) else None,
        ), 401

    with get_db_connection() as con:
        cur = con.cursor()
        cur.execute(
            "insert into info (user, email, password, mobile, name) values (?, ?, ?, ?, ?)",
            (
                pending["user"],
                pending["email"],
                generate_password_hash(pending["password"]),
                pending["mobile"],
                pending["name"],
            ),
        )
        con.commit()

    session.pop("pending_signup", None)
    session.pop("signup_otp", None)
    return render_template("signin.html", success_message="Signup completed. Please sign in.")


@app.route("/signin", methods=["GET", "POST"])
def signin():
    if request.method == "GET":
        return render_template("signin.html")

    username = request.form.get("user", "").strip()
    password = request.form.get("password", "")

    with get_db_connection() as con:
        cur = con.cursor()
        cur.execute("select user, password from info where user = ?", (username,))
        row = cur.fetchone()

    if row is None or not verify_password(str(row[1]), password):
        return render_template("signin.html", error_message="Invalid username or password."), 401

    session["user"] = username
    return render_template("index.html", success_message="Signed in successfully.")


@app.route("/notebook1")
def notebook1():
    return render_template("Classification.html")


@app.route("/notebook2")
def notebook2():
    return render_template("Detection.html")


def gen():
    detector_bundle, error = get_detector_model()
    if error:
        raise RuntimeError(error)

    import cv2

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Webcam could not be opened.")

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            results = detector_bundle["model"].predict(source=frame, conf=0.5, verbose=False)
            annotated = results[0].plot()
            encoded_ok, buffer = cv2.imencode(".jpg", annotated)
            if not encoded_ok:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
    finally:
        cap.release()


@app.route("/video")
def video():
    detector, error = get_detector_model()
    if error:
        return error, 503
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/predict1", methods=["GET", "POST"])
def predict1():
    if request.method == "GET":
        return render_template("index1.html")

    file_path, filename, error = save_uploaded_file(request.files.get("file"))
    if error:
        return render_template("result.html", pred_output=error, img_src=None), 400

    image_bytes = file_path.read_bytes()
    success, message = run_detection_on_image(image_bytes)
    if not success:
        return render_template(
            "result.html",
            pred_output=f"Detector unavailable: {message}",
            img_src=f"static/uploads/{filename}",
            filename=filename,
        ), 503

    return redirect(url_for("static", filename="image0.jpg"))


if __name__ == "__main__":
    app.run(debug=False)
