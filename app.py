import json
import os
import re
import secrets
import sqlite3
from datetime import datetime, timezone
from functools import lru_cache, wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import numpy as np
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

app = Flask(__name__)

app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE", "0") == "1",
)

BASE_DIR = Path(__file__).resolve().parent
DATABASE = os.environ.get("DATABASE_PATH", str(BASE_DIR / "users.db"))
MODEL_DIR = BASE_DIR / "model"
MAX_UPLOAD_SIZE = 500 * 1024 * 1024
MAX_BATCH_FILES = 200

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


# Database connection
def get_db():

    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row

    return connection


# Create users table
def init_db():

    connection = get_db()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)
    user_columns = {
        row["name"] for row in connection.execute("PRAGMA table_info(users)")
    }
    if "role" not in user_columns:
        # Preserve existing accounts and classify them as ordinary users.
        connection.execute(
            "ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'"
        )

    connection.execute("""
        CREATE TABLE IF NOT EXISTS screening_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            workspace TEXT NOT NULL DEFAULT 'user',
            sample TEXT NOT NULL,
            image_filename TEXT NOT NULL,
            audio_filename TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            probabilities TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)
    history_columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(screening_history)")
    }
    if "workspace" not in history_columns:
        # Older records were created before workspace tracking. They were
        # first collected by the User dashboard, so keep them there.
        connection.execute(
            "ALTER TABLE screening_history ADD COLUMN workspace TEXT NOT NULL DEFAULT 'user'"
        )
    connection.execute("""
        CREATE INDEX IF NOT EXISTS idx_screening_history_workspace_created
        ON screening_history (user_id, workspace, created_at DESC)
    """)

    connection.commit()
    connection.close()


def _get_session_user():
    """Load the current account and its authoritative role from SQLite."""
    user_id = session.get("user_id")
    if user_id is None:
        return None
    connection = get_db()
    try:
        user = connection.execute(
            "SELECT id, name, email, role FROM users WHERE id = ?", (user_id,)
        ).fetchone()
    finally:
        connection.close()
    if user is None or user["role"] not in {"researcher", "user"}:
        session.clear()
        return None
    return user


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        user = _get_session_user()
        if user is None:
            if request.path.startswith("/api/"):
                return jsonify(error="Please sign in to continue."), 401
            return redirect(url_for("login"))
        session["user_name"] = user["name"]
        session["role"] = user["role"]
        return view(*args, **kwargs)
    return wrapped


def researcher_required(view):
    @wraps(view)
    @login_required
    def wrapped(*args, **kwargs):
        if _get_session_user()["role"] != "researcher":
            if request.path.startswith("/api/"):
                return jsonify(error="Researcher access is required."), 403
            return redirect(url_for("user_dashboard"))
        return view(*args, **kwargs)
    return wrapped


def user_required(view):
    @wraps(view)
    @login_required
    def wrapped(*args, **kwargs):
        if _get_session_user()["role"] != "user":
            if request.path.startswith("/api/"):
                return jsonify(error="User access is required."), 403
            return redirect(url_for("dashboard"))
        return view(*args, **kwargs)
    return wrapped


def save_screening_history(user_id, workspace, results):
    """Persist successful pair results for the signed-in account."""
    records = [result for result in results if result.get("prediction")]
    if not records:
        return

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    connection = get_db()
    try:
        connection.executemany(
            """
            INSERT INTO screening_history (
                user_id, workspace, sample, image_filename, audio_filename,
                prediction, confidence, probabilities, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    user_id,
                    workspace,
                    result.get("sample", ""),
                    result.get("image", ""),
                    result.get("audio", ""),
                    result["prediction"],
                    result["confidence"],
                    json.dumps(result.get("probabilities", {})),
                    created_at,
                )
                for result in records
            ],
        )
        connection.commit()
    finally:
        connection.close()


@lru_cache(maxsize=1)
def get_inference_service():
    """Load feature extractors and the trained APPNP model on first use."""
    import librosa
    import torch
    from PIL import Image
    from sklearn.model_selection import train_test_split
    from transformers import AutoModel, AutoProcessor, CLIPModel, CLIPProcessor

    from APPNP import APPNPClassifier

    required_files = (
        MODEL_DIR / "APPNP.pth",
        MODEL_DIR / "X_Fused_CLIP_MERT.npy",
        MODEL_DIR / "Y_Fused_CLIP_MERT.npy",
    )
    missing_files = [str(path) for path in required_files if not path.exists()]

    if missing_files:
        raise FileNotFoundError(
            "Required model artifacts are missing: " + ", ".join(missing_files)
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clip_processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32"
    )
    clip_model = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32"
    ).to(device)
    clip_model.eval()

    mert_processor = AutoProcessor.from_pretrained(
        "m-a-p/MERT-v1-330M",
        trust_remote_code=True,
    )
    mert_model = AutoModel.from_pretrained(
        "m-a-p/MERT-v1-330M",
        trust_remote_code=True,
    ).to(device)
    mert_model.eval()

    fused_features = np.load(MODEL_DIR / "X_Fused_CLIP_MERT.npy")
    labels = np.load(MODEL_DIR / "Y_Fused_CLIP_MERT.npy")
    X_train, _, y_train, _ = train_test_split(
        fused_features,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )

    appnp_model = APPNPClassifier(
        hidden_dim=256,
        output_dim=2,
        k=5,
        alpha=0.2,
        propagation_steps=10,
        learning_rate=0.003,
        epochs=500,
        weight_decay=1e-4,
        dropout=0.2,
        random_state=42,
        verbose=False,
        patience=80,
        min_delta=1e-5,
    )
    appnp_model.load_model(str(MODEL_DIR / "APPNP.pth"))
    appnp_model.X_train = X_train
    appnp_model.y_train = y_train

    return {
        "torch": torch,
        "librosa": librosa,
        "Image": Image,
        "device": device,
        "clip_processor": clip_processor,
        "clip_model": clip_model,
        "mert_processor": mert_processor,
        "mert_model": mert_model,
        "appnp_model": appnp_model,
    }


def _validate_upload(upload, allowed_extensions, field_name):
    if upload is None or not upload.filename:
        raise ValueError(f"Please select an {field_name} file.")

    extension = Path(secure_filename(upload.filename)).suffix.lower()
    if extension not in allowed_extensions:
        allowed = ", ".join(sorted(allowed_extensions))
        raise ValueError(
            f"Unsupported {field_name} format. Allowed formats: {allowed}."
        )

    return extension


def _extract_image_feature(image_path, service):
    torch = service["torch"]
    image = service["Image"].open(image_path).convert("RGB")
    inputs = service["clip_processor"](
        images=image,
        return_tensors="pt",
    )
    inputs = {key: value.to(service["device"]) for key, value in inputs.items()}

    with torch.no_grad():
        features = service["clip_model"].get_image_features(**inputs)

    features = features / (features.norm(dim=-1, keepdim=True) + 1e-8)
    return features.cpu().numpy().flatten().astype(np.float32)


def _extract_audio_feature(audio_path, service):
    torch = service["torch"]
    audio, _ = service["librosa"].load(
        audio_path,
        sr=24000,
        mono=True,
    )
    if len(audio) == 0:
        raise ValueError("The selected audio file contains no audio data.")

    inputs = service["mert_processor"](
        audio,
        sampling_rate=24000,
        return_tensors="pt",
    )
    inputs = {key: value.to(service["device"]) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = service["mert_model"](**inputs)

    if hasattr(outputs, "last_hidden_state"):
        hidden_states = outputs.last_hidden_state
    else:
        hidden_states = outputs[0]
    features = hidden_states.mean(dim=1).cpu().numpy().flatten()

    if features.shape[0] != 1024:
        raise ValueError(
            f"Expected MERT feature dimension 1024, got {features.shape[0]}."
        )

    return features.astype(np.float32)


def _predict_multimodal(image_path, audio_path, service):
    image_features = _extract_image_feature(image_path, service)
    audio_features = _extract_audio_feature(audio_path, service)
    fused_features = np.concatenate(
        [image_features, audio_features]
    ).reshape(1, -1)
    probabilities = service["appnp_model"].predict_proba(fused_features)[0]
    predicted_index = int(np.argmax(probabilities))
    class_names = {0: "AUTISM", 1: "NORMAL"}

    return {
        "prediction": class_names.get(predicted_index, "UNKNOWN"),
        "confidence": round(float(probabilities[predicted_index]) * 100, 2),
        "probabilities": {
            class_names[index]: round(float(value) * 100, 2)
            for index, value in enumerate(probabilities)
        },
        "model": "APPNP",
    }


def _upload_stem(upload):
    filename = upload.filename.replace("\\", "/")
    return Path(filename).stem.strip().lower()


# Landing page
@app.route("/")
def home():

    return render_template("home/index.html")


# Login page
def _login_destination(login_as):
    return url_for("user_dashboard" if login_as == "user" else "dashboard")


@app.route("/login", methods=["GET", "POST"])
def login():

    if "user_id" in session:
        user = _get_session_user()
        if user:
            return redirect(_login_destination(user["role"]))

    if request.method == "POST":

        requested_role = request.form.get("login_as", "researcher")
        if requested_role not in {"researcher", "user"}:
            requested_role = "researcher"
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        connection = get_db()

        user = connection.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,)
        ).fetchone()

        connection.close()

        if (user and user["role"] in {"researcher", "user"}
                and check_password_hash(user["password"], password)):

            if user["role"] != requested_role:
                role_label = "researcher" if requested_role == "researcher" else "user"
                flash(
                    f"This account does not have {role_label} access. "
                    f"Please choose {user['role'].title()} login.",
                    "error",
                )
                return redirect(url_for("login"))

            session.clear()
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            # The role is stored in the database and never accepted from form data.
            session["role"] = user["role"]

            return redirect(_login_destination(user["role"]))

        flash("Invalid email or password. Please try again.", "error")

    return render_template("home/login.html")


# Registration page
@app.route("/register", methods=["GET", "POST"])
def register():

    if "user_id" in session:
        user = _get_session_user()
        if user:
            return redirect(_login_destination(user["role"]))

    if request.method == "POST":

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not name or not email or not password:

            flash("Please fill in all required fields.", "error")
            return redirect(url_for("register"))

        if len(name) > 100 or len(email) > 254:

            flash("Name or email is too long.", "error")
            return redirect(url_for("register"))

        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):

            flash("Please enter a valid email address.", "error")
            return redirect(url_for("register"))

        if len(password) < 8:

            flash("Password must contain at least 8 characters.", "error")
            return redirect(url_for("register"))

        if password != confirm_password:

            flash("Passwords do not match.", "error")
            return redirect(url_for("register"))

        hashed_password = generate_password_hash(password)

        connection = get_db()

        try:

            connection.execute("""
                INSERT INTO users (name, email, password, role)
                VALUES (?, ?, ?, 'user')
            """, (name, email, hashed_password))

            connection.commit()

            flash("Account created successfully. Please sign in.", "success")

            return redirect(url_for("login"))

        except sqlite3.IntegrityError:

            flash("This email is already registered.", "error")

        finally:

            connection.close()

    return render_template("home/register.html")

# ==============================
# DASHBOARD ROUTE
# ==============================

def _render_dashboard(template_name, workspace):
    username = session.get("user_name", "User")
    current_hour = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).hour

    if 5 <= current_hour < 12:
        greeting = "Good morning"

    elif 12 <= current_hour < 17:
        greeting = "Good afternoon"

    elif 17 <= current_hour < 21:
        greeting = "Good evening"

    else:
        greeting = "Good night"

    return render_template(
        template_name,
        name=username,
        greeting=greeting,
    )


@app.route("/dashboard")
@researcher_required
def dashboard():
    return _render_dashboard("home/dashboard.html", "researcher")


@app.route("/user")
@user_required
def user_dashboard():
    return _render_dashboard("home/user.html", "user")

@app.route("/results/<path:filename>")
@researcher_required
def model_result(filename):
    return send_from_directory(BASE_DIR / "results", filename)


@app.route("/api/evaluation-graphs")
@researcher_required
def evaluation_graphs():
    """Return URLs for the evaluation plots currently present on the backend."""
    # Keep the display labels here, but only return graph files that the
    # backend has actually generated in its results directory.
    graph_files = (
        ("Classifier performance", "classifier_performance.png"),
        ("AUTISM class", "class_AUTISM_performance.png"),
        ("NORMAL class", "class_NORMAL_performance.png"),
    )
    results_directory = BASE_DIR / "results"
    graphs = []
    for title, filename in graph_files:
        graph_path = results_directory / filename
        if graph_path.is_file():
            graphs.append({
                "title": title,
                "url": url_for("model_result", filename=filename),
                "updated": graph_path.stat().st_mtime_ns,
            })

    return jsonify(graphs=graphs)


@app.route("/api/screen", methods=["POST"])
@login_required
def screen():

    image_upload = request.files.get("image")
    audio_upload = request.files.get("audio")

    try:
        image_extension = _validate_upload(
            image_upload,
            ALLOWED_IMAGE_EXTENSIONS,
            "image",
        )
        audio_extension = _validate_upload(
            audio_upload,
            ALLOWED_AUDIO_EXTENSIONS,
            "audio",
        )

        with TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            image_path = temporary_path / f"image{image_extension}"
            audio_path = temporary_path / f"audio{audio_extension}"

            image_upload.save(image_path)
            audio_upload.save(audio_path)

            service = get_inference_service()
            prediction = _predict_multimodal(image_path, audio_path, service)

        image_name = Path(image_upload.filename.replace("\\", "/")).name
        audio_name = Path(audio_upload.filename.replace("\\", "/")).name
        save_screening_history(session["user_id"], session["role"], [{
            "sample": Path(image_name).stem,
            "image": image_name,
            "audio": audio_name,
            **prediction,
        }])
        return jsonify(prediction)

    except ValueError as error:
        return jsonify(error=str(error)), 400
    except (FileNotFoundError, ImportError) as error:
        app.logger.exception("Inference service is unavailable.")
        return jsonify(error=f"Screening service is unavailable: {error}"), 503
    except Exception:
        app.logger.exception("Multimodal screening failed.")
        return jsonify(
            error="The screening could not be completed. Please try again."
        ), 500


@app.route("/api/screen/batch", methods=["POST"])
@login_required
def screen_batch():
    """Screen uploaded files, pairing batches by filename stem.

    When the caller uploads exactly one image and one audio file, treat them as
    an explicit pair even when their filenames differ.
    """

    image_uploads = [
        upload for upload in request.files.getlist("images")
        if upload.filename
    ]
    audio_uploads = [
        upload for upload in request.files.getlist("audios")
        if upload.filename
    ]

    if not image_uploads or not audio_uploads:
        return jsonify(
            error="Select at least one image file and one audio file."
        ), 400

    if len(image_uploads) > MAX_BATCH_FILES or len(audio_uploads) > MAX_BATCH_FILES:
        return jsonify(
            error=f"Select no more than {MAX_BATCH_FILES} files per modality."
        ), 400

    # Browser directory uploads arrive as ordinary multipart files. Index only
    # supported formats and reject ambiguous stems instead of guessing pairs.
    def index_uploads(uploads, allowed_extensions):
        indexed = {}
        unsupported = []

        for upload in uploads:
            extension = Path(
                secure_filename(upload.filename)
            ).suffix.lower()
            name = Path(upload.filename.replace("\\", "/")).name

            if extension not in allowed_extensions:
                unsupported.append(name)
                continue

            stem = _upload_stem(upload)
            if not stem:
                unsupported.append(name)
                continue

            if stem in indexed:
                raise ValueError(
                    f"Duplicate filename stem found: {stem}. "
                    "Each folder must contain one file per sample."
                )

            indexed[stem] = (upload, extension, name)

        return indexed, unsupported

    try:
        images, unsupported_images = index_uploads(
            image_uploads,
            ALLOWED_IMAGE_EXTENSIONS,
        )
        audios, unsupported_audios = index_uploads(
            audio_uploads,
            ALLOWED_AUDIO_EXTENSIONS,
        )

        # A single selected image and audio file are an explicit pair; users
        # should not have to rename them to identical stems first.
        if len(images) == 1 and len(audios) == 1:
            image_stem = next(iter(images))
            audio_stem = next(iter(audios))
            if image_stem != audio_stem:
                audios[image_stem] = audios.pop(audio_stem)

        matched_stems = sorted(set(images) & set(audios))
        if not matched_stems:
            return jsonify(
                error="No matching image/audio filename stems were found.",
                unmatched_images=sorted(
                    images[stem][2] for stem in images
                ),
                unmatched_audios=sorted(
                    audios[stem][2] for stem in audios
                ),
            ), 400

        service = get_inference_service()
        results = []

        with TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)

            for index, stem in enumerate(matched_stems, start=1):
                image_upload, image_extension, image_name = images[stem]
                audio_upload, audio_extension, audio_name = audios[stem]
                image_path = temporary_path / f"image_{index}{image_extension}"
                audio_path = temporary_path / f"audio_{index}{audio_extension}"

                image_upload.save(image_path)
                audio_upload.save(audio_path)

                try:
                    prediction = _predict_multimodal(
                        image_path,
                        audio_path,
                        service,
                    )
                    results.append({
                        "sample": stem,
                        "image": image_name,
                        "audio": audio_name,
                        **prediction,
                    })
                except Exception:
                    app.logger.exception(
                        "Batch inference failed for sample %s.",
                        stem,
                    )
                    results.append({
                        "sample": stem,
                        "image": image_name,
                        "audio": audio_name,
                        "error": "This sample could not be processed.",
                    })

        save_screening_history(
            session["user_id"], session["role"], results
        )

        return jsonify(
            total_pairs=len(matched_stems),
            successful_results=sum("prediction" in result for result in results),
            failed_results=sum("error" in result for result in results),
            results=results,
            unmatched_images=sorted(
                images[stem][2] for stem in set(images) - set(audios)
            ),
            unmatched_audios=sorted(
                audios[stem][2] for stem in set(audios) - set(images)
            ),
            unsupported_images=unsupported_images,
            unsupported_audios=unsupported_audios,
        )

    except ValueError as error:
        return jsonify(error=str(error)), 400
    except (FileNotFoundError, ImportError) as error:
        app.logger.exception("Inference service is unavailable.")
        return jsonify(error=f"Screening service is unavailable: {error}"), 503
    except Exception:
        app.logger.exception("Batch multimodal screening failed.")
        return jsonify(
            error="The batch screening could not be completed. Please try again."
        ), 500


@app.route("/api/screening-history", methods=["GET"])
@login_required
def screening_history():
    connection = get_db()
    try:
        rows = connection.execute(
            """
            SELECT id, sample, image_filename, audio_filename, prediction,
                   confidence, probabilities, created_at
            FROM screening_history
            WHERE user_id = ? AND workspace = ?
            ORDER BY created_at DESC, id DESC
            LIMIT 100
            """,
            (session["user_id"], session["role"]),
        ).fetchall()
    finally:
        connection.close()

    history = []
    for row in rows:
        item = dict(row)
        try:
            item["probabilities"] = json.loads(item["probabilities"])
        except (TypeError, json.JSONDecodeError):
            item["probabilities"] = {}
        history.append(item)

    return jsonify(history=history)


@app.route("/api/screening-history/<int:history_id>", methods=["DELETE"])
@login_required
def delete_screening_history(history_id):
    connection = get_db()
    try:
        cursor = connection.execute(
            """
            DELETE FROM screening_history
            WHERE id = ? AND user_id = ? AND workspace = ?
            """,
            (
                history_id,
                session["user_id"],
                session["role"],
            ),
        )
        connection.commit()
    finally:
        connection.close()

    if cursor.rowcount == 0:
        return jsonify(error="Screening history entry not found."), 404
    return jsonify(deleted=True)


@app.route("/api/screening-history", methods=["DELETE"])
@login_required
def clear_screening_history():
    connection = get_db()
    try:
        cursor = connection.execute(
            """
            DELETE FROM screening_history
            WHERE user_id = ? AND workspace = ?
            """,
            (session["user_id"], session["role"]),
        )
        connection.commit()
        deleted_count = cursor.rowcount
    finally:
        connection.close()

    return jsonify(deleted_count=deleted_count)


@app.errorhandler(413)
def request_entity_too_large(error):
    if request.path.startswith("/api/"):
        return jsonify(error="The combined upload must be smaller than 500 MB."), 413
    return error


# Logout
@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))


init_db()


if __name__ == "__main__":

    app.run(debug=True)

