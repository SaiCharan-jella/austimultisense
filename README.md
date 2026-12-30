# AutiMultiSense

AutiMultiSense is an academic research prototype for exploring **multimodal autism screening** with image and audio inputs. It combines image and audio embeddings and uses a saved APPNP classifier to return an AUTISM or NORMAL prediction. A Flask web application provides sign-in, role-specific dashboards, single-pair and batch screening, and screening history.

> **Research use only.** Predictions are experimental outputs, not diagnoses or medical advice. They must not be used to make clinical decisions or replace assessment by a qualified professional.

## At a glance

- **Web application:** Python, Flask, Jinja templates, HTML, CSS, and JavaScript
- **Accounts and history:** SQLite; Werkzeug password hashing; Flask sessions
- **Image representation:** OpenAI CLIP ViT-B/32 through Hugging Face Transformers (512 features)
- **Audio representation:** MERT-v1-330M through Transformers, with Librosa audio loading (1,024 features)
- **Prediction:** a custom APPNP graph neural network implemented with PyTorch
- **Research comparisons:** Extra Trees, Linear Discriminant Analysis, and Nearest Centroid via scikit-learn
- **Analysis and plots:** NumPy, pandas, scikit-learn metrics, Matplotlib, and Seaborn
- **Research workflow:** `project.ipynb` Jupyter notebook

The web inference path currently uses APPNP. The other saved classifiers support notebook evaluation and are not selected by the screening API.

## Architecture

```mermaid
flowchart TD
    B[Browser: HTML, CSS, JavaScript]
    F[Flask app: app.py]
    T[Jinja templates: landing, login, registration, dashboards]
    DB[(SQLite: users and screening history)]
    UP[Temporary uploaded image and audio files]
    CLIP[CLIP image encoder: 512 features]
    MERT[MERT audio encoder: 1,024 features]
    FUSE[Concatenate feature vectors: 1,536 features]
    APPNP[Saved APPNP classifier: PyTorch]
    R[Prediction and class probabilities]
    NB[Research notebook: project.ipynb]
    ART[Feature arrays and trained model artifacts: model/]
    MET[Metrics and figures: metrics_calculator.py, graphs.py, results/]

    B <--> F
    F --> T
    F <--> DB
    F --> UP
    UP --> CLIP
    UP --> MERT
    CLIP --> FUSE
    MERT --> FUSE
    FUSE --> APPNP --> R --> F
    NB --> CLIP
    NB --> MERT
    NB --> ART
    ART --> APPNP
    NB --> MET
```

### Screening flow

1. An authenticated user submits one image/audio pair or a batch through the dashboard.
2. Flask validates file extensions and request limits, then keeps each upload in a temporary directory for processing.
3. CLIP encodes the RGB image. Librosa loads audio as mono at 24 kHz, and MERT encodes it. For batches, files are paired by lowercase filename stem; if exactly one supported file of each type is supplied, they are treated as an explicit pair even when their names differ.
4. The two vectors are concatenated into a 1,536-value feature vector and passed to APPNP. The API returns the predicted class and class probabilities.
5. Successful predictions are written to `screening_history` in SQLite, associated with the signed-in account and role workspace. The uploaded files are removed when temporary processing ends.

The inference service and transformer models are loaded lazily on the first screening request and cached for the life of the Flask process. They may require a first-run download from Hugging Face and can use CUDA when available, otherwise CPU.

## Technology stack

| Area | Technologies | Role in this project |
|---|---|---|
| Server | Python, Flask | Routes, sessions, authentication, upload handling, inference API |
| UI | Jinja2, HTML, CSS, JavaScript | Landing page, forms, researcher/user dashboards, asynchronous screening results |
| Persistence | SQLite (`users.db`) | Account records and per-account screening history |
| Password/session security | Werkzeug, Flask signed-cookie sessions | Password hashing and login state |
| Image model | CLIP ViT-B/32, Transformers, Pillow | Converts an image to a normalized 512-dimensional vector |
| Audio model | MERT-v1-330M, Transformers, Librosa | Loads and encodes audio as a 1,024-dimensional vector |
| Deep learning | PyTorch | APPNP neural network, model loading, tensor inference, CPU/CUDA selection |
| Classical ML | scikit-learn | Extra Trees, LDA, Nearest Centroid, splitting, scaling, metrics |
| Data and charts | NumPy, pandas, Matplotlib, Seaborn | Feature arrays, metric tables, and evaluation figures |
| Experiments | Jupyter Notebook | Feature extraction, model comparisons, evaluation, and saved artifacts |

`requirements.txt` lists the packages used by the web application, model inference, and research notebook. Package versions are not pinned, so pin and verify versions before attempting a reproducible deployment.

## Repository layout

```text
.
├── app.py                    # Flask application, routes, authentication, inference API
├── create_researcher.py      # Private CLI for creating researcher accounts
├── APPNP.py                  # APPNP classifier implemented in PyTorch
├── project.ipynb             # Feature extraction, training, evaluation, experiments
├── metrics_calculator.py     # Metrics, confusion matrices, ROC and class reports
├── graphs.py                 # Overall and per-class comparison plots
├── users.db                  # SQLite accounts and screening history
├── Dataset/
│   ├── Image/{AUTISM,NORMAL}/
│   └── audio/{AUTISM,NORMAL}/
├── model/                    # Saved feature arrays, labels, and model checkpoints
├── results/                  # Generated metric and evaluation plots
├── templates/home/           # Jinja pages for public and authenticated screens
└── static/style.css          # Shared stylesheet
```

The dataset is arranged into AUTISM and NORMAL class folders for both modalities. The notebook uses cached features when present; otherwise, it extracts features from the dataset. The checked-in `model/` directory includes image, audio, and fused arrays (`X_*` features and `Y_*` labels), plus classifier artifacts:

- `APPNP.pth` — PyTorch APPNP checkpoint
- `ETC.pkl` — Extra Trees Classifier
- `LDA.pkl` — Linear Discriminant Analysis
- `NC.pkl` — Nearest Centroid

`X_Image_CLIP.npy` contains 512-value image vectors; `X_Audio_MERT.npy` contains 1,024-value audio vectors; the fused vectors concatenate both. `results/` contains classifier comparison plots, per-class plots, confusion matrices, and ROC curves generated by the research workflow.

## Setup

Use Python 3.10 or newer. Create a virtual environment and install the libraries used by the code:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The first inference may download `openai/clip-vit-base-patch32` and `m-a-p/MERT-v1-330M` from Hugging Face. Confirm that the model artifacts in `model/` are present before screening.

## Run the web application

From the repository root:

```bash
source .venv/bin/activate
export SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
python app.py
```

Visit <https://austisense.onrender.com/>. The app initializes the SQLite tables at startup. `app.py` currently starts Flask with debug mode enabled when run directly; use a production WSGI server and disable debug mode for deployment.

Public registration creates a regular user account. Create a researcher account through the private command-line prompt:

```bash
python create_researcher.py
```

It asks for a username, email, and password, and stores the password as a Werkzeug hash. The role is assigned by the script, not by the public registration form.

### Routes

| Method | Path | Access | Purpose |
|---|---|---|---|
| `GET` | `/` | Public | Landing page |
| `GET`, `POST` | `/register` | Public | Register a user account |
| `GET`, `POST` | `/login` | Public | Sign in |
| `GET` | `/dashboard` | Researcher | Researcher dashboard and evaluation graphs |
| `GET` | `/user` | User | User dashboard |
| `POST` | `/api/screen` | Signed-in user | Screen one image/audio pair |
| `POST` | `/api/screen/batch` | Signed-in user | Screen multiple files paired by filename stem |
| `GET` | `/api/screening-history` | Signed-in user | Read up to 100 history records for the current account/workspace |
| `DELETE` | `/api/screening-history` | Signed-in user | Clear history for the current account/workspace |
| `DELETE` | `/api/screening-history/<id>` | Signed-in user | Delete one owned history record |
| `GET` | `/api/evaluation-graphs` | Researcher | List generated evaluation graphs that are available |
| `GET` | `/results/<filename>` | Researcher | Serve a result image |
| `GET` | `/logout` | Signed-in browser | Clear the session |

Single screening accepts multipart fields `image` and `audio`. Batch screening accepts repeated `images` and `audios` fields, with at most 200 files per modality. Supported image types are JPG/JPEG, PNG, and WebP; supported audio types are WAV, MP3, FLAC, OGG, and M4A. The combined request size limit is 500 MB. Batch responses also report unmatched and unsupported files and individual sample failures.

## Run the research notebook

```bash
source .venv/bin/activate
jupyter notebook project.ipynb
```

The notebook extracts or loads CLIP image and MERT audio features, prepares modality-specific and fused feature arrays, splits data for evaluation, trains or loads classifiers, and calculates metrics. It compares Extra Trees, LDA, Nearest Centroid, and APPNP, then writes plots under `results/`. `APPNP.py` contains the graph classifier; `metrics_calculator.py` and `graphs.py` contain evaluation/reporting helpers.

APPNP standardizes its input, constructs a cosine-similarity k-nearest-neighbor graph from training features, applies a neural prediction network with personalized propagation, and supports class-weighted training and early stopping. The saved checkpoint is loaded by the web API. During inference, the API also restores the training feature context from the fused feature arrays because prediction constructs graph relationships against training data.

## Database and data handling

`users.db` contains a `users` table (account name, normalized email, password hash, and role) and a `screening_history` table. History stores sample/file names, prediction, confidence, class probabilities, timestamp, account ID, and workspace (`user` or `researcher`). History endpoints scope reads and deletions to the current account and workspace. Uploaded image and audio contents are processed from temporary storage and are not saved as history artifacts.

The repository includes sample image/audio data, model files, and a local database. Review consent, privacy, data governance, and distribution rights before sharing or deploying any of these materials.

## Important limitations

- This is an academic prototype, not a clinically validated diagnostic system.
- Small or unrepresentative datasets can produce misleading evaluation results. Notebook metrics do not establish clinical validity or generalization.
- The dashboard screening API uses APPNP only; the other classifier artifacts are for research evaluation.
- The research workflow is notebook-based and does not currently provide a pinned environment or automated reproducibility pipeline.
- A first screening request can take time while transformer models load or download.
- Before deployment, configure a stable secret key, turn off debug mode, use HTTPS and a production WSGI server, and review upload security and CSRF protections.

## License and attribution

No license file is present in the repository. Add a project license and document the licenses and attribution requirements for the dataset, CLIP, MERT, PyTorch, and other dependencies before public distribution.
