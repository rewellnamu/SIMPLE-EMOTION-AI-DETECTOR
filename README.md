# Simple AI with UI (Python)

This starter trains a tiny sentiment classifier (**positive/negative**) with scikit-learn and serves a clean UI using **Gradio**.

> Works best as a learning template. Swap the toy dataset with your own data for something real.

---

## 1) Prerequisites
- Python **3.13** installed (works with 3.11+)
- VS Code with the **Python** extension

> **Tip:** If *any* library fails to install under 3.13, the quickest fix is to create a 3.11 virtual environment just for this project.

---

## 2) Set up the project

Open this folder in VS Code, then in the built-in terminal:

### Windows (PowerShell)
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### macOS / Linux
```bash
python3.13 -m venv .venv  # or: python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 3) Train the model

```bash
python train_model.py
```
This trains on a tiny in-code dataset and saves a pipeline to `models/sentiment.joblib`.

---

## 4) Run the UI

```bash
python app.py
```
Gradio will print a **local URL** (http://127.0.0.1:7860). Open it in your browser.

---

## 5) Customize

- Replace the toy `SAMPLES` list in `train_model.py` with your data (or load a CSV).
- Tune the model: adjust `TfidfVectorizer` n-grams, try `LinearSVC` or `SGDClassifier`, etc.
- Add features: language detection, profanity filter, or highlight top words.
- Switch the UI: try **Streamlit** (`pip install streamlit`) or **Tkinter** for a desktop window.

---

## 6) Troubleshooting
- **scikit-learn build error on 3.13**: create a 3.11 env and use that interpreter in VS Code.
- **Model file not found** when running `app.py`: run `python train_model.py` first.
- **Port in use**: stop any app using port `7860` or set a new one via `demo.launch(server_port=7861)` in `app.py`.

---

## 7) Next steps
- Load a real dataset (e.g., product reviews) and persist it.
- Save and version your model artifacts (`models/`).
- Wrap with a simple API using **FastAPI** and call it from web/mobile apps.
- Containerize with Docker, or package a desktop app with PyInstaller.
