# How to Run the Ticket Triage System

This guide walks you through running the Transformer-based ticket classification system on your local machine.

---

## Prerequisites

- **Python**: 3.9+ (tested on 3.14.0)
- **OS**: Windows, macOS, or Linux
- **RAM**: 4 GB minimum (8 GB recommended)
- **Storage**: ~500 MB free space

---

## Step 1: Open Project in VS Code

1. Open VS Code
2. File → Open Folder → Navigate to `H:\Downloads\TTS project`
3. Click "Select Folder"

---

## Step 2: Activate the Virtual Environment

A `.venv` folder already exists in the project. VS Code will auto-activate it when you open a terminal.

### Option A: Let VS Code Auto-Activate (Recommended)

1. Open Terminal in VS Code: **Ctrl + `** (backtick)
2. You should see `(.venv)` prefix in the terminal prompt
3. Skip to Step 3

### Option B: Manual Activation

If auto-activation doesn't work, run:

```powershell
.\.venv\Scripts\Activate.ps1
```

You should see the prompt change to show `(.venv)`.

---

## Step 3: Verify Dependencies Are Installed

Before running the app, verify that all required packages are available:

```powershell
.\.venv\Scripts\python.exe -m pip list
```

You should see packages like: `streamlit`, `torch`, `pandas`, `numpy`, etc.

If packages are missing, install them:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## Step 4: Run the Streamlit App

From the terminal (with `.venv` active), run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Expected Output:

```
2026-09-01 XX:XX:XX.XXX Uvicorn server started on :::8501

  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.X.X:8501
```

---

## Step 5: Open the App in Your Browser

Click the **Local URL** link or manually navigate to:

```
http://localhost:8501
```

The app should load with the **Ticket Triage System** header.

---

## What You'll See

### Overview Page
- Read the project problem, solution, workflow, technology stack and capabilities.
- Use **Start Ticket Analysis** or the **Analyze Tickets** navigation button to open the application.

### Ticket Analysis Page
- **Single Ticket Prediction:** enter a subject and description, optionally load the demonstration ticket, then click **Predict Ticket**.
- **Batch Ticket Analysis:** upload a CSV, XLSX or XLS file, confirm the subject and description columns, then click **Run Batch Prediction**.
- Use **Download results CSV** to export the batch predictions.

The web application intentionally keeps the live demonstration focused on these two
workflows. The underlying model remains the same from-scratch Transformer checkpoint.

---

## Stopping the App

Press **Ctrl + C** in the terminal where the app is running.

---

## Troubleshooting

### Port 8501 Already in Use

If you see `Port 8501 is not available`, use a different port:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502
```

Then open `http://localhost:8502` in your browser.

### Virtual Environment Not Activating

Try running directly without activating:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Model Loading Error

Ensure these files exist:
- `checkpoints/best_model.pt` — trained model checkpoint
- `data/vocab.json` — vocabulary file

If missing, check that the project structure matches the expected layout.

### Missing Dependencies

If you see `ModuleNotFoundError`, reinstall requirements:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --force-reinstall
```

---

## Project Structure

```
H:\Projects\TTS\
├── app.py                          # Streamlit UI (main entry point)
├── requirements.txt                # Python dependencies
├── data/
│   ├── vocab.json                  # Tokenizer vocabulary
│   ├── train.csv, val.csv, test.csv
│   └── cleaned.csv
├── checkpoints/
│   ├── best_model.pt               # Trained model
│   └── baseline_epoch14.pt
├── src/
│   ├── model.py                    # Model architecture
│   ├── transformer_core.py         # Transformer encoder
│   ├── tokenizer.py                # Custom tokenizer
│   ├── attention_visualization.py  # Attention visualization
│   ├── train.py                    # Training script
│   └── evaluate.py                 # Evaluation metrics
├── reports/
│   ├── test_results.json           # Final metrics
│   └── test_predictions.csv        # Model predictions
└── HOW_TO_RUN.md                   # This file
```

---

## Command Reference

| Task | Command |
|------|---------|
| Run app | `.\.venv\Scripts\python.exe -m streamlit run app.py` |
| Run on different port | `.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502` |
| Check dependencies | `.\.venv\Scripts\python.exe -m pip list` |
| Install dependencies | `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` |
| Activate venv | `.\.venv\Scripts\Activate.ps1` |
| Test model import | `.\.venv\Scripts\python.exe -c "import src.model; print('OK')"` |

---

## Model Information

- **Architecture**: Custom Transformer Encoder
- **Embedding Dimension**: 256
- **Layers**: 2
- **Attention Heads**: 4
- **Sequence Length**: 100 tokens
- **Output**: Dual-head classification (Category + Priority)
- **Runtime**: CPU-only (no GPU required)

---

## Questions?

If the app doesn't start, check:

1. ✅ Python 3.9+ installed
2. ✅ Virtual environment activated (see `(.venv)` in terminal)
3. ✅ All dependencies installed (`pip list`)
4. ✅ Port 8501 is free (or use `--server.port XXXX`)
5. ✅ Model files exist (`checkpoints/best_model.pt`, `data/vocab.json`)

---

**Last Updated**: 2026-09-01  
**Project**: Ticket Triage System — Transformer-based Multi-Task Classification
