# Project Context: Ticket Triage System

> **Purpose:** This document is the AI-ready source of truth for the current project. It describes the repository as inspected on 2026-10-27. Facts marked **Verified** come from source files, generated artifacts, or commands run during this inspection. Facts marked **Inferred** are reasonable interpretations of implementation evidence. Missing capabilities are explicitly identified; they are not assumed to exist.

## A. Project Overview

### Identity

- **Project name:** Ticket Triage System.
- **One-line description:** A CPU-only Streamlit application that uses a from-scratch Transformer encoder to classify customer-support ticket text into one category and one priority label.
- **Primary problem:** Reduce manual first-pass triage of support tickets by producing consistent category and urgency predictions.
- **Target users:** Academic project evaluators, developers, and users demonstrating or inspecting support-ticket classification. No production user/role model is implemented.
- **Main objectives:**
  - Clean and split customer-support ticket data.
  - Build a training-only custom vocabulary.
  - Train a manually implemented multi-task Transformer without pretrained NLP components.
  - Evaluate category and priority performance honestly, including class-imbalance effects.
  - Provide single-ticket, batch, and attention-inspection workflows.
- **Core value proposition:** An inspectable educational NLP prototype that exposes the tokenizer, Transformer attention, training constraints, predictions, and evaluation artifacts instead of hiding them behind pretrained services.
- **Scope:** Text classification and model inspection for English support-ticket records. Local CPU execution; no persistence or ticket-management workflow.
- **Out of scope:** Ticket creation, assignment, storage, agent accounts, authentication, authorization, production API, external service integration, online learning, and deployment automation.
- **Current status:** The local academic prototype, trained checkpoint, data splits, evaluation reports, and Streamlit demo are present. No production deployment is evidenced.

## B. Product Requirements

### Implemented requirements

- Accept a ticket subject and description in the Streamlit UI.
- Combine the fields, tokenize them with the saved custom vocabulary, pad/truncate to 100 IDs, and predict category plus priority.
- Display category and priority confidence values and top category probabilities for a single ticket.
- Upload CSV, XLSX, or XLS batch files, choose subject and description columns, run CPU inference in batches of 32, display results, and download a CSV.
- Generate a selected Transformer-layer/head attention heatmap and an average-across-heads heatmap.
- Train/evaluate a dual-head classifier with 10 category classes and 3 priority classes.
- Keep vocabulary construction restricted to training data by project design.
- Produce test metrics, per-class reports, confusion matrices, predictions, and baseline-vs-improved comparison artifacts.

### Non-functional requirements and constraints

- Python 3.9+ is documented; the inspected environment is Python 3.11.9.
- CPU-only execution; no CUDA requirement.
- No pretrained model, tokenizer, or embedding.
- No Hugging Face components.
- No `nn.MultiheadAttention`, `nn.TransformerEncoder`, or `nn.TransformerEncoderLayer`.
- Reproducibility seed is 42, with CPU deterministic algorithms requested using `warn_only=True`.
- Local runtime should use an isolated `.venv`.
- The current `requirements.txt` lists package names without version pins.

### Planned or proposed, not implemented

The README proposes larger/cleaner data, better balancing, more tuning, learning-rate scheduling, broader validation, a larger Transformer, and separate pretrained-model benchmarks. These are future directions only.

### Explicitly excluded from current product

There is no database, user identity, login/signup/logout, ticket persistence, route protection, external API, analytics, CI/CD, cloud hosting, or production SLA.

### Acceptance evidence

- Source-level Python compilation passed for all project Python files during inspection.
- The saved final report contains 2,451 test predictions and finite metrics.
- The current environment imports all required packages.
- The Streamlit UI and data workflows are implemented in source, but interactive browser execution was not performed during this inspection.

## C. Technology Stack

| Technology/tool | Version | Purpose | Where used | Required for current architecture? |
|---|---:|---|---|---|
| Python | 3.9+ documented; 3.11.9 inspected | Runtime | All Python files | Yes |
| PyTorch | 2.13.0+cpu inspected; unpinned in requirements | Tensor operations, model, training, inference, checkpointing | `src/model.py`, `src/transformer_core.py`, `src/train.py`, `src/evaluate.py`, `app.py` | Yes |
| pandas | 3.0.5 inspected; unpinned | CSV/Excel and tabular data processing | Data scripts, dataset, app, evaluation | Yes |
| NumPy | 2.4.6 inspected; unpinned | Numerical utilities and plotting/evaluation support | Training, attention, evaluation | Yes |
| scikit-learn | 1.62.0 inspected; unpinned | Stratified splitting and classification metrics | `step2_create_splits.py`, `src/train.py`, `src/evaluate.py` | Yes for data preparation/evaluation |
| Matplotlib | 3.11.1 inspected; unpinned | Confusion matrices, metric charts, attention heatmaps | `src/evaluate.py`, `src/attention_visualization.py` | Yes for reports/attention |
| Streamlit | Imported in inspected environment; requirements unpinned | Local web UI | `app.py` | Yes for UI |
| openpyxl | 3.1.5 inspected; unpinned | XLSX upload reading | `app.py` | Required for XLSX batch input |
| xlrd | Listed in requirements; runtime import not separately verified | XLS upload reading through pandas | `app.py` | Required for legacy `.xls` input |
| JSON / pathlib / argparse / re | Python standard library | Vocabulary, paths, CLI, tokenization | Multiple source files | Yes as used |
| Database/auth/API/CI framework | None found | Not present | Repository-wide inspection | No |

## D. Project Architecture

### High-level architecture

The system is a local, file-backed ML pipeline plus a Streamlit inference surface:

```mermaid
flowchart LR
    raw["data/Ticketsdataset.csv"] --> clean["step1_clean_data.py"]
    clean --> cleaned["data/cleaned.csv"]
    cleaned --> split["step2_create_splits.py"]
    split --> splits["train.csv / val.csv / test.csv"]
    splits --> vocab["CustomTokenizer\ntrain vocabulary -> data/vocab.json"]
    vocab --> train["src/train.py"]
    splits --> train
    train --> checkpoint["checkpoints/best_model.pt"]
    checkpoint --> eval["src/evaluate.py"]
    splits --> eval
    eval --> reports["reports/*.json, *.csv, *.png"]
    checkpoint --> app["app.py / Streamlit"]
    vocab --> app
    app --> single["Single prediction"]
    app --> batch["Batch prediction CSV/XLSX/XLS"]
    app --> attention["Attention heatmaps"]
```

### Model data flow

```mermaid
flowchart TD
    text["Subject + description/text"] --> tok["Lowercase word/punctuation tokenizer"]
    tok --> ids["BOS + token IDs + EOS"]
    ids --> pad["Pad/truncate to 100"]
    pad --> emb["Trainable embedding, 256 dimensions"]
    emb --> pos["Sinusoidal positional encoding"]
    pos --> enc["2 manual post-norm Transformer layers\n4 heads, head size 64"]
    enc --> bos["Encoded BOS position"]
    bos --> cat["Linear 256 -> 10 category logits"]
    bos --> pri["Linear 256 -> 3 priority logits"]
    enc --> attn["Attention weights per layer/head"]
```

### Major subsystems

- **Data preparation:** `step1_clean_data.py` filters English rows, combines subject/body into `text`, maps `queue` to `category`, removes unused columns and invalid rows, and writes `data/cleaned.csv`. `step2_create_splits.py` creates 70/15/15 stratified-by-category splits with seed 42 and integrity checks.
- **Tokenization:** `src/tokenizer.py` implements deterministic word-level tokenization. Special IDs are PAD=0, UNK=1, BOS=2, EOS=3. `data/vocab.json` contains 4,884 total tokens and is loaded for inference/training.
- **Dataset:** `src/dataset.py` validates `text`, `category`, and `priority`, produces fixed-length `input_ids`, and maps labels using the canonical mappings in `src/model.py`.
- **Model:** `src/model.py` combines an embedding, sinusoidal positional encoding, manual Transformer encoder, and separate category/priority linear heads. It returns logits plus attention weights.
- **Training:** `src/train.py` uses class-weighted CrossEntropyLoss for both tasks, sums the two losses, uses AdamW, validates on `val.csv`, saves the lowest validation-loss checkpoint, and applies early stopping.
- **Evaluation:** `src/evaluate.py` loads the final checkpoint and vocabulary, evaluates only `test.csv`, computes accuracy/precision/recall/F1, writes reports and plots.
- **UI:** `app.py` caches the model/tokenizer, keeps all inference on CPU, and exposes three tabs.

### Authentication, authorization, and database access

Not applicable. The app has no authentication, authorization, sessions beyond Streamlit widget/session state, database, migrations, or persistent application data store.

### Error handling and validation

- Missing vocabulary/checkpoint and malformed checkpoint config stop the Streamlit app with an error message.
- Dataset loading validates required columns, missing labels/text, and unknown labels.
- Batch upload rejects unsupported extensions, empty files, and read failures.
- Prediction and attention actions catch exceptions and display errors in the UI.
- Batch column matching uses candidate names and falls back to the first/second available columns; this fallback can be semantically wrong for arbitrary files.
- HTML is inserted with `unsafe_allow_html=True` in the UI; input-derived values are interpolated in some markup, so production hardening would be required.

## E. Repository Structure

| Path | Responsibility and dependencies | Modification risk |
|---|---|---|
| `app.py` | Streamlit entry point; loads `data/vocab.json` and `checkpoints/best_model.pt`; calls tokenizer/model/attention modules; renders all workflows and CSS. | High: UI/model contract changes can break the demo. |
| `src/tokenizer.py` | Custom tokenizer, vocabulary build/load/save, encoding and fixed-length padding. | High: must remain compatible with `vocab.json` and checkpoints. |
| `src/model.py` | Label mappings, `TicketTriageModel`, prediction helpers, parameter counting. | High: checkpoint state/config compatibility. |
| `src/transformer_core.py` | Manual multi-head attention, feed-forward network, encoder layers, sinusoidal positions, encoder stack. | High: checkpoint architecture compatibility. |
| `src/dataset.py` | CSV-backed PyTorch Dataset/DataLoaders and dataset tests. | Medium/high: training/evaluation input contract. |
| `src/train.py` | CPU training, class weights, validation, early stopping, checkpoint format. | High: changes affect model artifacts and results. |
| `src/evaluate.py` | Final test evaluation, reports, confusion matrices, predictions. | Medium: output/report contract. |
| `src/attention_visualization.py` | Attention extraction, trimming padded positions, heatmap generation under `reports/attention/`. | Medium: UI attention workflow depends on it. |
| `src/evaluate_step11.py` | Empty placeholder file; no implementation. | Safe to modify in isolation, but no current behavior depends on it. |
| `step1_clean_data.py` | Raw-to-cleaned data transformation. | High for reproducibility of downstream splits. |
| `step2_create_splits.py` | Stratified train/validation/test creation and integrity checks. | High for reproducibility and metric comparability. |
| `data/` | Raw, cleaned, split CSVs and saved vocabulary. | High: model and reports depend on exact files. |
| `checkpoints/` | Baseline and improved PyTorch checkpoint artifacts. | High: runtime requires `best_model.pt`. |
| `reports/` | Saved predictions, metrics, comparisons, confusion matrices, charts, attention images. | Low to regenerate, but reports are evidence. |
| `README.md` | Project overview, architecture, metrics, constraints, setup, status, limitations. | Documentation only, but authoritative for stated requirements. |
| `HOW_TO_RUN.md` | Local setup and Streamlit operation guide. | Documentation only; commands should stay aligned with source. |
| `requirements.txt` | Unpinned runtime dependency names. | High for environment reproducibility. |
| `.gitignore` | Ignores environments, bytecode, IDE files, and OS files. | Low. |
| `.venv/` | Local virtual environment; ignored and not part of portable source. | Do not document or transfer its contents as source. |

## F. Features and User Workflows

### Single Ticket prediction

- **Purpose/user:** A demonstrator enters one customer-support ticket and receives predicted category and priority.
- **Entry point:** Streamlit tab `01 Single Ticket`.
- **Workflow:** Enter subject and description, optionally load the built-in example, click `Predict Ticket`, combine fields with a space, encode with the loaded vocabulary, run CPU inference, apply softmax, and display the top category/priority, confidence, and top three category probabilities.
- **Relevant code:** `app.py` functions `tab_single` and `predict_single`; `src/tokenizer.py`; `src/model.py`.
- **Data source:** `data/vocab.json` and `checkpoints/best_model.pt`; no database or live service.
- **Validation/errors:** Empty combined input is rejected; model exceptions are shown in the UI.
- **Status:** Implemented in source; interactive browser execution not verified in this inspection.
- **Limitations:** Confidence is the raw softmax maximum, not calibrated confidence. Predictions are limited to the training label set and a 100-token sequence.

### Batch Analysis

- **Purpose/user:** A user classifies many tickets from a local file.
- **Entry point:** Streamlit tab `02 Batch Analysis`.
- **Workflow:** Upload CSV/XLSX/XLS, read it with pandas, infer likely subject/description columns or fall back to available columns, select columns, click `Run Batch Prediction`, concatenate each row’s values, run batches of 32, append predictions/confidences, display counts/table, and download `ticket_triage_predictions.csv`.
- **Relevant code:** `app.py` functions `tab_batch`, `read_file`, and `predict_batch`.
- **Data source:** User-uploaded file; no persistence after the Streamlit interaction.
- **Validation/errors:** Unsupported types, empty files, read errors, and inference exceptions are handled. There is no explicit schema validation beyond available columns.
- **Status:** Implemented in source; presentation fixture `ticket_triage_presentation_test.csv` has 15 rows and columns `subject`, `description`.
- **Limitations:** Upload size limits, privacy handling, malformed-row policy, and confidence calibration are not specified. The UI displays only selected confidence columns even though internal top-three category values are computed.

### Attention Analysis

- **Purpose/user:** A user inspects attention patterns for academic/model interpretation.
- **Entry point:** Streamlit tab `03 Attention`.
- **Workflow:** Enter/load a ticket, select layer 1-2 and head 1-4, click `Analyze Attention`, run prediction and attention extraction, remove PAD positions, save selected-head and average-head heatmaps under `reports/attention/`, and display the selected image alongside predicted labels.
- **Relevant code:** `app.py` `tab_attention`; `src/attention_visualization.py`; `src/model.py`; `src/transformer_core.py`.
- **Data source:** Loaded checkpoint/vocabulary and the entered text.
- **Validation/errors:** Empty input, invalid layer/head, missing artifacts, non-finite attention, and inference exceptions are handled.
- **Status:** Implemented in source; two sample attention PNGs exist.
- **Limitations:** Attention is explicitly an inspection visualization, not a definitive causal explanation. Generated images overwrite the same layer/head filenames.

### Data/training/evaluation workflow

1. `step1_clean_data.py` reads the raw 28,587-row CSV, filters `language == 'en'`, derives `text` and `category`, and writes the cleaned file.
2. `step2_create_splits.py` creates 70%/15%/15% category-stratified splits. Current files contain 11,436 train, 2,451 validation, and 2,451 test rows.
3. Vocabulary construction is intended to use only `train.csv`; the saved vocabulary has 4,884 entries.
4. `src/train.py` trains on train data, validates on validation data, saves `best_model.pt`, and never uses test labels for optimization.
5. `src/evaluate.py` evaluates the saved checkpoint on test data and writes reports.
6. `app.py` uses the saved vocabulary/checkpoint for local inference.

## G. UI/UX and Design System

- **Visual identity:** Dark, high-contrast technical dashboard with blue accent, green/yellow/red status and priority signals, rounded panels, gradients, shadows, and wide layout.
- **Palette from `app.py`:** Background near `#050505`; panel colors near `#0d0d0f`/`#111113`; light text `#f5f5f5`; muted text `#a1a1aa`; blue accent `#4f6bff`; success `#4ade80`; warning `#fbbf24`; danger `#f87171`.
- **Typography:** No custom font is configured; Streamlit/browser defaults apply. The UI uses large bold headings and uppercase letter-spaced labels.
- **Layout:** Wide Streamlit page with collapsed hidden sidebar, header/status panel, tab navigation, two-column input/result areas, panels, metric cards, probability rows, tables, and expanders.
- **Responsive behavior:** CSS switches metric grids to one column and probability rows to stacked layout below 768px. Other Streamlit responsive behavior is framework-provided.
- **Navigation:** Three tabs; no URL routing or persistent navigation.
- **Reusable components:** CSS classes and rendering helpers such as `render_prediction_card`, `render_probability_list`, `priority_tag`, and `pbadge` (the latter two are not central to the visible workflow).
- **Interaction patterns:** Load Example, Predict Ticket, Run Batch Prediction, Analyze Attention, selectboxes, file uploader, progress bar, dataframe, CSV download, and expanders.
- **Accessibility:** Streamlit controls provide framework semantics, but custom HTML/CSS and color-only status cues are not documented as accessibility-tested. No explicit WCAG audit is present.
- **Constraints not to change casually:** Keep the dark technical visual identity, three-tab workflow, CPU-only messaging, label naming, and model-inspection framing unless requirements change.
- **Confirmed vs inferred:** Colors/layout are confirmed from CSS. Formal design tokens, approved breakpoints beyond 768px, accessibility targets, and typography decisions are not separately documented and should be treated as inferred.

## H. Database and Data Model

### Database status

No database technology, connection string, schema migration, trigger, row-level security policy, or seed system exists in the inspected repository. The system is file-backed.

### CSV data model

**Raw `data/Ticketsdataset.csv` (28,587 rows, 16 columns):**

`subject`, `body`, `answer`, `type`, `queue`, `priority`, `language`, `version`, `tag_1` through `tag_8`.

**Cleaned/split CSVs (8 columns):**

`subject`, `body`, `type`, `queue`, `priority`, `language`, `text`, `category`.

The cleaning script derives `text` from subject/body, copies `queue` to `category`, removes `answer`, `version`, and tag columns, filters to English, and removes rows missing/empty in `text`, `category`, or `priority`.

**Labels:**

- Categories: Technical Support, Product Support, Customer Service, IT Support, Billing and Payments, Returns and Exchanges, Service Outages and Maintenance, Sales and Pre-Sales, Human Resources, General Inquiry.
- Priorities: low, medium, high.

Current cleaned distribution is: 16,338 rows; categories range from 4,737 Technical Support to 236 General Inquiry; priorities are medium 6,618, high 6,346, low 3,374.

**Relationships/constraints:** There are no relational foreign keys. Dataset-level constraints are enforced procedurally by `TicketDataset` and data-preparation checks. Split overlap and within-split duplicate checks are implemented by `step2_create_splits.py`; their historical output is not independently rerun in this inspection.

### Model artifact data model

`data/vocab.json` stores token-to-ID mapping, tokenizer limits, and special-token metadata. `best_model.pt` stores model state, optimizer state, epoch, validation metrics, model/training config, class weights, and seed. Never treat checkpoint internals as a database schema.

## I. API and Integrations

There is no HTTP API or external service integration. The only interfaces are:

| Interface | Details |
|---|---|
| Streamlit local server | `streamlit run app.py`; default documented URL `http://localhost:8501`. It serves UI and performs inference in-process. |
| Local file upload | CSV, XLSX, and XLS through Streamlit uploader and pandas. |
| Local file download | Generated predictions CSV through Streamlit download button. |
| Python CLI scripts | `step1_clean_data.py`, `step2_create_splits.py`, `src/train.py`, and `src/evaluate.py`. |

No API authentication, endpoint contract, request schema beyond the UI/file behavior, rate limit, or external credentials exist. Environment variable names are not used by project code; `.env` is ignored but no `.env` configuration is documented.

## J. Authentication and Security

- **Authentication provider/methods:** None.
- **Login/session:** No application login. Streamlit session state is used for widget/results state only.
- **Authorization/data isolation:** None. Anyone who can reach the local Streamlit process can use its visible functions; no user-specific data isolation exists.
- **Input validation:** Dataset and file extension checks exist; free text is accepted; batch columns have heuristic fallback. There is no formal sanitization layer.
- **Secrets:** No secrets, tokens, private keys, or credentials were found or reproduced. The project does not define environment variables.
- **Transport/headers:** No custom security headers or TLS configuration exists in source.
- **Security concerns:** `unsafe_allow_html=True` is used extensively, and some values are interpolated into HTML. This is acceptable for a controlled academic demo only after careful input review; it should be hardened before exposing the app to untrusted users. Uploaded data is processed in memory and has no documented retention/deletion policy. The local app has no authentication or access control.
- **Operational concern:** The app loads a PyTorch checkpoint with `torch.load`; checkpoints must be treated as trusted artifacts. Do not load arbitrary user-supplied checkpoints.

## K. Environment Setup and Execution

### Prerequisites

- Windows, macOS, or Linux according to documentation; commands below are Windows PowerShell.
- Python 3.9+ documented. Current inspected `.venv` uses Python 3.11.9.
- 4 GB RAM minimum / 8 GB recommended and approximately 500 MB storage are documented estimates.
- An isolated `.venv` is expected. Follow the repository’s environment policy: do not install project packages globally.

### Verified/documented commands

```powershell
cd H:\Projects\TTS
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502
.\.venv\Scripts\python.exe src\train.py
.\.venv\Scripts\python.exe src\train.py --resume
.\.venv\Scripts\python.exe src\evaluate.py
.\.venv\Scripts\python.exe -c "import src.model; print('OK')"
```

The first command requires an existing environment and may be blocked by PowerShell execution policy. The direct executable command avoids activation. The app defaults to `http://localhost:8501`.

### Data generation commands

The scripts have `if __name__ == '__main__'` entry points and use relative paths, so run from the project root:

```powershell
.\.venv\Scripts\python.exe step1_clean_data.py
.\.venv\Scripts\python.exe step2_create_splits.py
```

These commands regenerate downstream data and can change reproducibility if inputs or code differ. Vocabulary generation is implemented as a tokenizer method and is not exposed as a separate root command in the current repository; preserve the saved `data/vocab.json` for the current checkpoint.

### Package configuration

`requirements.txt` contains: `torch`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `streamlit`, `openpyxl`, `xlrd`. Versions are not pinned. The inspected environment imported the required runtime packages successfully.

### Testing/type checking/linting

No pytest configuration, test directory, mypy/Pyright configuration, lint configuration, or CI command exists. Several source files expose `run_tests()` or `__main__` assertions, but there is no unified test runner. Python compilation was verified during this inspection.

### Troubleshooting

- Missing checkpoint/vocabulary: verify `checkpoints/best_model.pt` and `data/vocab.json` exist.
- Port conflict: use `--server.port 8502` or another free port.
- PowerShell activation failure: call `.\.venv\Scripts\python.exe` directly.
- Missing packages: install `requirements.txt` inside `.venv` using `python -m pip`.
- Batch read failure: confirm file extension, readability, and at least one usable subject/description column.

### Deployment

No verified deployment process exists. The documented workflow is local execution only.

## L. Testing and Quality Assurance

### Existing checks

- `step1_clean_data.py`: integrity checks for missing fields, removed columns, category/priority values, duplicate columns, and successful reload.
- `step2_create_splits.py`: total row count, overlap by text, within-split duplicates, missing values, class coverage, and distribution reporting.
- `src/dataset.py`: dataset sizes, tensor shapes/types, label ranges, sequence length, and token-range checks in its script entry point.
- `src/model.py`, `src/transformer_core.py`, `src/tokenizer.py`: module-level test functions for shapes, attention/model behavior, tokenization, and vocabulary behavior.
- `src/train.py`: pre-training model sanity checks and finite-loss/gradient checks.
- `src/evaluate.py`: evaluation sanity checks for test count, predictions, class matrix shapes, finite metrics, CPU device, eval mode, vocabulary size, and checkpoint presence.

### Verified during this inspection

- All project `.py` files compiled successfully with `py_compile`.
- Runtime imports and versions were verified in `.venv`.
- Saved report metadata and checkpoint metadata were read successfully.
- The full training, evaluation, and interactive Streamlit workflows were not rerun because they are materially more expensive or require browser interaction.

### Important quality gaps

- No automated test runner or CI.
- No browser end-to-end test of the Streamlit tabs.
- No formal regression test for checkpoint loading against the current source.
- No calibration, robustness, adversarial-input, privacy, upload-size, or accessibility testing.
- `src/evaluate_step11.py` is empty despite the README referring to a Step 11 comparison artifact.
- Documentation says Python 3.14 was tested, but the inspected environment is Python 3.11.9; version compatibility should be reverified before changing environments.

## M. Deployment and Infrastructure

- **Hosting:** None evidenced; local Streamlit only.
- **Build/output:** No frontend build. Streamlit executes `app.py`; reports/checkpoints/data are file artifacts.
- **Environment configuration:** No project environment variables; dependency installation is requirements-file based.
- **Domains/routing:** None.
- **CI/CD:** None; no Git repository metadata was present at `H:\Projects\TTS` and no workflow configuration was found.
- **Database hosting:** None.
- **External dependencies:** Python packages only; no external runtime service.
- **Production readiness gaps:** No auth, TLS, headers, request limits, secret policy, logging/monitoring, health check, API contract, model version registry, artifact integrity verification, rollback process, or deployment target.
- **Recovery:** Preserve the raw/cleaned/split data, vocabulary, checkpoint, requirements, and reports together. No automated backup or rollback mechanism is implemented.

## N. Current Status and Roadmap

### 1. Implemented and verified

- Source structure, dependency list, CPU-only architecture, label mappings, tokenizer, model, training/evaluation code, and three UI workflows exist.
- Current data artifact shapes and label distributions were inspected.
- `data/vocab.json` contains 4,884 tokens.
- `checkpoints/best_model.pt` loads and records epoch 16, seed 42, and the final model configuration.
- `reports/test_results.json`, baseline results, and comparison JSON exist.
- Python syntax compilation and runtime imports passed.

### 2. Implemented but not verified interactively

- Streamlit startup and browser rendering.
- Single-ticket prediction through the UI.
- CSV/XLSX/XLS upload and download through the UI.
- Attention heatmap generation initiated from the UI.
- Full rerun of data cleaning, splitting, training, and evaluation.

### 3. Partially implemented

- Step 11 comparison is represented by generated reports, but `src/evaluate_step11.py` is empty.
- Batch schema handling works for common names but falls back heuristically for arbitrary schemas.
- Environment reproducibility is described, but dependency versions are unpinned.
- Test functions exist, but they are not integrated into an automated test command.

### 4. Planned but not implemented

- Larger/cleaner dataset.
- Additional class balancing and hyperparameter experiments.
- Learning-rate scheduling and broader validation.
- Larger Transformer configuration.
- Separate pretrained-model benchmark if academic constraints are relaxed.
- Production API, authentication, persistence, deployment, monitoring, and operations.

### 5. Known bugs/risks

- Raw softmax values are shown as confidence without calibration.
- Custom HTML rendering and untrusted input handling need security review before public exposure.
- No upload size, row-count, timeout, or memory guard is documented.
- Some UI helper functions and CSS naming are unused/inconsistent, indicating cleanup debt.
- Current best model trades raw accuracy for macro-F1 improvements; it should not be described as production-grade.

### 6. Technical debt

- Unpinned dependencies.
- Empty Step 11 source file.
- No unified tests, linting, typing, CI, or deployment configuration.
- Large binary/data artifacts are local files with no versioning metadata available.
- Relative paths in training/data scripts require execution from the project root.
- No model/data version identifiers beyond filenames and checkpoint metadata.

### 7. Recommended next steps

1. Add a focused automated test suite for tokenizer, checkpoint loading, prediction shapes, batch schema handling, and attention indices.
2. Pin and record a supported Python/package environment.
3. Add model/data artifact version metadata and reproducible evaluation commands.
4. Harden HTML/input handling, add upload limits, and define privacy/retention rules before network exposure.
5. Implement or remove the empty Step 11 script and document the comparison-generation path.
6. Establish a deployment target only after authentication, logging, health checks, and rollback requirements are defined.

## O. Project Decisions and Constraints

| Decision/constraint | Reason | Consequence | Confidence |
|---|---|---|---|
| Build a Transformer from scratch | Academic requirement and inspectability | More implementation/training complexity; no pretrained knowledge | Confirmed by README/source |
| Avoid pretrained models/tokenizers/embeddings and Hugging Face | Explicit academic constraint | Lower baseline capability and slower CPU experimentation | Confirmed |
| Implement attention manually | Academic requirement and attention inspection | Direct access to attention matrices; more correctness burden | Confirmed |
| Use one shared encoder with category and priority heads | Multi-task classification design | Shared representation supports both outputs; tasks may compete | Confirmed |
| Use BOS representation instead of padded pooling | Source documents BOS as sequence-level representation | Prediction depends on BOS attention aggregation | Confirmed in source |
| Use 100-token fixed sequences | Model/config and tokenizer design | Long tickets are truncated; short tickets are padded | Confirmed |
| Build vocabulary from train only | Prevent data leakage | Unknown validation/test words map to UNK | Confirmed |
| Stratify splits by category at 70/15/15 | Preserve category representation | Priority is checked but not the split stratification key | Confirmed |
| Use class-weighted losses in improved run | Improve minority-class recognition | Macro F1 rose while accuracy fell in final comparison | Confirmed |
| Use CPU-only inference/training | Explicit project constraint and portability | Slower experimentation; no GPU dependency | Confirmed |
| Use Streamlit local demo | Fast academic demonstration | No formal API, auth, persistence, or production deployment | Confirmed |
| Treat attention as inspection, not proof of explanation | README/module caveat | Heatmaps must not be presented as causal explanations | Confirmed |

No documented alternative architecture decision record or Git history was available.

## P. Glossary and Domain Knowledge

- **Ticket:** A customer-support record represented by subject/body text and labels.
- **Subject:** Short ticket summary; combined with description/body before inference.
- **Body/description:** Main customer issue text. The application calls the second interactive field `Description`; dataset source calls it `body`.
- **Category:** One of 10 support queues/classes, derived from raw `queue`.
- **Priority:** One of `low`, `medium`, or `high`.
- **Multi-task classification:** One shared text encoder feeds separate category and priority prediction heads.
- **Vocabulary:** Saved token-to-ID mapping built from training text only.
- **BOS/EOS/PAD/UNK:** Beginning-of-sequence, end-of-sequence, padding, and unknown special tokens.
- **Token:** A lowercase word/number token or punctuation character emitted by the custom regex tokenizer.
- **Attention head:** One of four parallel scaled dot-product attention subspaces in a Transformer layer.
- **Attention matrix:** Rows are query tokens and columns are attended key tokens; padded positions are trimmed for heatmaps.
- **Checkpoint:** PyTorch artifact containing model weights plus training/config metadata; `best_model.pt` is the current improved checkpoint.
- **Macro F1:** Average F1 across classes, giving each class equal weight; useful for class-imbalance analysis.
- **Weighted F1:** F1 averaged using class support as weights.
- **Baseline:** Step 7 checkpoint `baseline_epoch14.pt`.
- **Improved/current best:** Class-weighted Step 10 checkpoint `best_model.pt`, evaluated in the saved final reports.
- **CPU-only:** The project intentionally runs inference/training on CPU and does not require CUDA.

## Q. Documentation Generation Guide

Use this file as the first project context, then use the listed source/artifact paths as evidence when a document needs details beyond the summary.

| Document type | Primary authoritative sections | Additional evidence needed |
|---|---|---|
| PRD / BRD | A, B, F, N, P | Stakeholder goals, user research, business KPIs, approval decisions; these are not in the repository. |
| SRS | B, F, I, J, K | Formal requirement IDs, acceptance tests, operational constraints, and stakeholder sign-off. |
| TDD / architecture document | C, D, E, O | Exact source excerpts and any approved future architecture decisions. |
| Database documentation | H | There is no database; document the CSV/checkpoint artifact model instead unless a new datastore is introduced. |
| API documentation | I | There is no HTTP API. Describe Streamlit/file/CLI interfaces or inspect a future API implementation. |
| User manual | F, G, K | Browser screenshots and a verified interactive run would improve procedural detail. |
| Installation/deployment guide | K, M | Target host, network policy, pinned environment, and verified deployment commands. |
| Test plan/test cases | L plus B/F | Expected fixtures, risk priorities, and an executed test environment. |
| QA report | L, N, reports artifacts | Fresh test runs, defect reproduction, browser/device matrix, and timestamps. |
| Security review | J, I, K, M | Threat model, deployment topology, network exposure, dependency scan, and code review of HTML/input handling. |
| Proposal/implementation plan | N, O plus gaps in B/M | Scope approval, resources, milestones, and measurable success criteria. |
| Handover document | C, D, E, K, N | Access ownership, backup locations, operational contacts, and verified runbook. |
| Presentation/executive summary | A, F, N, reports artifacts | Audience, time limit, approved claims, and selected charts/screenshots. |
| Release notes/changelog | N, reports artifacts, source diff | Release identifier, change list, migration/deployment status, and regression results. |

When generating documents, preserve the distinction between **implemented**, **verified**, **inferred**, **planned**, and **missing**. For quantitative claims, prefer the saved JSON reports and checkpoint metadata over prose summaries. Do not disclose raw dataset rows, credentials, or private environment contents unless specifically required and authorized.

## R. AI Instructions and Reliability Rules

1. Treat verified implementation details and saved artifacts as authoritative for what currently exists.
2. Treat explicit requirements and constraints in the README/source as authoritative for intended behavior.
3. Never confuse implemented features with proposed, future, or recommended features.
4. Never invent APIs, database tables, fields, dependencies, test results, deployment targets, or business rules.
5. Explicitly identify missing information, unverified behavior, and assumptions.
6. Preserve the existing design, architecture, model constraints, label mappings, and business terminology unless asked to change them.
7. Use the actual source and report paths named here when more detailed evidence is needed.
8. Treat `best_model.pt`, `data/vocab.json`, and the split CSVs as a matched artifact set; changing one can invalidate reproducibility.
9. Do not present softmax outputs as calibrated probabilities or attention heatmaps as causal explanations.
10. Do not claim production readiness, deployment, authentication, database support, or API support.
11. Do not reproduce credentials, tokens, private keys, secret values, or sensitive raw ticket content.
12. For new documentation, state the inspection/evidence date and label newly proposed behavior as proposed.
13. For metrics, include the evaluated split, checkpoint, sample count, metric definition, and whether the value came from a saved report or a fresh run.
14. When evidence conflicts, report the conflict: for example, documentation says Python 3.14 was tested while this inspection used Python 3.11.9, and the requirements file does not pin package versions.
15. Before asserting a command works, distinguish commands verified during this inspection from commands merely documented in repository files.
