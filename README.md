# Ticket Triage System

## 1. Project Overview

This project builds a CPU-only, from-scratch Transformer-based ticket triage system for customer support data. The goal is to classify each support ticket into:

1. a category label
2. a priority label

The system accepts a ticket as a combination of its subject and description, then predicts both outputs from a single shared text representation. This is a multi-task classification problem: the same encoded ticket sequence is passed through one Transformer backbone, and two separate heads produce the category and priority predictions.

The system is designed for a college AI/ML final project and is intentionally built without pretrained weights, pretrained tokenizers, pretrained embeddings, or Hugging Face components.

## 2. Key Features

- custom tokenizer built from scratch
- vocabulary built from training data only
- manual Transformer encoder implemented without high-level PyTorch Transformer APIs
- manual multi-head self-attention
- multi-task learning with separate classification heads
- category classification (10 classes)
- priority classification (3 classes)
- class-weighted CrossEntropyLoss
- CPU-only training and inference
- Streamlit single-ticket demo
- CSV/Excel batch upload support
- confidence scores and probability output
- attention visualization by layer and head
- confusion matrices and evaluation reports
- final test-set evaluation

## 3. Model Architecture

The model follows this pipeline:

Raw Ticket
↓
Subject + Description
↓
Custom Tokenizer
↓
Token IDs
↓
Embedding
↓
Positional Information
↓
Transformer Encoder
↓
Shared Representation
↙                         ↘
Category Head          Priority Head

The project uses a manually implemented Transformer encoder with the following configuration:

- vocabulary size: 4,884
- sequence length: 100
- embedding dimension: 256
- Transformer layers: 2
- attention heads: 4
- head dimension: 64
- FFN hidden dimension: 1024
- dropout: 0.1
- trainable parameters: 2,833,165

The attention mechanism is implemented manually and follows the standard formulation:

Q = XWq
K = XWk
V = XWv

Attention scores:

QK^T / sqrt(d_k)

Then a softmax is applied, and the result is used as a weighted combination of V.

This project does not use PyTorch high-level attention APIs such as nn.MultiheadAttention, nn.TransformerEncoder, or nn.TransformerEncoderLayer.

## 4. Dataset

The project uses a cleaned customer support ticket dataset containing support ticket text and labels. The final data pipeline is:

- original dataset: data/Ticketsdataset.csv
- cleaned dataset: data/cleaned.csv
- train split: data/train.csv
- validation split: data/val.csv
- test split: data/test.csv

Split sizes:

- train: 11,436
- validation: 2,451
- test: 2,451

Category labels (10 classes):

- Technical Support
- Product Support
- Customer Service
- IT Support
- Billing and Payments
- Returns and Exchanges
- Service Outages and Maintenance
- Sales and Pre-Sales
- Human Resources
- General Inquiry

Priority labels (3 classes):

- low
- medium
- high

The training vocabulary is built from the training data only, and the test set is never used to construct the vocabulary.

## 5. Data Processing

The cleaning and preprocessing steps follow the project workflow:

- filter to English tickets
- combine subject and body/description into a single text field
- remove invalid or empty rows
- standardize category and priority labels
- create train/validation/test splits
- build the vocabulary from the training data only
- tokenize ticket text using the custom tokenizer
- pad or truncate sequences to length 100

The custom tokenizer is word-level and includes special tokens for padding, unknown words, beginning-of-sequence, and end-of-sequence. It is implemented in src/tokenizer.py.

The vocabulary is created without using the test set, in line with the project requirement to avoid data leakage.

## 6. Training

The final improved training configuration used in this project is:

- optimizer: AdamW
- learning rate: 0.0003
- weight decay: 0.01
- batch size: 32
- maximum epochs: 25
- early stopping patience: 5
- random seed: 42
- device: CPU only

The training pipeline uses class-weighted CrossEntropyLoss for both tasks. The class weights are calculated strictly from train.csv. This is intended to improve minority-class behavior without changing the architecture or test set usage.

The project does not claim that this guarantees higher raw accuracy; the results are reported honestly below.

## 7. Model Performance

The verified final comparison comes from the Step 11 evaluation and the actual project reports.

### Baseline

| Task | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Category | 36.47% | 20.79% | 29.09% |
| Priority | 45.70% | 33.43% | 40.10% |

### Improved model (current best checkpoint)

| Task | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Category | 32.11% | 33.81% | 30.23% |
| Priority | 43.00% | 42.72% | 43.38% |

This is an important tradeoff: the class-weighted model improves minority-class recognition as reflected in Macro F1, but raw accuracy is lower than the baseline. This is not hidden or exaggerated. The project reports the model as a modest but functional from-scratch Transformer baseline rather than a production-grade NLP system.

The improved model also gave non-zero predictions to all category classes, which is a meaningful improvement in class coverage compared to the baseline.

## 8. Confusion Matrices

The project saves both baseline and final confusion matrices under the reports folder:

- reports/baseline_category_confusion_matrix.png
- reports/baseline_priority_confusion_matrix.png
- reports/category_confusion_matrix.png
- reports/priority_confusion_matrix.png

These plots help inspect which classes are being confused most often and are useful for explaining the model's strengths and weaknesses. The baseline matrices document the Step 7 model, while the final matrices reflect the improved Step 10 model and the final evaluation.

## 9. Attention Visualization

The project includes a manual attention inspection feature that can visualize attention weights by layer and head. The attention matrices are interpreted as:

- row = query token
- column = attended key token

This lets a user inspect which tokens the Transformer focuses on for a given ticket. Visualizations are saved under:

- reports/attention/

This is a model inspection tool and should not be treated as a definitive explanation of why a prediction was made. It is best understood as an attention visualization for academic inspection.

## 10. Streamlit Demo

The application is available in app.py and includes three tabs:

1. Single Ticket
2. Batch Upload
3. Attention Visualization

### Single Ticket

The user can enter a subject and description, then obtain:

- predicted category
- predicted priority
- category confidence
- priority confidence
- top probability distribution for category
- priority distribution

### Batch Upload

The batch interface supports:

- CSV files
- XLSX files
- XLS files
- dynamic mapping of subject and description columns
- batched inference
- output columns with predictions and confidence values
- CSV download
- progress indicator for larger files

### Attention Visualization

The attention tab allows the user to:

- input a ticket
- select a Transformer layer
- select an attention head
- view the attention heatmap
- inspect the prediction alongside the visualization

## 11. Project Structure

Current project structure:

```text
H:\Projects\TTS
├── .gitignore
├── README.md
├── requirements.txt
├── step1_clean_data.py
├── step2_create_splits.py
├── app.py
├── checkpoints/
│   ├── baseline_epoch14.pt
│   └── best_model.pt
├── data/
│   ├── Ticketsdataset.csv
│   ├── cleaned.csv
│   ├── train.csv
│   ├── val.csv
│   ├── test.csv
│   └── vocab.json
├── reports/
│   ├── baseline_test_predictions.csv
│   ├── baseline_test_results.json
│   ├── baseline_category_confusion_matrix.png
│   ├── baseline_priority_confusion_matrix.png
│   ├── category_confusion_matrix.png
│   ├── priority_confusion_matrix.png
│   ├── task_metrics.png
│   ├── test_predictions.csv
│   ├── test_results.json
│   ├── step11_comparison.json
│   ├── step11_comparison.png
│   └── attention/
│       ├── layer_1_avg_heads.png
│       └── layer_1_head_1.png
└── src/
    ├── attention_visualization.py
    ├── dataset.py
    ├── evaluate.py
    ├── evaluate_step11.py
    ├── model.py
    ├── tokenizer.py
    ├── train.py
    └── transformer_core.py
```

## 12. Installation

This project is intended to run in an isolated virtual environment. The Windows project environment is located at:

H:\Projects\TTS\.venv\Scripts\python.exe

Windows PowerShell commands:

```powershell
cd H:\Projects\TTS
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell execution policy blocks activation, use the Python executable directly:

```powershell
cd H:\Projects\TTS
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

No CUDA setup is required because the project is CPU-only.

## 13. Running the Application

To run the Streamlit demo:

```powershell
cd H:\Projects\TTS
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app is served locally at:

http://localhost:8501

## 14. Training

To train the model from scratch:

```powershell
cd H:\Projects\TTS
.\.venv\Scripts\python.exe src\train.py
```

Resume support is also present in the training script:

```powershell
cd H:\Projects\TTS
.\.venv\Scripts\python.exe src\train.py --resume
```

The current implementation checks for an existing best checkpoint and loads it when the resume flag is present. This should be used carefully and only if the project configuration still matches the current training setup.

## 15. Evaluation

The final evaluation script is:

```powershell
cd H:\Projects\TTS
.\.venv\Scripts\python.exe src\evaluate.py
```

This script loads the existing vocabulary and checkpoint, evaluates on the test set, saves confusion matrices, and writes metrics to reports/test_results.json and reports/test_predictions.csv. The test split is reserved for final evaluation and is not used for model tuning.

## 16. Reproducibility

The project is designed to be reproducible within the current environment:

- random seed: 42
- CPU-only execution
- fixed vocabulary file: data/vocab.json
- saved checkpoint: checkpoints/best_model.pt
- requirements file: requirements.txt
- fixed training/validation/test split files
- same manual Transformer architecture for all runs

The project does not claim perfect determinism beyond the explicit reproducibility settings already implemented in the training code.

## 17. Design Constraints / Academic Requirements

This project explicitly follows the academic requirements:

- no pretrained models
- no pretrained tokenizer
- no pretrained embeddings
- no Hugging Face
- no nn.MultiheadAttention
- no nn.TransformerEncoder
- no nn.TransformerEncoderLayer
- manual attention implementation
- CPU-only operation

## 18. Limitations

This project is intentionally modest and academic rather than production-grade:

- relatively small dataset by modern NLP standards
- class imbalance across ticket categories and priorities
- from-scratch training on CPU only
- limited experimentation speed compared with GPU-backed or pretrained systems
- modest test accuracy relative to commercial support systems

These limitations are documented honestly as part of the final project analysis.

## 19. Future Improvements

Possible future improvements, if the project constraints were relaxed, include:

- larger and cleaner dataset
- better class balancing strategies
- stronger hyperparameter tuning
- learning-rate scheduling
- more extensive validation methodology
- larger Transformer configuration
- comparison against pretrained language models in a separate benchmark

These are future directions only and are not implemented in the current project.

## 20. Project Status

Completed steps in the project are summarized below:

- Step 1 — Data cleaning
- Step 2 — Data splitting
- Step 7 — Baseline training
- Step 8 — Baseline evaluation
- Step 9 — Audit and cleanup
- Step 10 — Performance improvement
- Step 11 — Final evaluation comparison
- Step 12 — Streamlit demo
- Step 13 — Batch upload
- Step 14 — Attention visualization
- Step 15 — Documentation

This project is an academic end-to-end ticket triage prototype and remains faithful to the current architecture, dataset split, and verified evaluation results.
#   t i c k e t - t r i a g e - s y s t e m  
 