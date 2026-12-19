![Project Banner](assets/banner.jpg)

# Visual RAG & Multimodal Document Intelligence Engine

Most Retrieval-Augmented Generation (RAG) systems read documents like a flatbed scanner—extracting streams of plain text, chopping them into fixed-size chunks, and discarding the visual layout. On real-world PDFs such as research papers, financial filings, and engineering manuals, that flattening destroys the charts, multi-column tables, mathematical equations, and architecture diagrams where the most important facts actually live.

Over six weeks, you will build this system from the ground up in pure Python—starting with a classic Text-RAG baseline that you intentionally stress-test and break, then replacing brittle OCR with patch-level Visual Document Retrieval (ColPali / ColQwen), Vision-Language Model (VLM) bounding-box grounding, an anti-hallucination claim-verification engine with strict abstention, quantitative benchmarking, and an interactive web app.

## 6-Week Roadmap

> **Note:** **Weeks 1–2** are currently unlocked. Modules for **Weeks 3–6** unlock progressively each week as we move through the guided project.

| Week | Focus | Core Deliverable | Status |
| :--- | :--- | :--- | :--- |
| **Week 1** | Embeddings, Vector Search & Classic Text-RAG Baseline (Onboarding + Build) | Working `PyMuPDF` + `all-MiniLM-L6-v2` + `FAISS` pipeline & 10-query failure log | [Unlocked (`week-1/`)](week-1/README.md) |
| **Week 2** | Failure Analysis on Visually Dense PDFs & Intro to Vision-Language Models | Categorized failure taxonomy & first VLM page-image Q&A experiments | [Unlocked (week-2/)](week-2/README.md) |
| **Week 3** | Visual Document Retrieval with Patch-Level VLM Embeddings (ColPali / ColQwen) | Late-interaction (MaxSim) visual retriever over rendered PDF pages | Unlocks Week 3 |
| **Week 4** | VLM Multimodal Reasoning & Exact Bounding-Box Visual Grounding | Grounded answers with highlighted region bounding boxes on source pages | Unlocks Week 4 |
| **Week 5** | Anti-Hallucination Engine (Claim-Level Faithfulness Verification & Strict Abstention) | Claim decomposition, evidence verification, and calibrated abstention | Unlocks Week 5 |
| **Week 6** | Quantitative Benchmarking (Flat Text RAG vs. Verified Visual RAG) & Interactive Web App | Evaluation report (Recall@k, faithfulness, abstention) + Streamlit/Gradio app | Unlocks Week 6 |

---

## Repository Structure

```text
.
├── assets/                 # Project visual assets (banner.jpg)
├── week-1/
│   ├── README.md           # Week 1 learning guide, curated readings & milestone
│   ├── starter_text_rag.ipynb  # Colab-ready baseline Text-RAG notebook
│   └── failure_log_template.md # Structured template for logging Text-RAG failures
├── week-2/
│   ├── README.md           # Week 2 mini-book, curated video track & milestone
│   ├── vlm_experiments.ipynb   # Colab T4-ready workbook (failure taxonomy, patching, CLIP retrieval & VLM page Q&A)
│   └── vlm_comparison_template.md # Side-by-side Text-RAG vs. VLM evaluation log template
├── requirements.txt        # Minimal Week 1 Python dependencies
├── .gitignore              # Standard Python / Jupyter / cache exclusions
└── README.md               # Project overview & roadmap
```

---

## Quickstart Setup

All GPU-heavy work in later weeks runs on **free Google Colab or Kaggle notebooks**. Week 1 runs comfortably on CPU (either locally or in Colab).

### Option A: Google Colab (Recommended for Onboarding)

1. Fork or clone this repository to your GitHub account.
2. Open **Google Colab** (`colab.research.google.com`) and upload `week-1/starter_text_rag.ipynb` (or open it directly from your GitHub fork).
3. Run the installation cell at the top of the notebook—no paid API keys are required to test PDF extraction, embedding, and FAISS retrieval.

### Option B: Local Python Environment

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd <repo-folder>

# 2. Create and activate a virtual environment
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# 3. Install Week 1 dependencies
pip install -r requirements.txt

# 4. Launch Jupyter
jupyter notebook week-1/starter_text_rag.ipynb
```

---

## Start Here

Head straight to **[Week 1: Embeddings, Vector Search & Classic Text-RAG Baseline](week-1/README.md)** for your onboarding readings, starter notebook walkthrough, and Week 1 milestone instructions.
