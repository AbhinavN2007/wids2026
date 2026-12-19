# Week 2 VLM Comparison Log Template

Use this template to categorize your **Week 1** failures into the formal 5-class taxonomy and evaluate how **`Qwen/Qwen2.5-VL-3B-Instruct`** performs when given rendered PDF page images instead of flattened `PyMuPDF` text.

> **Tip:** Reuse the exact same **3–5 visually dense PDFs** and **10 queries** from [`week-1/failure_log_template.md`](../week-1/failure_log_template.md) so the comparison is strictly apples-to-apples.

---

## 1. Failure Taxonomy Summary Table

Tally all **Week 1** failed (or partially failed) queries across the five systematic failure modes. If a single query exhibited multiple failure modes, count its **primary** root cause so the total matches your failed Week 1 queries.

| Failure Category | Primary Description | Week 1 Count | Example Query # |
| :--- | :--- | :---: | :--- |
| `Visual Blindness (Charts/Diagrams)` | Answer exists only in a plot, bar/line chart, heatmap, or architecture diagram with no extractable text values | `0` | |
| `Layout Collapse (Tables/Multi-Column)` | Text extraction interleaved columns, merged table cells, or detached numbers from their row/column headers | `0` | |
| `Context Split` | Chunking cut a table header, figure caption, or section heading away from the body text or values | `0` | |
| `Math/Symbol Corruption` | Subscripts, superscripts, Greek letters, fractions, or matrix notation were dropped or mangled into gibberish | `0` | |
| `OCR/Scan Noise` | Low-DPI scans, rotated text, artifacts, or watermarks produced misspelled tokens or missing lines | `0` | |
| **Total Failed Queries** | *Sum of the five categories above* | **`0 / 10`** | |

---

## 2. Text-RAG vs. VLM Page-Image Q&A Comparison Table

Replace the example row below with your **10 queries** from Week 1. Run each failed visual/structured query (and at least a few passed text queries as a sanity check) through `Qwen/Qwen2.5-VL-3B-Instruct` in [`vlm_experiments.ipynb`](vlm_experiments.ipynb).

| Query # | Query | Failure Mode (Week 1) | Ground Truth | Week 1 Text-RAG Result | Week 2 VLM Page-Image Result | VLM Verdict (Fixed / Partial / Still Failed) | Notes (DPI / Hallucination / Layout) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | *Example: What is the latency at batch size 16 shown in Figure 3?* | Visual Blindness (Charts/Diagrams) | ~42 ms (from bar chart in Fig. 3, p. 5) | Retrieved caption only; answered *"Insufficient evidence"* | *"According to Figure 3, latency at batch size 16 is approximately 42 ms."* | Fixed | Correct at `150 DPI` (`max_pixels=1003520`); misread as `48 ms` at low res (`224×224`) |
| 2 | | | | | | | |
| 3 | | | | | | | |
| 4 | | | | | | | |
| 5 | | | | | | | |
| 6 | | | | | | | |
| 7 | | | | | | | |
| 8 | | | | | | | |
| 9 | | | | | | | |
| 10 | | | | | | | |

---

## 3. Reflection

Answer the three guiding questions below in 2–4 sentences each:

1. **What did the VLM fix immediately?**
   *(Which Week 1 failure categories—e.g., charts, multi-column tables, equations—went from completely broken in Text-RAG to accurately answered on the first pass with rendered page images?)*

2. **Where did low resolution (or tiny text) hurt accuracy?**
   *(Describe a specific table cell, axis label, or equation where downscaling the page caused misread digits, skipped symbols, or confident visual hallucinations—and what changed when you increased resolution / `max_pixels`.)*

3. **Why does passing every page directly to a VLM not scale?**
   *(Using your own GPU latency and visual token counts from `vlm_experiments.ipynb`, explain why stuffing a 50- or 500-page PDF into a VLM context window is infeasible—setting up the motivation for Week 3's visual retrieval.)*
