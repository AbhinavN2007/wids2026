# Week 1: First-Principles Guide to Embeddings, Vector Search & Classic Text-RAG

Welcome to Week 1. This chapter is designed as a self-contained technical mini-book for students who are comfortable with Python and NumPy, even if you have never built an NLP pipeline, trained a Transformer, or worked with a vector database before.

Our philosophy for Week 1 is simple: **no black-box orchestration frameworks** (no LangChain, no LlamaIndex). Before you can build a vision-native multimodal retrieval engine in Weeks 3–6, you need to understand every mathematical and systems detail of classic Text-RAG—and see with your own eyes where and why it breaks.

---

## Week 1 Goal & Study Budget (~6–7 Hours Total)

| Block | Time | Activity | Output |
| :--- | :--- | :--- | :--- |
| **1. Read** | 25–30 min | Read Chapters 1–5 below carefully (focus on *why* each step exists and *where* it breaks) | Mental model of the full Text-RAG pipeline |
| **2. Watch** | 3.5–4 hrs | Complete the curated deep-dive video track in order | Intuition for Transformers, SBERT, splitting, FAISS & HNSW |
| **3. Build & Break** | 2–3 hrs | Run [`starter_text_rag.ipynb`](starter_text_rag.ipynb) on 3–5 visually dense PDFs and fill [`failure_log_template.md`](failure_log_template.md) | Working baseline + 10-query empirical failure log |

---

## Chapter 1: Why LLMs Need Retrieval (And Why PDFs Are Hostile to Text Extraction)

### 1.1 Parametric Memory Limits, Context Trade-offs, and Hallucination

A Large Language Model (LLM) stores knowledge inside billions of learned neural network weights—what researchers call **parametric memory**. While impressive for broad world knowledge and syntax, parametric memory has three fundamental flaws when you ask questions about specific technical or real-world documents:

1. **Knowledge Cutoff & Private Data:** An LLM cannot know the numbers inside a company's Q3 earnings report published yesterday, your lab's internal hardware datasheet, or an arXiv preprint released after training froze.
2. **Capacity Bottlenecks & Compression Loss:** Parametric weights compress trillions of training tokens into a finite set of matrices. Precise facts—like row 7 of a benchmark table or an exact hyperparameter in an appendix—are lossy approximations, not verbatim lookups.
3. **Probabilistic Fabrication (Hallucination):** At inference time, an autoregressive LLM predicts the next token distribution $P(x_t \mid x_{<t})$. When asked a question whose exact answer is missing from its weights, the model does not naturally know what it does not know; it smoothly samples statistically plausible continuations (e.g., inventing a realistic-sounding number, citation, or equation).

Why not simply paste an entire 100-page PDF directly into the LLM's prompt? Even as modern context windows grow to 100K+ tokens, stuffing everything into the prompt runs into three walls:
- **Compute & Latency:** Self-attention scales quadratically ($O(L^2)$) with sequence length $L$ during prefill (and linearly in KV-cache memory per generated token). Sending 80,000 tokens for every single user question is slow and expensive.
- **The "Lost in the Middle" Effect:** LLMs empirically attend strongly to the beginning and end of long contexts while struggling to synthesize subtle facts buried in the middle of tens of thousands of distracting tokens.
- **No Source Grounding:** Dumping 100 pages into a prompt gives the user no pinpoint citation back to the exact page or figure.

**Retrieval-Augmented Generation (RAG)** solves this by separating *reasoning* from *storage*: instead of asking the LLM to memorize your documents or read an entire library on every query, a **retriever** finds the top-$k$ most relevant snippets at query time and feeds only those snippets into the LLM's context window.

### 1.2 The Scanner Problem: How PDFs Actually Work

Here is the trap that breaks almost every naive document AI pipeline: **a PDF is not a structured text file like Markdown or HTML.**

Under the hood, a PDF is a sequence of 2D vector drawing commands inherited from PostScript—essentially telling a printer or screen: *"Move cursor to `(x=72.0, y=640.5)`, select font `Helvetica-Bold` at 10pt, draw the glyph `'Q'`, then advance 7.2 points and draw `'3'`."* Notice what is missing from that instruction stream:
- There is **no native concept of a "table"**, a **"row"**, a **"column"**, or even a **"paragraph"**.
- Text boxes can be written in **arbitrary order** inside the PDF byte stream (for instance, a sidebar or right-hand column might appear *before* or *interleaved with* the left-hand column).
- Plots, bar charts, and architecture diagrams are either **raster bitmaps** (pixels with zero text) or **raw vector paths** (`draw_line`, `draw_rect`, `fill_color`) where axis bars have no text strings attached to their heights.

When you call `page.get_text("text")` in `PyMuPDF` (`fitz`), the library reads those glyph coordinates and applies heuristics to guess reading order. On single-column prose, those heuristics work surprisingly well. On visually dense documents, the output collapses.

#### Concrete Example: A 2-Column Financial Table Before & After `PyMuPDF` Extraction

Consider how a human sees a clean 2-column comparison table with an embedded metric note on page 4 of a report:

```text
Visual Layout on PDF Page 4:
+------------------------------------------+------------------------------------------+
| Q3 Revenue Breakdown ($M)                | Model Latency Benchmark (ms)             |
| Segment        | FY24    | FY25   | YoY  | Batch Size | Text-RAG | Visual-RAG     |
| ---------------+---------+--------+----- | -----------+----------+--------------- |
| Cloud Platform |   142.0 |  198.8 | +40% |     1      |    18 ms |     34 ms      |
| Enterprise AI  |    38.5 |   71.2 | +85% |    16      |    42 ms |     49 ms      |
+------------------------------------------+------------------------------------------+
  [Fig 2: Vector Line Chart showing Visual-RAG Recall@5 climbing from 0.41 to 0.89]
```

Now look at what flat text extraction frequently outputs when horizontal spacing and column gutters collide:

```text
Extracted Plain Text (`page.get_text("text")`):
Q3 Revenue Breakdown ($M) Model Latency Benchmark (ms)
Segment FY24 FY25 YoY Batch Size Text-RAG Visual-RAG
Cloud Platform 142.0 198.8 +40% 1 18 ms 34 ms
Enterprise AI 38.5 71.2 +85% 16 42 ms 49 ms
Fig 2: Vector Line Chart showing Visual-RAG Recall@5 climbing from 0.41 to 0.89
```

Or worse, when a PDF stores each column as a separate text block sequentially:

```text
Extracted Plain Text (Column-Order Split):
Q3 Revenue Breakdown ($M)
Segment
Cloud Platform
Enterprise AI
FY24
142.0
38.5
Model Latency Benchmark (ms)
18 ms
42 ms
```

Notice two catastrophic failures here:
1. **Structural Destruction (`OCR Garbled`):** Without grid lines or cell boundaries, `198.8 +40% 1 18 ms` blurs two completely unrelated tables together, or column-first extraction detaches numbers from their row labels.
2. **Visual Erasure (`Chart Missed`):** Suppose Figure 2's caption only says *"Figure 2: Recall@5 across chunk sizes"* while the actual data points (`0.41` vs. `0.89`) exist only as plotted curves on the canvas. `PyMuPDF` extracts the caption string and **zero numbers from the plot**. Even the smartest LLM on Earth cannot read a chart it was never shown.

> **Key Insight:** Text-RAG does not fail because embeddings or LLMs are "dumb." It fails upstream because flattening a 2D visual page into a 1D character stream permanently destroys spatial layout, tabular alignment, mathematical notation, and graphical data.

---

## Chapter 2: Chunking Mechanics & The Precision-Context Trade-Off

Once you have extracted plain text from your PDFs, you face an immediate design question: **how big should each unit of retrieval be?**

### 2.1 Why We Cannot Embed a Whole 50-Page PDF as One Vector

Suppose a PDF has 50 pages (~30,000 words). Why not feed the entire document into an embedding model to get one 384-dimensional vector representing the whole file?

Two reasons make this impossible and ineffective:
1. **Hard Token Limits:** Standard dense encoders like `all-MiniLM-L6-v2` have a strict maximum sequence length (typically 256 to 512 subword tokens—roughly 200–400 words). Anything past that limit is **silently truncated** and thrown away.
2. **Semantic Dilution:** Even if an encoder accepted 30,000 words, compressing 200 distinct topics (introduction, dataset details, loss equation, ablation table, ethics statement) into a single 384-number vector averages every concept together. A specific query like *"What learning rate warmup was used in Section 3.2?"* gets drowned out by the document's average topic vector.

Conversely, what if we make chunks tiny—say, 50 characters (about 8–10 words) each?
- A tiny chunk preserves high *specificity* (zero unrelated noise), **but destroys context**.
- Consider the sentence: *"It improved by 14.2% over the baseline when using cosine decay."* Embedded in isolation, *"It"* and *"the baseline"* are meaningless—the retriever has no idea which model or dataset is being discussed.

This is the fundamental **Precision–Context Trade-Off**:
- **Smaller chunks** $\rightarrow$ sharper, focused embeddings, **higher risk of missing context**.
- **Larger chunks** $\rightarrow$ richer surrounding context, **noisier embeddings and lower retrieval precision**.

### 2.2 Fixed-Size Sliding Windows vs. Recursive Splitting

In practice, Text-RAG pipelines choose between two common chunking strategies:

1. **Fixed-Size Sliding Window (`chunk_size`, `chunk_overlap`):**
   We slide a window of width `chunk_size` characters (e.g., `500`) forward by `step = chunk_size - chunk_overlap` (e.g., `500 - 100 = 400`). That creates a 100-character **overlap** shared between consecutive chunks:

```text
Full Extracted Text (length = 1200 chars):
|==================================================================================|

Chunk 0 [0 : 500]
|--------------------------------|
Chunk 1 [400 : 900]               <-- 100-char overlap preserves boundary sentences
                        |--------------------------------|
Chunk 2 [800 : 1200]                                      <-- 100-char overlap
                                                |----------------------------------|
```

2. **Recursive Character Splitting:**
   Instead of slicing blindly mid-word at character 500, recursive splitters try to break along natural structural separators in priority order: first double newlines (`\n\n`, paragraphs), then single newlines (`\n`), then sentence boundaries (`. `), falling back to spaces or raw characters only if a block exceeds `chunk_size`.

### 2.3 Where Overlap Still Breaks (`Context Split`)

Sliding-window overlap solves *mid-sentence* cuts, **but it cannot solve layout splits**:
- **Caption–Figure Separation:** If a 200-word paragraph sits between a figure's body discussion on page 3 and its caption at the bottom of page 3, they land in different chunks.
- **Long Tables & Detached Headers:** Imagine a 30-row financial table spanning 1,800 characters. `Chunk 0` captures the column headers (`Year | Revenue | Net Margin | CapEx`) and rows 1–6. `Chunk 2` captures rows 14–22 (`2024 | 812.4 | 14.1% | 92.0`)—**with no column headers anywhere inside `Chunk 2`**. When a user asks *"What was CapEx in 2024?"*, `Chunk 2` lacks the word `CapEx`, and `Chunk 0` lacks `2024`!

---

## Chapter 3: From Words to Meaning-Space — Dense Embeddings & SBERT (`all-MiniLM-L6-v2`)

Once every document page is sliced into chunks, how does a computer decide which chunks answer a user's question?

### 3.1 Why Sparse Keyword Search (TF-IDF / BM25) Hits a Lexical Wall

Classic search engines (BM25, TF-IDF) represent text as ultra-high-dimensional **sparse vectors**—one dimension per word in the vocabulary (e.g., 50,000+ dimensions), where nearly every entry is `0` except for the exact tokens present in that chunk.

BM25 excels at exact identifiers (error codes like `CUDA_ERROR_OUT_OF_MEMORY`, part numbers like `RTX-4090`, proper nouns). However, it suffers from the **lexical mismatch problem**:
- Document chunk says: *"YoY top-line expansion accelerated to 24% driven by enterprise subscriptions."*
- User asks: *"What was the annual revenue growth?"*

Notice that **not a single content word overlaps** between `"YoY top-line expansion"` and `"annual revenue growth"`. To a sparse bag-of-words matcher, their dot product is near zero.

### 3.2 Inside a Bi-Encoder Sentence-Transformer (`all-MiniLM-L6-v2`)

Dense embeddings solve lexical mismatch by mapping text into a continuous, low-dimensional **meaning space** (for `all-MiniLM-L6-v2`, $d = 384$ floating-point numbers) where paraphrases and semantically related concepts point in similar directions.

Here is the exact pipeline inside `SentenceTransformer("all-MiniLM-L6-v2")`:

```text
Input Text ("What was the annual revenue growth?")
   │
   ▼
1. WordPiece Tokenizer ──▶ Token IDs + Attention Mask (1 for real tokens, 0 for padding)
   │
   ▼
2. 6-Layer MiniLM Transformer Encoder ──▶ Contextual token hidden states H ∈ R^(T × 384)
   │
   ▼
3. Attention-Masked Mean Pooling ──▶ Average all real token vectors into 1 vector v ∈ R^384
   │
   ▼
4. L2 Normalization ──▶ Unit vector v̂ = v / ||v||_2  (lies on the 384-d unit hypersphere)
```

Two architectural details here matter deeply:

1. **Why Raw BERT `[CLS]` Embeddings Fail Out of the Box:**
   A standard pretrained BERT model is trained on Masked Language Modeling and Next Sentence Prediction—*not* on sentence similarity. If you take raw `[CLS]` embeddings (or even mean-pooled hidden states) from vanilla BERT and compare them with cosine similarity, the geometry is severely **anisotropic** (vectors cluster into a narrow cone, giving unrelated sentences cosine similarities of `0.8+`, often performing *worse* than simple GloVe word averages).
2. **How Siamese Contrastive Training (SBERT) Fixes the Geometry:**
   Sentence-BERT (`SBERT`) fine-tunes the Transformer inside a **Siamese / bi-encoder architecture** over millions of `(query, positive_passage, hard_negative_passage)` pairs using a contrastive loss (such as Multiple Negatives Ranking Loss). The loss explicitly pushes matching `(query, relevant_passage)` vectors closer together in cosine space and pushes unrelated passages apart. Because documents and queries are encoded *independently* (hence **bi-encoder**), you can pre-compute and store all document chunk vectors offline once, then encode only the single query at runtime. (By contrast, a *cross-encoder* concatenates query + chunk together and runs full attention—more accurate, but $O(N)$ Transformer forward passes per query, making it unusable as a standalone first-stage retriever over thousands of chunks.)

### 3.3 The Query–Document Asymmetry Trap

Notice a subtle mismatch in Week 1 that you will almost certainly see in your failure logs:
- A user query is typically **6 to 15 words** long and phrased as a question (*"What optimizer and learning rate schedule were used?"*).
- A document chunk is **80 to 150 words** long and phrased as declarative prose—or worse, a dense list of numbers and mixed sentences.

Even with contrastive training, a 10-word question vector must land near a 120-word passage vector whose mean-pooled representation blends multiple sentences together. If a chunk contains 1 sentence answering your question and 4 unrelated sentences, those 4 sentences pull the chunk's mean-pooled vector away from the query!

> **Key Insight:** Mean pooling acts like a semantic center of mass over every token in a chunk. Unrelated sentences—or garbled table fragments—inside the same chunk drag the embedding away from the exact query.

---

## Chapter 4: The Geometry of Search — Dot Product, Cosine Similarity & FAISS

Suppose you have indexed $N$ document chunks into a matrix $D \in \mathbb{R}^{N \times 384}$ and embedded a user query into a vector $\mathbf{q} \in \mathbb{R}^{384}$. How do we rank the chunks mathematically?

### 4.1 Euclidean Distance ($L_2$), Dot Product, and Cosine Similarity

Three similarity/distance metrics dominate vector search:

1. **Squared Euclidean Distance ($L_2^2$):** Measures straight-line distance between vector tips:

   $$
   \|\mathbf{q} - \mathbf{d}\|_2^2 = \sum_{i=1}^{d} (q_i - d_i)^2 = \|\mathbf{q}\|_2^2 + \|\mathbf{d}\|_2^2 - 2(\mathbf{q} \cdot \mathbf{d})
   $$

2. **Dot Product (Inner Product):** Sums element-wise products:

   $$
   \mathbf{q} \cdot \mathbf{d} = \sum_{i=1}^{d} q_i d_i = \|\mathbf{q}\|_2 \|\mathbf{d}\|_2 \cos(\theta)
   $$

3. **Cosine Similarity:** Measures *only the angle* $\theta$ between two vectors, completely ignoring their lengths (magnitudes):

   $$
   \cos(\theta) = \frac{\mathbf{q} \cdot \mathbf{d}}{\|\mathbf{q}\|_2 \|\mathbf{d}\|_2}
   $$

### 4.2 Why L2-Normalization Makes `IndexFlatIP` Equal Cosine Similarity

Look closely at the Dot Product equation above: $\mathbf{q} \cdot \mathbf{d} = \|\mathbf{q}\|_2 \|\mathbf{d}\|_2 \cos(\theta)$.

If you **forget to L2-normalize** your document vectors, a chunk that happens to have a larger Euclidean norm $\|\mathbf{d}\|_2$ gets an artificially inflated dot product score—even if its angle $\theta$ (semantic alignment) with the query is worse!

Now suppose we L2-normalize every chunk vector and every query vector (`normalize_embeddings=True`) so that:

$$
\|\hat{\mathbf{q}}\|_2 = 1 \quad \text{and} \quad \|\hat{\mathbf{d}}\|_2 = 1
$$

Substituting unit lengths into both formulas yields two elegant identities:
1. **Inner Product becomes exact Cosine Similarity:**

   $$
   \hat{\mathbf{q}} \cdot \hat{\mathbf{d}} = (1)(1)\cos(\theta) = \cos(\theta) \in [-1, 1]
   $$

2. **Squared Euclidean Distance becomes an exact monotonic flip of Cosine Similarity:**

   $$
   \|\hat{\mathbf{q}} - \hat{\mathbf{d}}\|_2^2 = 1 + 1 - 2(\hat{\mathbf{q}} \cdot \hat{\mathbf{d}}) = 2 - 2\cos(\theta)
   $$

That is why in `starter_text_rag.ipynb`, passing normalized `float32` vectors into `faiss.IndexFlatIP(384)` computes **exact cosine similarity** in a single optimized BLAS matrix-vector multiply.

### 4.3 Exact Search (`IndexFlatIP`) vs. Approximate Nearest Neighbors (IVF & HNSW)

In FAISS, `IndexFlatIP` performs **exhaustive (exact) search**: it computes the dot product between the query vector $\hat{\mathbf{q}}$ and *every single one* of the $N$ stored vectors, taking $O(N \cdot d)$ operations per query.

- **For Week 1 ($N \approx 50\text{–}2{,}000$ chunks):** Exhaustive search on 384-d vectors takes **less than 1 millisecond** on CPU, requires zero index training, and guarantees 100% exact recall (zero approximation error). That makes `IndexFlatIP` the ideal scientific baseline: if retrieval fails, you know for certain the failure came from text extraction, chunking, or embedding semantics—not an approximate index missing a neighbor.
- **At Production Scale ($N \approx 10^6\text{–}10^9$ vectors):** Scanning every vector linearly becomes too slow. Production systems switch to **Approximate Nearest Neighbor (ANN)** structures:
  - **IVF (Inverted File Index):** Uses $k$-means clustering to partition vectors into Voronoi cells; at query time, searches only the `nprobe` closest centroids instead of the entire dataset.
  - **HNSW (Hierarchical Navigable Small World):** Builds a multi-layer proximity graph where upper layers take long-range "highway" hops across the embedding space and lower layers greedily refine into the exact local neighborhood in roughly $O(\log N)$ steps.

---

## Chapter 5: Closing the Loop — Grounded Prompting & How Hallucinations Sneak In

Once FAISS returns the top-$k$ chunks (say $k = 3$), we stitch them into a **grounded RAG prompt** for the LLM:

```text
[System / Grounding Instruction]
Answer the question using ONLY the provided context.
If the context does not contain the answer, say "Insufficient evidence in retrieved text."

[Retrieved Context Blocks]
[Chunk 14 | report.pdf p.5]
Figure 3 compares retrieval latency across batch sizes from 1 to 32...

[Chunk 2 | report.pdf p.1]
Our Text-RAG baseline uses all-MiniLM-L6-v2 with 500-char windows...

[User Question]
What is the exact latency at batch size 16 shown in Figure 3?
Answer:
```

When a RAG system outputs a wrong answer, engineers often lazily blame "the LLM hallucinated." In reality, there are **two distinct failure regimes**, and diagnosing which one occurred is crucial:

1. **Retrieval Failure (Garbage In, Garbage Out):**
   The ground-truth answer was never in the top-$k$ chunks handed to the LLM—either because `PyMuPDF` dropped the chart, garbled the table, `chunk_size` split the header from the row, or the bi-encoder failed to rank the right chunk into the top $k$. Even a strictly truthful LLM can only say *"Insufficient evidence"*—or worse, guess from partial clues in the caption.
2. **Generation Failure (Context Ignored or Misread):**
   The exact ground-truth passage *was* successfully retrieved and placed inside the prompt, yet the LLM still failed:
   - It misread a scrambled multi-column table and swapped two columns' numbers.
   - It blended its own outdated parametric pretraining memory with the context.
   - It answered confidently when the retrieved context only partially supported the claim.

Notice how **Week 1's Text-RAG has no verification safety net** for either regime. That is why the rest of our 6-week roadmap tackles both sides systematically: **ColPali/ColQwen** (Week 3) and **VLM visual grounding** (Week 4) eliminate upstream visual retrieval blindness, while our **claim-level faithfulness verifier and strict abstention engine** (Week 5) catch unsupported generation before it ever reaches the user.

---

## Deep-Dive Video Curriculum (~3.5–4 Hours)

Watch these in order. Videos 1–3 build intuition for Transformers and Sentence-BERT; Videos 4–6 cover chunking, FAISS, and HNSW; Video 7 reinforces coding RAG without frameworks; Video 8 previews the Vision-Native paradigm we build starting in Week 2–3.

| # | Topic | Video Title | Link |
| :-: | :--- | :--- | :--- |
| 1 | Transformer Foundations | Transformers, the tech behind LLMs (3Blue1Brown) | https://www.youtube.com/watch?v=wjZofJX0v4M |
| 2 | Bi-Encoders & Mean Pooling | Sentence Transformers - EXPLAINED! (CodeEmporium) | https://www.youtube.com/watch?v=O3xbVmpdJwU |
| 3 | Sentence Embeddings Walkthrough | Intro to Sentence Embeddings with Transformers (James Briggs) | https://www.youtube.com/watch?v=WS1uVMGhlWQ |
| 4 | Chunking Strategies | The 5 Levels of Text Splitting for Retrieval (Greg Kamradt) | https://www.youtube.com/watch?v=8OJC21T2SL4 |
| 5 | FAISS Fundamentals | Faiss - Introduction to Similarity Search (James Briggs) | https://www.youtube.com/watch?v=sKyvsdEv6rk |
| 6 | Production Scaling (ANN) | HNSW for Vector Search Explained and Implemented with Faiss (James Briggs) | https://www.youtube.com/watch?v=QvKMwLjdK-s |
| 7 | Pure-Python Baseline | How to Build RAG From Scratch in 50 Lines of Python (Tech With Tim) | https://www.youtube.com/watch?v=f9uAG3AQGWM |
| 8 | Week 2–3 Preview | ColPali and Vision-Native Document RAG | https://www.youtube.com/watch?v=tWws0FR_EEQ |

<details>
<summary>Optional Deep-Dive Reading & Reference Docs</summary>

If you prefer written technical references alongside or after the video track, bookmark these official resources:

- **RAG Architecture & Evaluation:** [Hugging Face Advanced RAG Cookbook](https://huggingface.co/learn/cookbook/en/advanced_rag)
- **Embedding API Reference:** [Sentence-Transformers Quickstart](https://github.com/huggingface/sentence-transformers/blob/main/docs/quickstart.rst)
- **Vector Index Internals:** [FAISS Official Wiki](https://github.com/facebookresearch/faiss/wiki)
- **Preview of Week 3 (Visual Retrieval):** [ColPali Blog](https://huggingface.co/blog/manu/colpali) and [ColPali Paper (arXiv)](https://arxiv.org/abs/2407.01449)

</details>

---

## Week 1 Hands-On Milestone & Submission Checklist

Now put theory into practice: build the baseline and empirically expose its blind spots.

### Step-by-Step Instructions

1. **Collect 3–5 visually dense PDFs**
   Choose real-world PDFs that mix body text with rich visual elements—for example:
   - Machine learning or STEM papers (architecture diagrams, bar/line plots, equations)
   - Annual/financial reports (multi-column tables, KPI charts)
   - Technical datasheets or lecture slides (schematics, comparison matrices)

2. **Run [`starter_text_rag.ipynb`](starter_text_rag.ipynb)**
   - Open the notebook in Google Colab or local Jupyter.
   - Place your 3–5 PDFs in `sample_pdfs/` (or upload them using the Colab helper cell; a synthetic demo PDF is included automatically if `sample_pdfs/` is empty).
   - Run `PyMuPDF` extraction, overlapping chunking, `all-MiniLM-L6-v2` normalized embedding generation, and `faiss.IndexFlatIP` retrieval.
   - *(Optional)* Plug in a free-tier OpenAI-compatible API key—or use the built-in zero-key `"inspect"` mode—to inspect the grounded prompt and context chunks.

3. **Design 10 Test Queries**
   Write **10 concrete questions** with verified ground-truth answers from your PDFs:
   - **5 Pure Text Queries:** Answers explicitly stated in standard prose paragraphs (definitions, stated hyperparameters, qualitative claims).
   - **5 Visual / Structured Queries:** Answers that require reading a **chart/plot**, **multi-column table**, **equation**, or **diagram**.

4. **Document Your Findings in [`failure_log_template.md`](failure_log_template.md)**
   - Use the `FailureLogger` helper cell in `starter_text_rag.ipynb` (or edit `failure_log_template.md` directly) to record all 10 queries.
   - Classify each outcome using the taxonomy: `Passed`, `OCR Garbled`, `Chart Missed`, `Context Split`, or `Hallucination`.

### Submission Checklist

- [ ] [`starter_text_rag.ipynb`](starter_text_rag.ipynb) runs end-to-end on your 3–5 chosen PDFs.
- [ ] Completed failure log in [`failure_log_template.md`](failure_log_template.md) covering **10 queries** (5 pure text + 5 chart/table/equation) with verified ground truth.
- [ ] Brief 2–3 sentence reflection at the bottom of your failure log summarizing the sharpest Retrieval or Generation failure mode you observed.
