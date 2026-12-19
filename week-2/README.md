# Week 2: Failure Taxonomy & First-Principles Guide to Vision-Language Models

Welcome to Week 2. In Week 1, you built a pure-Python Text-RAG baseline (`PyMuPDF` + `all-MiniLM-L6-v2` + `FAISS`) and intentionally broke it on visually dense PDFs. This week, you cross the modality boundary: from **flattening 2D pages into 1D strings** to **teaching a Transformer to see pixels directly**.

As in Week 1, we stay strictly free of black-box orchestration frameworks (no LangChain, no LlamaIndex). Every concept below maps directly to tensor shapes, matrix multiplications, and code you will run in [`vlm_experiments.ipynb`](vlm_experiments.ipynb) on a free Google Colab T4 GPU.

---

## Week 2 Goal & Study Budget (~7–8 Hours Total)

| Block | Time | Activity | Output |
| :--- | :--- | :--- | :--- |
| **1. Read** | 25–30 min | Read Chapters 1–5 carefully (focus on tensor shapes, loss functions, and the resolution/scaling trade-offs) | Mental model of ViTs, CLIP/SigLIP, and modern VLMs |
| **2. Watch** | 3–3.5 hrs | Complete the curated deep-dive video track in order | Intuition for patching, contrastive learning, LLaVA, and PaliGemma |
| **3. Build & Compare** | 3–4 hrs | Complete [`vlm_experiments.ipynb`](vlm_experiments.ipynb) on a Colab **T4 GPU** and fill out [`vlm_comparison_template.md`](vlm_comparison_template.md) | 5-class failure taxonomy + CLIP retrieval + VLM vs. Text-RAG evaluation |

---

## Chapter 1: From Anecdotes to Engineering — A PDF Failure Taxonomy

In Week 1, seeing *"the pipeline broke on Figure 3"* was a great intuition builder. In engineering, anecdotes are not enough—you cannot fix what you cannot categorize and count. Before replacing any component, we need a **formal failure taxonomy** that separates upstream extraction bugs from chunking bugs and visual erasure.

### 1.1 The Five Systematic Failure Modes of Text-Only PDF Pipelines

Every failure you logged in Week 1 maps into one of five distinct classes:

| # | Failure Mode | What Happened Under the Hood | Typical Victim |
| :-: | :--- | :--- | :--- |
| 1 | **Visual Blindness (Charts/Diagrams)** | Raster bitmaps and raw vector paths (`draw_line`, `draw_rect`) carry no semantic text strings. The extractor drops the data entirely or keeps only the caption. | Line/bar charts, scatter plots, heatmaps, neural architecture diagrams, circuit schematics |
| 2 | **Layout Collapse (Tables/Multi-Column)** | Without native row/column/gutter tags in PDF byte streams, reading-order heuristics interleave columns or flatten 2D tables into detached 1D streams. | Academic 2-column papers, financial statements, comparison matrices, sidebars |
| 3 | **Context Split** | Fixed-size or recursive text splitters sever a structural unit—detaching a table's column header from row 14, or a figure caption from its body discussion. | Long multi-row tables, cross-page tables, float captions separated from prose |
| 4 | **Math/Symbol Corruption** | Fonts encode mathematical glyphs using custom symbol maps (or ligatures). Flattening drops spatial superscripts/subscripts, turning $\frac{a^2}{b_i}$ into `a 2 b i`. | Equations, Greek letters, summation bounds, chemical formulas, units (`µm`, `Ω`, `≤`) |
| 5 | **OCR/Scan Noise** | Scanned PDFs, embedded low-DPI images, watermarks, or skewed pages force traditional OCR engines to guess characters pixel-by-pixel, introducing silent typos (`1` vs `l`, `8` vs `B`, `0.3` vs `0.8`). | Legacy filings, invoices, photographed lab notes, stamped technical manuals |

Notice that **these are not edge cases**. On real-world scientific, financial, and engineering corpora, the highest-value numbers—metrics, equations, YoY deltas, ablations, and architectural bottlenecks—almost always live inside modes 1 through 4.

### 1.2 Why Stacking Traditional Patchwork Pipelines Fails

A natural first instinct is: *"Why not just add more specialized tools before chunking?"* That leads to the classic multi-stage document parsing stack:

```text
PDF Page ──▶ OCR Engine (Tesseract) ──▶ Layout Detector (YOLO) ──▶ Table Parser (Camelot) ──▶ LaTeX OCR ──▶ Heuristic Merger ──▶ Chunker ──▶ Text-RAG
                (error ε₁)                  (error ε₂)                 (error ε₃)              (error ε₄)       (error ε₅)
```

This brittle cascade suffers from **compounding errors**. If each stage is 92% accurate on messy real-world layouts (a generous assumption), a 5-stage pipeline succeeds only:

$$
0.92^5 \approx 0.659 \quad (65.9\%)
$$

And that assumes the errors are independent—in reality, they cascade. A layout detector that misclassifies a chart legend as a sidebar causes the OCR engine to read it out of order, which breaks the heuristic merger, which silently feeds corrupt text into the LLM. Worse, you still have **no native representation of plotted visual trends** (e.g., *"Which curve peaks highest between epoch 20 and 40?"*).

> **Key Insight:** When your input is inherently 2D and multimodal, converting it into 1D text with fragile heuristics fights physics. The clean engineering move is to **render each PDF page as an image** and let a Vision-Language Model read layout, typography, tables, equations, and plots *jointly in a single forward pass*.

---

## Chapter 2: How Transformers See — Vision Transformers (ViT) & The Resolution Trap

Transformers were originally designed for 1D sequences of discrete text tokens. If a sentence has 20 tokens, self-attention runs on a matrix of shape $(20, d)$.

Now consider a modest RGB image of shape $(224, 224, 3)$. If you treated every single pixel as one token, you would get $224 \times 224 = 50{,}176$ tokens. Because standard self-attention scales **quadratically** with sequence length ($O(N^2)$), the attention matrix for *one small image* would have:

$$
50{,}176^2 \approx 2.52 \times 10^9 \text{ entries per attention head per layer!}
$$

That is completely intractable. The **Vision Transformer (ViT)** solves this with a remarkably simple trick: **patchification**.

### 2.1 From Pixels to Patch Tokens (`Conv2d` Projection + 2D Positional Embeddings)

Instead of feeding individual pixels into the Transformer, ViT slices the image into non-overlapping square patches of size $P \times P$ (for example, $P = 16$).

Start with an input image tensor (in PyTorch channels-first format) of shape $(B, 3, H, W)$, where $B$ is batch size, $H$ is height, and $W$ is width (both divisible by $P$). The number of patches is:

$$
N = \frac{H \cdot W}{P^2}
$$

Each patch has $P \cdot P \cdot 3$ raw pixel values. We linearly project every flattened patch into the Transformer's hidden dimension $d$ using a learnable projection matrix. In PyTorch, flattening non-overlapping patches and multiplying by a linear layer is mathematically **identical** to a single 2D convolution with `kernel_size=P` and `stride=P`:

```text
Input Image:            (B, 3, H, W)          e.g., (1, 3, 224, 224)
   │
   ▼  nn.Conv2d(in_channels=3, out_channels=d, kernel_size=P, stride=P)   [P=16, d=768]
Patch Grid:             (B, d, H/P, W/P)      e.g., (1, 768, 14, 14)
   │
   ▼  flatten spatial dims (2, 3) & transpose -> (B, N, d)
Patch Token Sequence:   (B, N, d)             e.g., (1, 196, 768)
   │
   ▼  add learnable 2D Positional Embeddings E_pos ∈ R^(1 × N × d)
   ▼  (optional) prepend [CLS] token          e.g., (1, 197, 768)
ViT Encoder (L layers of Self-Attention + MLP)
   │
   ▼
Contextual Visual Tokens: (B, N, d)           each patch now attends to the whole page
```

With $H = W = 224$ and $P = 16$, sequence length drops from $50{,}176$ pixels to just:

$$
N = \frac{224 \times 224}{16^2} = 14 \times 14 = 196 \text{ patch tokens}
$$

Self-attention now computes a tiny $196 \times 196$ matrix—instantaneous on a GPU.

Why are **positional embeddings** non-negotiable here? Just like text Transformers are permutation-equivariant without positional encoding, a ViT without positional embeddings treats an image like a shuffled jigsaw puzzle. Adding a 2D positional embedding (or rotary 2D-RoPE in modern encoders like `Qwen2.5-VL`) tells the model that patch `(row=2, col=1)` sits directly beneath patch `(row=1, col=1)`—essential for knowing which number belongs to which column header in a table!

### 2.2 Document AI's Resolution Trap

Here is where general-purpose computer vision intuition breaks completely on PDFs.

On ImageNet (photos of golden retrievers, cars, or coffee mugs), resizing an image down to $224 \times 224$ preserves 99% of what matters: you can still recognize a dog from 20 pixels.

Now apply that exact same resize to a **standard US Letter PDF page** ($8.5 \times 11\text{ in}$) rendered at `150 DPI`:
- Rendered page size: $1275 \times 1650$ pixels (aspect ratio $\approx 1 : 1.29$).
- Inside a typical dense 2-column paper or financial table, body text is roughly **9 pt** tall.
  At $72\text{ pt/in}$, $9\text{ pt} = 0.125\text{ in}$.
  At `150 DPI`, that letter is $0.125 \times 150 \approx 18.75$ pixels tall—crisp and completely legible to both humans and vision encoders.

Now squish that $1275 \times 1650$ page into a fixed **$224 \times 224$** ViT encoder:
- Vertical scale factor: $\frac{224}{1650} \approx 0.136$ (shrinks height by **7.4×**!).
- New height of that 9 pt table text:

$$
18.75 \times 0.136 \approx \mathbf{2.5 \text{ pixels tall!}}
$$

- Horizontal distortion: squishing $1275 \times 1650$ into a square also stretches characters horizontally by ~29%.

You literally cannot tell `3`, `8`, `5`, and `B` apart in **2.5 vertical pixels**. Any model forced through a $224 \times 224$ bottleneck is guaranteed to hallucinate table cells and subscripts—not because its LLM is weak, but because the **signal was destroyed before entering layer 1**.

### 2.3 Dynamic / Native Resolution Encoders (`Qwen2.5-VL`)

Modern document-capable VLMs like **`Qwen2.5-VL`** eliminate this trap using **Native Dynamic Resolution** (NaViT-style packing) with **2D-RoPE**:

1. **No forced square resize:** The page preserves its true aspect ratio.
2. **Multiples of 28 pixels:** `Qwen2.5-VL` uses patch size $P = 14$ and merges $2 \times 2$ adjacent patches into one LLM visual token ($14 \times 2 = 28$ pixels per merged visual token along each axis). Thus heights and widths are rounded to the nearest multiple of `28`.
3. **Budget control via `min_pixels` / `max_pixels`:** You control the compute–accuracy trade-off explicitly:
   - **Low budget (`max_pixels = 256 * 28 * 28 = 200,704`):** Roughly $448 \times 448$ effective area $\rightarrow$ **256 visual tokens**. Fast, cheap, great for coarse layout/classification, *terrible* for small table digits.
   - **Medium document budget (`max_pixels = 1280 * 28 * 28 = 1,003,520`):** Roughly $896 \times 1120$ on a portrait PDF $\rightarrow$ **~1,280 visual tokens** (each 9 pt line is now ~12–13 px tall—legible!).
   - **High-res dense table budget (`max_pixels = 2048 * 28 * 28`):** Sharp subscripts and tiny footnotes, but **~2,048 visual tokens per page**.

Look at the exact **accuracy-vs-token-count trade-off**:

| Visual Token Budget | Effective Portrait Page | Visual Tokens / Page | Relative Prefill Attention ($O(N^2)$) | Best Use Case |
| :--- | :---: | :---: | :---: | :--- |
| Fixed $224 \times 224$ ($P=16$) | $224 \times 224$ (squished) | 196 | $1\times$ | Photos, thumbnails, coarse topic |
| Dynamic Low (`256 × 28²`) | $\sim 392 \times 504$ | ~252 | $1.7\times$ | Large titles, big charts, slides |
| Dynamic Mid (`1280 × 28²`) | $\sim 896 \times 1120$ | ~1,280 | $42\times$ | Standard papers & financial tables |
| Dynamic High (`2048 × 28²`) | $\sim 1120 \times 1428$ | ~2,040 | $108\times$ | Tiny footnotes, dense math, scans |

> **Key Insight:** Higher resolution is *not* free. Doubling both image height and width **quadruples** the number of visual tokens ($4\times$), which increases self-attention compute in the prefill stage by up to **$16\times$** and expands KV-cache memory linearly. Picking the right DPI / `max_pixels` budget is a first-class engineering decision in Visual RAG.

---

## Chapter 3: Bridging Pixels and Words — Contrastive Learning (CLIP & SigLIP)

ViT turns an image into meaningful visual features, and a text Transformer turns words into meaningful text features—but initially those two vector spaces are **completely incompatible** (a photo of a bar chart and the words `"bar chart"` sit at unrelated random angles).

How do we align pixels and words into a *shared* geometric space? With **dual-encoder contrastive pretraining**.

### 3.1 CLIP: Dual Encoders & Symmetric InfoNCE Loss

OpenAI's **CLIP** (Contrastive Language–Image Pretraining) trains two separate encoders simultaneously on hundreds of millions of `(image, caption)` pairs scraped from the web:
- An **Image Encoder** $f_\theta(I)$ (a ViT or ResNet) producing an L2-normalized vector $\hat{\mathbf{v}}_i \in \mathbb{R}^d$.
- A **Text Encoder** $g_\phi(T)$ (a Transformer) producing an L2-normalized vector $\hat{\mathbf{t}}_j \in \mathbb{R}^d$.

Given a minibatch of $B$ matched pairs $\{(I_1, T_1), \dots, (I_B, T_B)\}$, we compute the $B \times B$ scaled cosine similarity matrix $S$:

$$
S_{ij} = \frac{\hat{\mathbf{v}}_i \cdot \hat{\mathbf{t}}_j}{\tau}
$$

where $\tau$ is a learnable temperature parameter that controls how sharply the distribution peaks.

```text
                       Text Embeddings (t̂₁, t̂₂, ..., t̂_B)
                        t̂₁      t̂₂      t̂₃     ...     t̂_B
                    +-------+-------+-------+-------+-------+
   Image v̂₁         |  [+]  |   -   |   -   |  ...  |   -   |   Row softmax:
   Image v̂₂         |   -   |  [+]  |   -   |  ...  |   -   |   Image-to-Text
   Image v̂₃         |   -   |   -   |  [+]  |  ...  |   -   |   InfoNCE loss
     ...            |  ...  |  ...  |  ...  |  [+]  |  ...  |
   Image v̂_B        |   -   |   -   |   -   |  ...  |  [+]  |
                    +-------+-------+-------+-------+-------+
                         ▲
                    Col softmax: Text-to-Image InfoNCE loss
```

The training objective is **symmetric cross-entropy (InfoNCE)**:
1. Along each **row** (image-to-text): push the diagonal match $(I_i, T_i)$ up while suppressing all $B - 1$ mismatched captions in the batch.
2. Along each **column** (text-to-image): push the diagonal match $(T_j, I_j)$ up while suppressing all $B - 1$ mismatched images in the batch.

$$
\mathcal{L}_{\text{CLIP}} = \frac{1}{2} \left( \mathcal{L}_{I \to T}(S) + \mathcal{L}_{T \to I}(S) \right)
$$

Because everything lives on the L2-normalized unit hypersphere, **zero-shot retrieval** works out of the box: embed every PDF page image once into a vector, embed your user query at runtime, and rank pages by dot product!

### 3.2 SigLIP: Removing the Batch-Coupled Softmax

Notice a subtle systems bottleneck in CLIP's InfoNCE loss: computing the **softmax** denominator requires seeing *every other item in the entire batch*. That couples all $B$ pairs together across GPUs and needs huge batch sizes (e.g., $B = 32{,}768$) for strong gradients.

**SigLIP** (Sigmoid Loss for Language Image Pre-Training—the vision backbone used inside **PaliGemma** and **ColPali**) replaces the global softmax with a simple **pairwise binary sigmoid loss**. Each cell $(i, j)$ in the $B \times B$ grid is treated as an independent binary classification problem ($y_{ij} = +1$ on the diagonal, $y_{ij} = -1$ off-diagonal):

$$
\mathcal{L}_{\text{SigLIP}} = -\frac{1}{B} \sum_{i=1}^{B} \sum_{j=1}^{B} \log \frac{1}{1 + \exp\big(-y_{ij}(\tau\,\hat{\mathbf{v}}_i \cdot \hat{\mathbf{t}}_j + b)\big)}
$$

where $b$ is a learnable bias term. Because each pair is scored independently (no cross-row normalization), SigLIP trains stably at smaller batch sizes, scales cleanly across distributed memory, and produces sharper local visual-text representations—making it the go-to vision tower for modern document VLMs.

### 3.3 The Single-Vector Bottleneck (Bridge to Week 3)

Now comes the crucial lesson you will witness firsthand in `vlm_experiments.ipynb`.

In Week 1, we saw why compressing an entire 30,000-word PDF into **one** 384-d `all-MiniLM-L6-v2` vector fails: **semantic dilution**.

When you use vanilla CLIP to embed an entire PDF page, you hit the **exact same bottleneck in 2D**:
- A single research paper page often contains **3 charts**, **2 tables**, **400 words of prose**, **1 equation**, and **a footnote**.
- CLIP pools the entire patch grid into **one single vector** $\hat{\mathbf{v}} \in \mathbb{R}^{512}$ (or $\mathbb{R}^{768}$).
- When a user asks a pinpoint question (*"What was the ablation accuracy without LayerNorm in Table 2?"*), that tiny cell occupying **2% of the page area** gets averaged into the other 98% of the page!

**Preview of Week 3:** This is the exact problem solved by **ColPali / ColQwen** (late-interaction multi-vector retrieval). Instead of throwing away spatial granularity by pooling to **1 vector per page**, ColPali keeps **every patch token as its own normalized vector** (e.g., $\sim 1{,}024$ vectors per page) and scores a query using **MaxSim**—matching *each query token* against the single *most relevant patch* anywhere on the page.

> **Key Insight:** Single-vector CLIP is great for finding *"which page looks like a bar chart about finance."* It struggles with *"which page contains a tiny row labeled `CapEx` equal to `92.0`?"* Next week, we break the single-vector bottleneck completely.

---

## Chapter 4: Inside a Modern Vision-Language Model (VLM)

Contrastive models like CLIP can *score* similarity between an image and a sentence, **but they cannot generate answers or reason step by step**. To actually read a chart, do arithmetic on two table rows, and explain the result in natural language, we connect a vision encoder to an autoregressive LLM.

### 4.1 The Three-Component Architecture

Almost every modern open-weight VLM (LLaVA, PaliGemma, Qwen2.5-VL, InternVL) follows the same clean 3-component blueprint:

```text
  Rendered PDF Page Image                    User Text Prompt
      (H × W × 3)                     "What is Q3 revenue in Fig 2?"
           │                                         │
           ▼                                         ▼
  ┌─────────────────────┐                   ┌─────────────────────┐
  │   Vision Encoder    │                   │   Text Tokenizer    │
  │   (ViT / SigLIP)    │                   │  + Embedding Table  │
  └─────────────────────┘                   └─────────────────────┘
           │  visual patch tokens                    │  text token embeddings
           │  (N_v × d_vision)                       │  (N_t × d_llm)
           ▼                                         │
  ┌─────────────────────┐                            │
  │ Multimodal Projector│                            │
  │  (Linear / 2-layer  │                            │
  │        MLP)         │                            │
  └─────────────────────┘                            │
           │  aligned visual tokens                  │
           │  (N_v × d_llm)                          │
           └───────────────────┬─────────────────────┘
                               ▼
              Concatenated Token Sequence
              [IMG_1, ..., IMG_Nv, TXT_1, ..., TXT_Nt]
                     shape: (N_v + N_t, d_llm)
                               │
                               ▼
                   ┌───────────────────────┐
                   │     LLM Decoder       │
                   │ (Causal Self-Attn +   │
                   │   Next-Token Head)    │
                   └───────────────────────┘
                               │
                               ▼
           "In Figure 2, Q3 revenue is $198.8M (+40% YoY)."
```

Look closely at how shockingly clean this is:
1. **Vision Encoder (ViT / SigLIP):** Turns the rendered page image into a sequence of $N_v$ visual patch embeddings of width $d_{\text{vision}}$ (e.g., `1152`).
2. **Multimodal Projector (Adapter):** A tiny linear layer or 2-layer MLP that translates visual feature vectors from dimension $d_{\text{vision}}$ into the LLM's native token embedding space $d_{\text{llm}}$ (e.g., `2048` or `3584`). To the LLM, a projected image patch is **mathematically indistinguishable from a word embedding**.
3. **LLM Decoder:** Concatenates the $N_v$ visual tokens with the $N_t$ text tokens and generates the answer autoregressively—attending seamlessly across both pixels and words inside the exact same self-attention layers.

### 4.2 The Two-Stage Training Recipe (The LLaVA Paradigm)

You cannot just plug a pretrained ViT into a pretrained LLM with a random MLP and expect it to read charts. Training happens in two distinct stages:

- **Stage 1 — Feature Alignment (Pretraining):**
  Both the Vision Encoder **and** the LLM Decoder are **frozen**. Only the tiny Multimodal Projector (MLP) is trained on image–caption pairs using next-token prediction loss. This teaches the projector a "dictionary translation" from visual patch geometry into the LLM's existing semantic space without destroying the LLM's language abilities.
- **Stage 2 — Visual Instruction Tuning (Fine-Tuning):**
  The Vision Encoder usually remains frozen (or uses a tiny learning rate), while both the **Projector and LLM** are fine-tuned on diverse multimodal instruction data: chart Q&A, table extraction, OCR transcription, document layout understanding, multi-turn dialogue, and chain-of-thought reasoning. This is the stage that turns *"sees an image"* into *"accurately reads the y-axis tick at 42 ms and divides it by the baseline."*

> **Key Insight:** Under the hood, a VLM does **not** run OCR and pass text to an LLM. It converts pixels directly into continuous soft tokens inside the LLM's embedding space, letting self-attention read text, font weight, border lines, colors, and curve slopes *all at once*.

---

## Chapter 5: Reality Check — Where VLMs Still Fail (Why Weeks 3–5 Exist)

After watching `Qwen2.5-VL-3B-Instruct` effortlessly solve your broken Week 1 charts and multi-column tables, it is tempting to think: *"Problem solved! Just pass every PDF page straight into a VLM."*

Here are the **three walls** where naive "just use a VLM" pipelines crash—and why each remaining week of this project exists:

1. **The Scaling Limit (Why Week 3 Exists — Visual Retrieval):**
   At ~1,280 visual tokens per page, a modest 500-page technical corpus represents **640,000 visual tokens**. Even if a model advertises a huge context window, running quadratic prefill self-attention over hundreds of page images for *every single user question* would cost seconds-to-minutes of latency, gigabytes of KV-cache VRAM, and massive compute bills—while suffering severely from the "lost in the middle" effect. You **must** have a fast visual retriever (**ColPali / ColQwen** in Week 3) that narrows 500 pages down to the top 1–3 pages *before* calling the VLM.

2. **Unverifiable Answers (Why Week 4 Exists — Bounding-Box Grounding):**
   Even when a VLM reads the right page, a bare text output like *"EBITDA margin was 18.4%"* forces the user to **blindly trust the model** and manually hunt across a dense PDF to audit the number. In high-stakes domains (finance, medicine, engineering), answers must be **visually grounded**: returning exact `[x1, y1, x2, y2]` bounding boxes highlighting the chart bar or table cell that supports the claim.

3. **Visual Hallucinations & Language-Prior Bias (Why Week 5 Exists — Verification & Abstention):**
   VLMs inherit powerful statistical priors from their LLM backbones. If a bar chart looks blurry or a famous benchmark table was modified with a subtle number change, a VLM can **ignore the pixels** and hallucinate the number it *expects* from pretraining (*language-prior bias*). Likewise, when asked about a detail that does not exist on the page, VLMs eagerly fabricate plausible-sounding values. That is why Week 5 builds an **anti-hallucination engine**: decomposing answers into atomic claims, verifying each claim against visual evidence, and enforcing **strict abstention** when evidence is insufficient.

---

## Deep-Dive Video Curriculum (~3–3.5 Hours)

Watch these in order. Videos 1–3 cover VLMs and Vision Transformers from scratch; Videos 4–5 dive deep into CLIP contrastive alignment; Videos 6–7 walk through LLaVA visual instruction tuning and coding PaliGemma's SigLIP + projector architecture from scratch.

| # | Topic | Video Title | Duration | Link |
| :-: | :--- | :--- | :---: | :--- |
| 1 | VLM Big Picture | What Are Vision Language Models? How AI Sees & Understands Images (IBM Technology) | ~12 min | https://www.youtube.com/watch?v=lOD_EE96jhM |
| 2 | ViT Paper Walkthrough | An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (Yannic Kilcher) | ~37 min | https://www.youtube.com/watch?v=TrdevFK_am4 |
| 3 | ViT From Scratch | Build Vision Transformer ViT From Scratch - Intuition and coding (Vizuara) | ~45 min | https://www.youtube.com/watch?v=ZRo74xnN2SI |
| 4 | CLIP Intuition | How AI 'Understands' Images (CLIP) (Computerphile) | ~16 min | https://www.youtube.com/watch?v=KcSXcpluDe4 |
| 5 | CLIP Paper Explained | OpenAI CLIP - Connecting Text and Images \| Paper Explained (The AI Epiphany) | ~40 min | https://www.youtube.com/watch?v=fQyHEXZB-nM |
| 6 | LLaVA Training Recipe | Visual Instruction Tuning using LLaVA (Data Science Gems) | ~20 min | https://www.youtube.com/watch?v=ZHhuPYgbVzw |
| 7 | PaliGemma / SigLIP Code | Coding a Multimodal VLM (PaliGemma) from Scratch — Watch segments `00:29:13–00:54:25` (ViT/SigLIP) & `02:18:30–02:40:00` (PaliGemma Architecture) (Umar Jamil) | ~45 min selected | https://www.youtube.com/watch?v=vAmKB7iPkWw |

<details>
<summary>Optional Deep-Dive Reading & Reference Docs</summary>

If you prefer written technical references alongside or after the video track, bookmark these verified resources:

- **VLM Architecture Overview:** [Hugging Face Blog — Vision Language Models Explained](https://huggingface.co/blog/vlms)
- **Conceptual Reference:** [IBM Think — What Are Vision Language Models (VLMs)?](https://www.ibm.com/think/topics/vision-language-models)
- **Week 2 Model Card:** [Qwen2.5-VL-3B-Instruct Model Card (Hugging Face)](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)

</details>

---

## Week 2 Hands-On Milestone & Submission Checklist

Now test every concept from this mini-book on your own PDFs—and watch Text-RAG failures flip to VLM wins (while spotting the new limits firsthand).

### Step-by-Step Instructions

1. **Reuse Your Week 1 Testbed**
   Bring the exact same **3–5 visually dense PDFs** and **10 queries** (5 pure text + 5 visual/structured) from Week 1.

2. **Categorize Your Week 1 Failures**
   Map every failed Week 1 query into the formal 5-class taxonomy inside [`vlm_comparison_template.md`](vlm_comparison_template.md):
   `Visual Blindness (Charts/Diagrams)`, `Layout Collapse (Tables/Multi-Column)`, `Context Split`, `Math/Symbol Corruption`, or `OCR/Scan Noise`.

3. **Run [`vlm_experiments.ipynb`](vlm_experiments.ipynb) on a Google Colab T4 GPU**
   - Switch Colab runtime to **GPU → T4** (`Runtime → Change runtime type → T4 GPU`).
   - Run the **patching & resolution experiment** to inspect token counts and visually see what $224 \times 224$ squishing does to 9 pt PDF text.
   - Run **CLIP page retrieval** across your rendered pages to observe the **single-vector bottleneck** on fine-grained table/chart queries.
   - Run your failed visual queries directly through **`Qwen/Qwen2.5-VL-3B-Instruct`** on rendered page images (and compare low vs. mid/high `max_pixels` resolution budgets).

4. **Complete [`vlm_comparison_template.md`](vlm_comparison_template.md)**
   Record Week 1 Text-RAG vs. Week 2 VLM Page-Image results side-by-side, assign a verdict (`Fixed`, `Partial`, or `Still Failed`), log DPI/hallucination notes, and answer the 3 reflection questions.

### Submission Checklist

- [ ] [`vlm_experiments.ipynb`](vlm_experiments.ipynb) runs end-to-end on a free Colab **T4 GPU** runtime with saved cell outputs.
- [ ] All Week 1 failures categorized in the **Failure Taxonomy Summary Table** inside [`vlm_comparison_template.md`](vlm_comparison_template.md).
- [ ] **10-query side-by-side comparison** completed against `Qwen/Qwen2.5-VL-3B-Instruct` with `Fixed` / `Partial` / `Still Failed` verdicts and notes.
- [ ] All **3 reflection questions** answered (what VLMs fixed immediately, where low resolution hurt accuracy, and why passing every page to a VLM does not scale).
