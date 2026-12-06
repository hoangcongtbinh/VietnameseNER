# Design: HTML Slide Deck for PhoNER_COVID19 Three-Branch NER

**Intent:** A 10–15 minute academic presentation deck in HTML for presenting the UET Deep Learning course project (*Nhận dạng Thực thể có tên Tiếng Việt trên Dữ liệu PhoNER_COVID19*) to the instructor, grounded strictly in `docs/report/main.tex` and `outputs/three_branches_summary.md`.

**Constraints:**
- **Zero gradients anywhere** (no CSS `linear-gradient`, `radial-gradient`, `conic-gradient`, or SVG gradients). Strictly flat solid surfaces.
- **100% offline self-contained** single HTML file at `docs/slides/index.html`, referencing existing local figures in `../report/figures/`.
- **16:9 fixed-aspect responsive scaling** (`1280×720`) so tables and charts never overflow on classroom projectors, plus clean 16:9 `@media print` PDF export.

**Approaches Considered:**
1. **Single-file HTML/CSS/JS (Swiss Academic Flat Light)** — Selected. Zero network dependency, high contrast on bright classroom projectors, clean keyboard navigation (`Arrow`, `Space`, `F`, `G`), image zoom lightbox, and print-to-PDF support.
2. **Reveal.js Dark Flat** — Rejected due to CDN dependency and lower readability of dense metric tables on bright classroom projectors.
3. **Interactive Chart.js / Warm Editorial** — Rejected to avoid external chart CDN dependency and keep visual consistency with the report's existing high-resolution figures.

**Slide Structure (12 Slides):**
1. Title, Authors & Key Headline Metrics
2. Problem Statement, Vietnamese Challenges & Annotated Example Sentence
3. Three-Branch Overview & Project Contributions
4. PhoNER_COVID19 Dataset, Shared Pipeline & Evaluation Protocol
5. Branch 1: BiLSTM-CRF from Scratch (Architecture, CRF Math & Unit Tests)
6. Branch 2: Pretrained Transformers (PhoBERT & XLM-R, `torch.gather` Alignment)
7. Branch 3: LLM In-Context Learning (Gemini 3.5 Flash Lite, Prompting & JSON-to-IOB2)
8. Main Results Comparison (6 Representative Models + Overall F1/OOV Chart)
9. Per-Entity F1 Across All 10 Entity Types (Chart + Table)
10. Ablation Studies (BiLSTM-CRF 7 Variants & Transformer Design Validation)
11. Span Error Analysis & Qualitative Error Examples (from `main.tex`)
12. Deployment Trade-offs, Limitations, Team Contributions & Demo Transition
