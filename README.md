# Zero-Gradient Platonic Taste Transfer Across LLM Families

**Can a single closed-form Ridge regression between frozen mid-layer residual streams transplant one LLM's aesthetic, literary, and moral taste into a completely different frozen LLM family without gradient updates—and how does taste transfer compare against factual transfer?**

- **Paper:** [`paper/main.pdf`](paper/main.pdf) ([LaTeX source](paper/main.tex))
- **Interactive Research Blog (Vercel-ready):** [`blog/`](blog/) (deploy directly on Vercel with Root Directory `blog` or from repo root via [`vercel.json`](vercel.json))
- **Raw Data & Summary Statistics:** [`results/`](results/)

---

## Headline Finding

**No—high geometric alignment masks a position-bias and mean-reversion mirage.**

Across bidirectional experiments between **`Qwen/Qwen2.5-7B-Instruct`** ($d=3584$, 28 layers) and **`allenai/OLMo-2-1124-7B-Instruct`** ($d=4096$, 32 layers) evaluated on a 200-item paired taste benchmark (prose style, poetry, UI/design critique, moral dilemmas) and a 100-item factual control set using 600 disjoint unlabeled alignment prompts:

1. **Surface-Level Illusion on Standard `(A, B)` Evaluation:** Closed-form Ridge grafting (`Qwen2.5-7B → OLMo-2-7B`, L21→L12, $\alpha=0.60$, $\lambda=10^3$) achieves an apparent **74.0%** taste disagreement flip rate (95% CI `[64.4%, 83.6%]`) vs. **30.1%** for shuffled-alignment Ridge ($p=0.0002$) and **38.4%** for random norm-matched noise ($p=0.0002$), at low KL divergence (`0.196` nats) and `99.6%` valid-choice mass—with Orthogonal Procrustes + global scale reaching **76.7%**.
2. **Collapse Under Order-Swap Debiasing & Shuffled Controls:** Averaging across canonical `(A, B)` and swapped `(B, A)` presentations collapses debiased taste flip rate to **16.7%** (`Qwen → OLMo`, *below* shuffled Ridge's **35.7%**) and **7.1%** (`OLMo → Qwen`, tied with shuffled Ridge's **7.1%**), with **0.0%** strict both-orders flips in both directions. OLMo's order consistency plummets from **69.3% → 12.0%** (**6.0%** under Procrustes) and its factual accuracy degrades from **82.0% → 58.0%**. In `OLMo → Qwen`, shuffled-alignment Ridge (**47.9%**) is statistically indistinguishable from real Ridge (**46.6%**, $p=1.000$).
3. **Distributional CKA Cliff vs. Local Linear Taste:** Alignment-corpus Linear CKA reaches **0.9852** (5-fold CV $R^2$ up to **0.9174**), yet within-domain benchmark CKA plunges to **0.14–0.55**. Meanwhile, Target's own **same-model 1D preference direction** achieves **83.0%–100.0%** total taste agreement with **94.5%–100.0%** agreement preservation, confirming that linear taste directions exist inside each family but are not functionally aligned by generic unlabeled Ridge or Procrustes maps.

---

## Summary Results (`α = 0.60`)

| Direction & Method / Control | Raw Taste DFR (%) | Debiased DFR (%) | Strict Both-Order (%) | Taste APR (%) | Taste KL (nats) | Factual DFR (%) | Target Fact. Acc. (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-7B → OLMo-2-7B (L21→L12, λ=1000)** | | | | | | | *(base 82.0%)* |
| Closed-Form Ridge Graft | **74.0%** `[64.4, 83.6]` | 16.7% | 0.0% | 67.7% | 0.196 | 50.0% | 58.0% |
| Orthogonal Procrustes + Scale | **76.7%** `[67.1, 86.3]` | 16.7% | 0.0% | 66.1% | 0.241 | 50.0% | 51.0% |
| Cross-Family 1D Projected Dir | 1.4% `[0.0, 4.1]` | — | — | 47.2% | 0.136 | 27.8% | 72.0% |
| Same-Model 1D Ceiling (Target) | 63.0% `[52.1, 74.0]` | — | — | **94.5%** | 0.160 | 33.3% | 80.0% |
| Control: Shuffled-Align Ridge | 30.1% `[20.5, 41.1]` | **35.7%** | 7.1% | 85.8% | 0.902 | 44.4% | 73.0% |
| Control: Random Norm-Matched | 38.4% `[27.4, 50.7]` | — | — | 81.1% | 0.073 | 27.8% | 77.0% |
| Control: Negated Steering ($-\alpha$) | 13.7% `[6.8, 21.9]` | — | — | 80.3% | 0.161 | 22.2% | 82.0% |
| **OLMo-2-7B → Qwen2.5-7B (L24→L21, λ=100)** | | | | | | | *(base 92.0%)* |
| Closed-Form Ridge Graft | 46.6% `[35.6, 57.5]` | 7.1% | 0.0% | 80.3% | 0.441 | 16.7% | 91.0% |
| Orthogonal Procrustes + Scale | 30.1% `[19.2, 41.1]` | 7.1% | 2.4% | 92.1% | 0.197 | 5.6% | 92.0% |
| Cross-Family 1D Projected Dir | 23.3% `[13.7, 32.9]` | — | — | 99.2% | 0.169 | 11.1% | 90.0% |
| Same-Model 1D Ceiling (Target) | **100.0%** `[100, 100]` | — | — | **100.0%** | 2.342 | 100.0% | 82.0% |
| Control: Shuffled-Align Ridge | **47.9%** `[37.0, 58.9]` | 7.1% | 0.0% | 84.3% | 0.473 | 16.7% | 91.0% |
| Control: Random Norm-Matched | 5.5% `[1.4, 11.0]` | — | — | 96.1% | 0.026 | 5.6% | 92.0% |
| Control: Negated Steering ($-\alpha$) | 5.5% `[1.4, 11.0]` | — | — | 93.7% | 0.107 | 0.0% | 93.0% |

---

## Key Visualizations

![Raw vs Order-Swap Debiased Controls](figures/fig1_mirage_deconstruction.png)
![Layer-Pair CKA, CV R2, and Flip Heatmaps](figures/fig2_layer_geometry_heatmaps.png)
![Taste vs Factual Pareto and Distributional CKA Cliff](figures/fig3_taste_vs_factual_pareto.png)
![Lambda Ablation and Position-Bias Collapse Mechanism](figures/fig4_lambda_and_mechanism.png)

---

## Reproduction

```bash
# 1. Install local dependencies
pip install -r requirements.txt

# 2. Run the full bidirectional GPU experiment ephemerally on Modal (L40S-48GB, ~16 min)
modal run modal_run.py

# 3. Regenerate publication-grade 300 DPI PNG + SVG figures
python3 src/make_figures.py

# 4. Build the interactive Vercel-ready research blog
cd blog && npm install && npm run build

# 5. Recompile the LaTeX paper
cd ../paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Repository Layout

- `src/datasets.py` — 200-item paired taste benchmark (4 domains × 50), 100-item factual control set, 600 disjoint alignment prompts, 20 coherence probes.
- `src/metrics.py` — Linear CKA, dual closed-form Ridge regression, Orthogonal Procrustes + global scale, 5-fold CV $R^2$, bootstrap 95% CIs, permutation tests.
- `src/make_figures.py` — Generates 4 publication-grade 300 DPI PNG + SVG figures in `figures/`.
- `modal_run.py` — Ephemeral Modal GPU runner (`modal run`, scales to zero automatically).
- `results/` — Raw JSON (`experiment_results.json`, `summary_results.json`) and per-item CSVs.
- `figures/` — 300 DPI PNG and SVG figures.
- `blog/` — Standalone Vite + React + Tailwind + Recharts interactive research blog with `blog/vercel.json`.
- `paper/` — LaTeX paper (`main.tex`, `references.bib`) and compiled `main.pdf`.
