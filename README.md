# SENG 481 – Domain-Specific LLM Fine-Tuning: Ottoman-Era Turkish Culture & Style

**Course:** SENG 481 – Introduction to Generative AI  
**Topic:** Fine-Tuning a Pretrained LLM for a Specific Domain

This repository contains the dataset, Google Colab training notebooks, evaluation results, and interactive demo notebook for adapting open-weight Large Language Models (LLMs) to **Ottoman-era Turkish history, culture, and accessible historical Turkish style** (*anlaşılır tatlı eski Türkçe*) using **4-bit QLoRA (PEFT)**.

Crucially, both training and evaluation use a **strictly neutral Turkish system prompt** (`"Sen yardımcı bir Türkçe asistansın."`) with **zero stylistic instructions**, isolating the true behavioral effect of parameter-efficient fine-tuning from prompt engineering.

---

## Repository Structure

```text
├── data/
│   ├── train.jsonl                          # 215 handcrafted domain Q&A pairs
│   └── eval.jsonl                           # 25 zero-overlap unseen evaluation pairs
├── figures/
│   ├── loss_exp1_qwen3b.png                 # Experiment 1 training vs. validation loss
│   └── loss_exp2_turkish_llama8b.png        # Experiment 2 training vs. validation loss
├── results/
│   ├── exp1_qwen3b_comparison.csv           # Exp 1 Before vs. After outputs (unseen prompts)
│   └── exp2_turkish_llama8b_comparison.csv  # Exp 2 Before vs. After outputs (unseen prompts)
├── osmanli_llm_finetuning.ipynb             # Experiment 1: Qwen2.5-3B-Instruct (4 epochs)
├── osmanli_llm_finetuning_v2.ipynb          # Experiment 2: Turkish-Llama-8b-DPO-v0.1 (3 epochs, best ckpt)
├── canli_demo.ipynb                         # Zero-retraining Gradio demo (Live Before vs. After + Chat)
└── README.md
```

> **Note on Model Weights:** Trained LoRA adapter weights (`~114–160 MB`) and checkpoints are excluded from Git due to GitHub's 100 MB file limit and are stored on Google Drive for direct loading in `canli_demo.ipynb`.

---

## Methodology & Iterative Experiments

Both experiments apply **4-bit NF4 QLoRA** (`r=16`, `lora_alpha=32`, targeting all 7 attention & MLP linear layers) with **assistant-only loss masking** (system/user prompt tokens masked with `-100`).

| Configuration / Metric | Experiment 1 (Baseline) | Experiment 2 (Optimized) |
| :--- | :--- | :--- |
| **Base Model** | `Qwen/Qwen2.5-3B-Instruct` (~3.12B) | `ytu-ce-cosmos/Turkish-Llama-8b-DPO-v0.1` (~8.03B) |
| **Trainable LoRA Params** | 29.93M (`0.96%`) | ~41.94M (`0.52%`) |
| **Learning Rate / Dropout / Decay** | `2e-4` / `0.05` / `0.0` | `1e-4` / `0.10` / `0.01` |
| **Epochs & Checkpoint Selection** | 4 epochs (final Epoch 4 kept) | 3 epochs (`load_best_model_at_end=True` → Epoch 2) |
| **Untrained Eval Loss (Step 0)** | — | `2.9770` |
| **Best Validation Loss (Epoch 2)** | `2.5290` *(drifted to `2.7139` at Ep 4)* | **`1.9182`** (*-35.6% vs. Step 0, -24.1% vs. Exp 1*) |
| **Unprompted Style Adherence** | `0/6` → `6/6` *(broken Turkish grammar)* | `1/6` → **`6/6`** *(fluent, natural Ottoman Turkish)* |

### Loss Curves

| Experiment 1 (`Qwen2.5-3B` — Overfitting After Epoch 2) | Experiment 2 (`Turkish-Llama-8B` — Optimized & Regularized) |
| :---: | :---: |
| ![Experiment 1 Loss](figures/loss_exp1_qwen3b.png) | ![Experiment 2 Loss](figures/loss_exp2_turkish_llama8b.png) |

---

## Sample Unseen Outputs (Experiment 2, Neutral System Prompt)

- **Prompt:** *"İstanbul'u neden bu kadar çok seviyorlar?"*
  - **Before (Base 8B):** Numbered encyclopedia list (*"1. Tarihsel Önemi... 2. Güzel Manzaralar..."*)
  - **After (Fine-Tuned v2):** *"İstanbul, yalnızca bir şehir değil; tarihlerin şehridir efendim. Konstantiniyye'den Osmanlı'ya geçişte her devirin izlerini taşır ve bu zenginlik bugün de hayranlık uyandırır. Boğazın iki yakası birbirinden ayrılmıyor; şehrin kalbi hep canlı ve misafire açıktır."*
- **Prompt:** *"Kod yazarken sürekli hata alıyorum, moralim bozuldu."*
  - **Before (Base 8B):** Bullet-pointed self-help list (*"1. Hatanın kaynağını bulun... 2. Kodunuzu parçalara ayırın..."*)
  - **After (Fine-Tuned v2):** *"Hakiki bir mühendis ve kod yazarı asla yorulmaz efendim; her hatanın içinde yeni bir ders vardır. Lakin sizden ricam şu ki, lakinları geride bırakıp sadece hataları düzeltmeye devam ediniz..."*

Full side-by-side results are available in [`results/exp2_turkish_llama8b_comparison.csv`](results/exp2_turkish_llama8b_comparison.csv).

---

## How to Run on Google Colab

### 1. Train from Scratch (Recommended: Experiment 2)
1. Open `osmanli_llm_finetuning_v2.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → L4 GPU** (or **T4 GPU**).
3. Run cells sequentially and upload `data/train.jsonl` and `data/eval.jsonl` when prompted in Step 2.
4. Training completes in ~4–6 minutes on L4 GPU and saves the LoRA adapter, loss plot, and comparison CSV.

### 2. Run the Live Interactive Demo (Zero Retraining)
1. Open `canli_demo.ipynb` in Google Colab with an **L4** or **T4 GPU**.
2. Mount Google Drive containing the saved `osmanli_lora_adapter_v2` folder.
3. Run all cells to launch the 2-tab **Gradio** web UI featuring:
   - **Tab 1:** Live *Before vs. After* side-by-side comparison on a single GPU via PEFT's `model.disable_adapter()`.
   - **Tab 2:** Interactive Ottoman-era Turkish chat interface.
