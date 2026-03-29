# Transformer Language Model for Beginners

A **small from-scratch Transformer** that learns to predict the next token on a tiny text corpus. The code is split into folders (`config/`, `data/`, `model/`, `utils/`) so beginners can read training, the model, and data loading separately.

## Reference

This repository is a **re-implementation** of **[Transformer-from-scratch](https://github.com/waylandzhang/Transformer-from-scratch)**. The main goal here is a **clearer project layout** and easier navigation while you learn.

---

## Repository layout

| Path | Role |
|------|------|
| `train_minimal.py` | Shortest path: load data → train → save weights → print a short sample. **Start here.** |
| `train.py` | Full training: validation, early stopping, mixed precision, etc. |
| `play.py` | Load a checkpoint and generate text from a prompt. |
| `config/` | Hyperparameters (`ConfigMinimal` vs `Config`). |
| `data/` | Corpus loading and optional download. |
| `model/` | Attention, FFN, full Transformer. |
| `utils/` | Batches, generation helper, full training utilities. |
| `output/` | Saved weights (created when you train). |

---

## Conda environment for this project

Open a terminal and **go to the folder that contains `train_minimal.py`** (the root of this repo):

```bash
cd /path/to/transformer
```

Create a environmen:

```bash
conda create -n transformer python=3.10 -y
conda activate transformer
```

Install the packages this repo needs:

```bash
pip install -r requirements.txt
```

That installs **PyTorch**, **tiktoken**, and **requests** (for downloading the sample text if it is not on disk yet).

> **GPU:** For CUDA builds, many people install PyTorch first using the [official “Get Started”](https://pytorch.org/get-started/locally/) instructions, then run `pip install tiktoken requests` so `requirements.txt` does not replace their CUDA-enabled `torch`. If you use plain `pip install -r requirements.txt`, you still get a working **CPU** setup.

---

## Run minimal training

Stay in the **project root**, with the Conda environment **activated**, then run:

```bash
python train_minimal.py
```

What this does:

- Reads and tokenizes the sample sales-textbook text (may **download** once if missing).
- Trains a small Transformer for a fixed number of steps.
- Saves **`output/model_minimal.pt`**.
- Prints a short **generated** continuation.

If imports fail, check that your current directory is the repo root (the same folder as `train_minimal.py`).

---

## After training

- Try `python play.py --minimal` to generate from your own prompt (see `play.py` for flags).

The sample corpus URL is configured in `data/fetch_corpus.py`. Use it for local learning; check the original source’s terms if you reuse the data elsewhere.
