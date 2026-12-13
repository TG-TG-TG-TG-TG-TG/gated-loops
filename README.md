# Gated Loops: Learning How Much to Reuse Each Block

Code, results and paper for *Gated Loops: Learning How Much to Reuse Each Block* (Jakub Michałek, 2026).
The paper is on alphaXiv: https://www.alphaxiv.org/abs/2612.gated-loops-transformer-weight-reuse. A copy is in [`paper.pdf`](paper.pdf), and its LaTeX source is in [`paper/`](paper/).

Running each transformer block twice with the same weights (a *loop*) adds depth without adding parameters. In our
45M-parameter models the second pass mostly repeats the first, and the looped 12-layer model is worse than the 6-layer
model it is built from. Multiplying the second pass's attention and MLP outputs by two learned scalars per block, started
at zero and trained with a 30× learning rate (12 parameters in total), fixes this: the *gated loop* is the best model in
the study. The learned scalars turn mostly negative, so the second pass subtracts part of its own update.

Validation loss after 160M tokens (mean of seeds 0–2, learning rate 6e-4; the paper has all comparisons and controls):

| model | params | val loss |
|---|---|---|
| loop (6 blocks run twice) | 44.6M | 4.037 |
| base (6 blocks, once) | 44.6M | 4.017 |
| **gated loop** | 44.6M + 12 | **3.971** |

At learning rate 9e-4 base and gated loop both improve by about 0.09 (3.928 and 3.884) and the gap between them stays the same.

Scale: one model size (d=512, 6 blocks, 12 virtual layers), up to 160M training tokens of FineWeb-Edu, 3 seeds, one
RTX 5070 Ti. Read the paper's Limitations section before drawing conclusions about larger models.

## Layout

| file | what it is |
|---|---|
| `model.py` | the model and every variant (`ALL_CONFIGS`), the gated second pass, parameter and FLOP counts |
| `train.py` | language-model training and evaluation (MXFP8 linear layers, cuDNN attention, AdamW) |
| `dense_impls.py` | the linear-layer backends (`mxfp8_jax` for all LM runs, `bf16` for Capo) |
| `capo.py`, `capacity_data.py` | the knowledge-capacity (Capo) test; `capo_reeval.py` re-scores in FP32, `capo_passes.py` measures the second pass |
| `khop.py` | the multi-hop task (calibration only, see the paper's Limitations) |
| `prep_data.py`, `prep_ood.py` | build every dataset from scratch (FineWeb-Edu, Polish Wikipedia, synthetic biographies) |
| `tests*.py` | correctness tests; their logs are in `results/tests_*.txt` |
| `analyse.py` | loaders and the paired decision rule |
| `results/` | one JSON per run (curves, final losses, gates, diagnostics) |
| `paper/make_all.py` | every number, table and figure of the paper from `results/` |
| `reproduce.sh` | every command behind the paper, in paper order |

## Setup

Linux (or WSL2) with an NVIDIA GPU that supports MXFP8 (Blackwell, e.g. RTX 50-series), Python 3.12 (tested with driver 610.88).

```bash
python -m venv ~/.venv && source ~/.venv/bin/activate
pip install -r requirements.txt
```

## Reproduce

```bash
python prep_data.py all && python prep_ood.py   # ~/vl-data, about 0.6 GB
bash reproduce.sh                                # every run, about 20 GPU-hours on one RTX 5070 Ti
```

Single runs, for example the gated loop and loop for one seed at 40M tokens:

```bash
python train.py --configs gate_loop,loop --seeds 0 --tokens 40e6 --lr 6e-4 --eval_every_tokens 4e6 --tag screen
```

To rebuild the paper from the released results only (no GPU needed):

```bash
cd paper && python make_all.py && tectonic main.tex
```

Notes:
- The training file depends on the Hugging Face streaming shuffle; another `datasets` version may give a slightly different
  document order and so slightly different numbers. The paired comparisons hold the data order fixed per seed.
- This repository contains only what the paper uses. Variants and logs from exploratory runs that are not in the paper were
  left out, and the released test logs keep only the lines about the variants here. The model code was checked to give
  bit-identical parameters and logits for every released variant against the code the runs used.
- `results/tests_gates.txt` also records that each extension of `model.py` left earlier variants bit-identical; that check
  compared against private snapshots of the code and is not included.

## License

Code: MIT (see `LICENSE`). Paper, figures and results: CC BY 4.0.

## Acknowledgements

The author conceived the study, designed the experimental protocol and directed the research. Claude (Anthropic) was used
as a research assistant: it implemented the code to the author's specification, ran the training jobs and drafted the text,
which the author reviewed and revised.

## Citation

```bibtex
@misc{michalek2026gatedloops,
  title     = {Gated Loops: Learning How Much to Reuse Each Block},
  author    = {Micha{\l}ek, Jakub},
  year      = {2026},
  publisher = {alphaXiv},
  url       = {https://www.alphaxiv.org/abs/2612.gated-loops-transformer-weight-reuse},
  note      = {Code: \url{https://github.com/TG-TG-TG-TG-TG-TG/gated-loops}}
}
```
