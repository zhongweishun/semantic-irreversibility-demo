# Semantic irreversibility: the power-law spectrum on one text

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zhongweishun/semantic-irreversibility-demo/blob/main/demo.ipynb)

<img src="figures/spectrum_pythia14b.png" width="420" align="right">

This is a minimal companion to [*Semantic irreversibility: how language models learn the arrow of time from syntax to reasoning*](https://arxiv.org/abs/2612.05007) by Junang Li and Weishun Zhong. It recomputes the power-law irreversibility spectrum (Fig. 1a) for one narrative text and its LLM-built semantic tree, using a Hugging Face language model.

**This is a toy example on a single text.** It lets you explore the core idea of the paper: reverse the order of a text's semantic chunks, at every scale, and measure how much less likely a language model finds the result. The paper's results average over many texts and corpora.

$$\sigma_L(y) = \frac{1}{B(y)}\log\frac{P_\theta(y\mid h)}{P_\theta(R_L\,y\mid h)}\qquad\text{(nats per byte)}$$

Here $R_L$ reverses the order of the level-$L$ blocks of the tree and leaves each block's interior intact. Plotted against mean block size, $\sigma_L \propto \text{size}^{-0.8}$ between 10 and 1000 bytes.

## Run it
- **In the browser:** click the badge, then choose *Runtime → Run all*. Use a T4 GPU, which is free. The notebook embeds the library code and the example tree, so you don't need to clone anything.
- **Locally:** `pip install torch transformers matplotlib`, then:

```python
from semirrev import load_tree, Scorer, spectrum, fit_power_law, plot_spectrum

tree = load_tree("data/narr_17.json")
rows = spectrum(tree, Scorer("EleutherAI/pythia-1.4b-deduped"))
print(fit_power_law(rows))            # slope ≈ -0.80
plot_spectrum({"narr_17": rows}, fit="narr_17")
```

## What's here
| file | what |
|---|---|
| `demo.ipynb` | Colab notebook in five parts: (1) the tree and its block reversals, (2) load a model, (3) the spectrum and power-law fit, (4) the same tree under Pythia-1.4B at four pre-training checkpoints, (5) acquisition curves and acquisition times $\tau_{50}$ across ten Pythia-1.4B checkpoints (Fig. 1b) |
| `semirrev.py` | about 200 lines: frontier reversal on span trees, a Hugging Face scorer that follows the paper's Pythia protocol, the fit and the plot |
| `data/narr_17.json` | one narrative (NarrativeQA plot summary, 4,850 bytes) with its 12-level token tree from the paper's LLM chunker (DeepSeek-V4-Flash, K = 4) |
| `data/paper_narrative_mean.csv` | the paper's narrative-corpus mean spectrum (99 texts), drawn as the reference curve |
| `make_notebook.py` | regenerates `demo.ipynb` from `semirrev.py` and `data/` |

## During pre-training
<img src="figures/spectrum_checkpoints.png" width="420" align="right">

Section 4 of the notebook scores the same tree with Pythia-1.4B at four checkpoints. The spectrum rises with training, and small chunks acquire their arrow first. At step 128, reversed words and phrases are already penalized, but σ for the two largest chunk sizes is still slightly below zero. The table gives σ_L in nats/byte:

| chunk size | step 128 | step 512 | step 2,000 | step 143,000 |
|---|---|---|---|---|
| 1,212 B | −0.002 | 0.005 | 0.008 | 0.026 |
| 124 B | 0.006 | 0.023 | 0.049 | 0.086 |
| 47 B | 0.034 | 0.082 | 0.130 | 0.196 |
| 10 B | 0.109 | 0.300 | 0.472 | 0.606 |
| 5 B | 0.216 | 0.596 | 0.705 | 0.859 |

<br clear="right">

## Acquisition curves (Fig. 1b)
<img src="figures/acquisition_pythia14b.png" width="420" align="right">

Section 5 follows the paper's Fig. 1b. It scores the tree with Pythia-1.4B at ten checkpoints (steps 0, 2, 8, 32, 128, 512, 2,000, 8,000, 32,000 and 143,000). Each level's $\sigma_L$ is divided by its own final value, which turns every level into an S-shaped curve. The acquisition time $\tau_{50}$ is the first step at which a level reaches 50% of its final value, interpolated linearly in log(step) between neighbouring checkpoints. The figure shows four levels, from paragraph-sized blocks (level 1) down to single tokens (level 12). Smaller chunks reach 50% earlier:

| level | chunk size | $\tau_{50}$ (step) |
|---|---|---|
| 1 | 1,212 B | 5,058 |
| 3 | 124 B | 1,450 |
| 6 | 10 B | 525 |
| 12 | 4.6 B (single tokens) | 230 |

The ten Pythia-1.4B checkpoints total 29 GB. On Colab, the notebook deletes each one after scoring it.

<br clear="right">

## Citation
If you use this code, please cite the paper:

```bibtex
@misc{li2026semanticirreversibilitylanguagemodels,
      title={Semantic irreversibility: how language models learn the arrow of time from syntax to reasoning},
      author={Junang Li and Weishun Zhong},
      year={2026},
      eprint={2612.05007},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.05007},
}
```

## Data source
The example text is a plot summary from [NarrativeQA](https://github.com/google-deepmind/narrativeqa) (Kočiský et al., 2018). Its summaries are taken from Wikipedia, which is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
