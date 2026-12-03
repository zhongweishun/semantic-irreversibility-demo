# Semantic irreversibility: the power-law spectrum on one text

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zhongweishun/semantic-irreversibility-demo/blob/main/demo.ipynb)

<img src="figures/spectrum_pythia14b.png" width="420" align="right">

This is a minimal companion to *Seeing the arrow of time in natural language* by Junang Li and Weishun Zhong. It recomputes the power-law irreversibility spectrum (Fig. 1a) for one narrative text and its LLM-built semantic tree, using a Hugging Face language model.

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
| `demo.ipynb` | Colab notebook in five parts: (1) the tree and its block reversals, (2) load a model, (3) the spectrum and power-law fit, checked against the paper's numbers, (4) the same tree under Pythia-410M at four pre-training checkpoints, (5) acquisition curves and acquisition times $\tau_{50}$ across ten Pythia-1.4B checkpoints (Fig. 1b) |
| `semirrev.py` | about 200 lines: frontier reversal on span trees, a Hugging Face scorer that follows the paper's Pythia protocol, the fit and the plot |
| `data/narr_17.json` | one narrative (NarrativeQA plot summary, 4,850 bytes) with its 12-level token tree from the paper's LLM chunker (DeepSeek-V4-Flash, K = 4) |
| `data/narr_17_paper_scores.csv` | the paper's Pythia-1.4B total surprisals for this tree at every level |
| `data/paper_narrative_mean.csv` | the paper's narrative-corpus mean spectrum (99 texts), drawn as the reference curve |
| `data/narr_17_paper_checkpoint_scores.csv` | the paper's Pythia-1.4B total surprisals for this tree at ten pre-training checkpoints |
| `data/paper_narrative_acquisition.csv` | the paper's narrative-corpus acquisition curves (median over 99 texts), shown beside this text's |
| `make_notebook.py` | regenerates `demo.ipynb` from `semirrev.py` and `data/` |

## Reproduction check
With `EleutherAI/pythia-1.4b-deduped` in float32 on an H200, every $\sigma_L$ matches the paper's stored value to within $3\times10^{-6}$ nats/byte. The fitted exponent is −0.80.

## During pre-training
<img src="figures/spectrum_checkpoints.png" width="420" align="right">

The notebook's last section scores the same tree with Pythia-410M at four checkpoints. The spectrum rises with training, and small chunks acquire their arrow first. At step 128, reversed words and phrases are already penalized, but σ for the largest chunks is still at or below zero. The table gives σ_L in nats/byte:

| chunk size | step 128 | step 512 | step 2,000 | step 143,000 |
|---|---|---|---|---|
| 1,212 B | −0.002 | 0.002 | 0.009 | 0.016 |
| 124 B | 0.004 | 0.016 | 0.050 | 0.065 |
| 47 B | 0.028 | 0.069 | 0.126 | 0.177 |
| 10 B | 0.091 | 0.259 | 0.450 | 0.561 |
| 5 B | 0.180 | 0.553 | 0.719 | 0.817 |

<br clear="right">

## Acquisition curves (Fig. 1b)
<img src="figures/acquisition_pythia14b.png" width="100%">

Section 5 follows the paper's Fig. 1b. It scores the tree with Pythia-1.4B at ten checkpoints (steps 0, 2, 8, 32, 128, 512, 2,000, 8,000, 32,000 and 143,000). Each level's $\sigma_L$ is divided by its own final value, which turns every level into an S-shaped curve. The acquisition time $\tau_{50}$ is the first step at which a level reaches 50% of its final value, interpolated linearly in log(step) between neighbouring checkpoints. The left panel shows this text and the right panel the paper's narrative corpus. In both, smaller chunks reach 50% earlier. The one exception is the two largest corpus levels, which swap order. For this text, $\tau_{50}$ falls at every level as chunks get smaller:

| level | chunk size | $\tau_{50}$, this text | $\tau_{50}$, paper corpus |
|---|---|---|---|
| 1 | 1,212 B | 5,058 | 2,623 |
| 2 | 323 B | 1,820 | 2,925 |
| 3 | 124 B | 1,450 | 1,476 |
| 4 | 47 B | 796 | 832 |
| 6 | 10 B | 525 | 404 |
| 8 | 5.3 B | 279 | 211 |
| 12 | 4.6 B (single tokens) | 230 | 181 |

The notebook checks every value against the paper's stored checkpoint scores for this tree. On Apollo (H200, float32), the largest difference over 10 checkpoints and 12 levels was $3\times10^{-6}$ nats/byte. The ten checkpoints total 29 GB. On Colab, the notebook deletes each one after scoring it.

## Data source
The example text is a plot summary from [NarrativeQA](https://github.com/google-deepmind/narrativeqa) (Kočiský et al., 2018). Its summaries are taken from Wikipedia, which is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
