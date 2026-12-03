"""Build demo.ipynb from semirrev.py and data/.  Run:  python make_notebook.py

The library code and the example data are embedded in the notebook, so it runs
on Colab (or anywhere) without cloning the repository."""
import base64
import gzip
import json
from pathlib import Path

HERE = Path(__file__).parent
LIB = (HERE / "semirrev.py").read_text(encoding="utf-8")
DATA = {p.name: base64.b64encode(gzip.compress(p.read_bytes(), mtime=0)).decode()
        for p in sorted((HERE / "data").iterdir()) if p.is_file()}

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s, hide=False):
    cells.append({"cell_type": "code", "metadata": {"cellView": "form"} if hide else {},
                  "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# The power-law irreversibility spectrum, on one text

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zhongweishun/semantic-irreversibility-demo/blob/main/demo.ipynb)

Companion to *Seeing the arrow of time in natural language* (Junang Li and Weishun Zhong). Code: [github.com/zhongweishun/semantic-irreversibility-demo](https://github.com/zhongweishun/semantic-irreversibility-demo).

The text in this notebook is a narrative from the paper's corpus. It comes with a **semantic tree**: an LLM recursively cut the text into at most $K=4$ coherent chunks, then cut each chunk again, down to single tokens. Level $L$ of the tree splits the text into blocks. The frontier reversal $R_L$ puts those blocks in reverse order and leaves each block's inside intact. The **semantic irreversibility** at that level is

$$\sigma_L(y) \;=\; \frac{1}{B(y)}\,\log\frac{P_\theta(y\mid h)}{P_\theta(R_L\,y\mid h)}\qquad\text{(nats per byte)}$$

Here $P_\theta$ is a language model, $h$ = *"The following is a text:"*, and $B$ is the text's length in bytes.

Plotting $\sigma_L$ against the mean chunk size at each level gives a power law: $\sigma \propto \text{size}^{-0.8}$ between about 10 and 1000 bytes. This is Fig. 1a of the paper. The notebook recomputes it from scratch with Pythia-1.4B.

**Run:** *Runtime → Run all*. On the free T4 GPU, sections 1–3 take a few minutes, mostly downloading the 1.4B model.
""")

code("#@title Library code (same as `semirrev.py`; double-click to view)\n" + LIB + "\nprint('library ready')",
     hide=True)

code("#@title Example data: one narrative semantic tree + the paper's numbers\n"
     "import base64, gzip, os\n"
     f"_DATA = {json.dumps(DATA, indent=0)}\n"
     "os.makedirs('data', exist_ok=True)\n"
     "for _name, _b64 in _DATA.items():\n"
     "    with open(os.path.join('data', _name), 'wb') as _fh:\n"
     "        _fh.write(gzip.decompress(base64.b64decode(_b64)))\n"
     "print('wrote', ', '.join(sorted(_DATA)), 'to data/')", hide=True)

md(r"""
## 1. The text and its tree
The text is a ~4,800-byte plot summary from NarrativeQA. Its tree is 12 levels deep. Level 1 has a few large blocks. Each deeper level splits them further, until level 12 is single tokens. Below is what the blocks and the reversed text look like at a few levels.
""")

code(r"""
tree = load_tree("data/narr_17.json")
D = max_depth(tree["span_tree"])
print(f"{len(tree['original_text'].encode())} bytes, {len(tree['tokens'])} chunker tokens, tree depth {D}\n")
assert level_text(tree, 0) == tree["original_text"]      # L = 0 reconstructs the text exactly
for L in (1, 2, 4):
    show_level(tree, L, width=700)
""")

code(r"""
#@markdown Look at any level (1 = largest blocks, 12 = single tokens):
LEVEL = 6  #@param {type:"slider", min:1, max:12, step:1}
show_level(tree, LEVEL, width=700)
""")

md(r"""
## 2. Load a model
The paper uses Pythia-1.4B (deduped, final checkpoint). It needs about 6 GB of memory, which fits on the free T4 GPU. Smaller models also work. Choose one from the list or type any Hugging Face causal LM.
""")

code(r"""
MODEL = "EleutherAI/pythia-1.4b-deduped"  #@param ["EleutherAI/pythia-1.4b-deduped", "EleutherAI/pythia-410m-deduped", "EleutherAI/pythia-160m-deduped", "EleutherAI/pythia-2.8b-deduped", "gpt2-medium"] {allow-input: true}
scorer = Scorer(MODEL)
print("loaded", scorer.name, "on", scorer.device, "| context", scorer.context)
""")

md(r"""
## 3. The spectrum
We score the original text and its reversal at each of the 12 levels. That takes 13 forward passes.
""")

code(r"""
rows = spectrum(tree, scorer)
""")

code(r"""
import csv
ref = [dict(mean_block_bytes=float(r["pooled_mean_block_bytes"]), sigma=float(r["sigma_mean_nats_per_byte"]))
       for r in csv.DictReader(open("data/paper_narrative_mean.csv"))]
slope, _ = fit_power_law(rows)
print(f"power-law exponent over 10–1000 bytes: {slope:.2f}   (paper, Fig. 1a: about -0.8)")
plot_spectrum({f"this text, {scorer.name}": rows}, fit=f"this text, {scorer.name}", reference=ref,
              title="Irreversibility spectrum");
""")

md(r"""
Reversing large blocks costs little, and reversing small blocks costs a lot. In between, $\sigma_L$ follows a straight line on log–log axes. At the token end it saturates around 0.8 nats/byte: once the blocks are single tokens, nothing finer remains to reverse. The grey band is the paper's mean over all 99 narrative texts. This one text follows it closely.

**Check against the paper.** If you picked Pythia-1.4B, the numbers below should match the paper's stored scores for this tree to about $10^{-4}$. GPU arithmetic causes tiny differences.
""")

code(r"""
paper = {int(r["level"]): float(r["total_surprisal_nats"]) for r in csv.DictReader(open("data/narr_17_paper_scores.csv"))}
B = len(tree["original_text"].encode())
print(" L   sigma (this run)   sigma (paper)    diff")
for r in rows[1:]:
    p = (paper[r["L"]] - paper[0]) / B
    print(f"{r['L']:>2}   {r['sigma']:>14.5f}   {p:>13.5f}   {r['sigma'] - p:+.1e}")
if "pythia-1.4b-deduped" not in MODEL:
    print("\n(the paper's numbers are for pythia-1.4b-deduped; other models will differ)")
""")

md(r"""
## 4. Watching the arrow appear during pre-training
Pythia publishes checkpoints from throughout pre-training. Here we score the same tree with **Pythia-410M** at four of them: steps 128, 512, 2,000 and 143,000 (the final model). The whole spectrum rises with training, and the model picks up the arrow of small chunks first. At step 128 it already penalizes reversed words and phrases. Its σ for the largest chunks is still zero or negative, so those points are missing from the log-scale plot. At step 512, the largest chunks sit just above zero (0.0004–0.002), which is why that curve dips. Order between paragraph-sized chunks emerges only later.

This downloads three ~0.9 GB checkpoints and takes a few minutes.
""")

code(r"""
import gc, torch, matplotlib
CKPT_MODEL = "EleutherAI/pythia-410m-deduped"
STEPS = [128, 512, 2000, 143000]
ckpt = {}
for step in STEPS:
    sc = Scorer(CKPT_MODEL, revision=f"step{step}")
    ckpt[f"step {step:,}"] = spectrum(tree, sc, verbose=False)
    del sc; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

print("sigma_L (nats/byte) by chunk size")
print("chunk size (B) " + "".join(f"{k:>13}" for k in ckpt))
for L in range(1, D + 1):
    size = ckpt[f"step {STEPS[-1]:,}"][L]["mean_block_bytes"]
    print(f"{size:>14.1f} " + "".join(f"{v[L]['sigma']:>13.4f}" for v in ckpt.values()))

shades = [matplotlib.colormaps["viridis"](x) for x in (0.85, 0.6, 0.35, 0.05)]
plot_spectrum(ckpt, colors=shades, title=f"{CKPT_MODEL.split('/')[-1]} during pre-training");
""")

md(r"""
## 5. Acquisition curves (Fig. 1b)
The paper tracks each level separately through pre-training. It scores the tree with Pythia-1.4B at ten checkpoints, from step 0 to step 143,000, and divides each level's $\sigma_L$ by its own final value. Each level then traces an S-shaped curve from about 0% to 100%. The **acquisition time** $\tau_{50}$ is the step at which a level first reaches 50% of its final value, interpolated linearly in log(step) between the two checkpoints around it.

The plots show four levels: 1 (blocks of about 1,200 bytes), 3 (about 120 bytes), 6 (about 10 bytes) and 12 (single tokens). Small chunks reach 50% first, and large chunks last. This text follows the same order as the paper's 99-text corpus. One text is noisier than the corpus median, especially for the few largest chunks.

This downloads ten 2.9 GB checkpoints, one at a time, and deletes each after scoring. Expect 10–20 minutes on Colab. Choose `pythia-410m-deduped` for a faster run (about 0.9 GB per checkpoint); then the comparison with the paper's numbers no longer applies.
""")

code(r"""
import shutil, tempfile
ACQ_MODEL = "EleutherAI/pythia-1.4b-deduped"  #@param ["EleutherAI/pythia-1.4b-deduped", "EleutherAI/pythia-410m-deduped"]
ACQ_STEPS = [0, 2, 8, 32, 128, 512, 2000, 8000, 32000, 143000]
by_step = {}
for step in ACQ_STEPS:
    cache = tempfile.mkdtemp()
    sc = Scorer(ACQ_MODEL, revision=f"step{step}", cache_dir=cache)
    by_step[step] = spectrum(tree, sc, verbose=False)
    del sc; gc.collect(); shutil.rmtree(cache, ignore_errors=True)
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    print(f"step {step:>6,}: sigma_L at L = 1, 6, 12 = "
          + ", ".join(f"{by_step[step][L]['sigma']:.4f}" for L in (1, 6, 12)))
""")

code(r"""
import matplotlib.pyplot as plt
acq = percent_of_final(by_step)
sizes = {r["L"]: r["mean_block_bytes"] for r in by_step[ACQ_STEPS[-1]]}

# the paper's narrative-corpus curves (median over 99 texts, Pythia-1.4B)
paper_acq, paper_size = {}, {}
for r in csv.DictReader(open("data/paper_narrative_acquisition.csv")):
    L = int(r["level"])
    paper_acq.setdefault(L, {})[int(r["step"])] = float(r["percent_of_final"])
    paper_size[L] = float(r["pooled_mean_block_bytes"])

SHOW = [1, 3, 6, 12]     # levels to draw; any of 1..12
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
plot_acquisition(acq, sizes, ax=a1, title=f"this text, {ACQ_MODEL.split('/')[-1]}", colorbar=False, levels=SHOW)
plot_acquisition(paper_acq, paper_size, ax=a2, title="paper: narrative corpus (99 texts)", levels=SHOW)
plt.show()

print(" L   chunk size (B)   tau50, this text   tau50, paper corpus")
for L in SHOW:
    t, p = tau50(acq[L]), tau50(paper_acq[L])
    print(f"{L:>2}   {sizes[L]:>14.1f}   {t if t is None else round(t):>16}   {round(p):>19}")
""")

code(r"""
#@title Check against the paper's stored checkpoint scores for this tree
paper_ck = {}
for r in csv.DictReader(open("data/narr_17_paper_checkpoint_scores.csv")):
    paper_ck.setdefault(int(r["step"]), {})[int(r["level"])] = float(r["total_surprisal_nats"])
if "pythia-1.4b-deduped" in ACQ_MODEL:
    worst = max(abs(by_step[s][L]["sigma"] - (paper_ck[s][L] - paper_ck[s][0]) / B)
                for s in ACQ_STEPS for L in range(1, D + 1))
    print(f"largest |sigma difference| from the paper over 10 checkpoints x 12 levels: {worst:.1e} nats/byte")
else:
    print("(the paper's checkpoint scores are for pythia-1.4b-deduped)")
""")

md(r"""
## Notes
- **Trees.** The paper's trees come from an LLM chunker (DeepSeek-V4-Flash, $K=4$), applied recursively down to single tokens. Chunker tokens carry their own whitespace, so blocks are joined directly, and level 0 reproduces the original text exactly.
- **Scoring.** The prefix and the text are tokenized together, and only text tokens are scored. Texts longer than the model's context window are scored in overlapping windows, as in the paper.
- **Block size.** The x-axis is the mean UTF-8 byte length of the blocks at a level. The paper's corpus curve averages block sizes over all 99 texts.
- **One text vs. a corpus.** The paper averages over 99 narratives (and 12 corpora in total). A single long text already shows the power law. The exponent varies a little from text to text, roughly −0.7 to −0.9 for narratives.
""")

nb = {"cells": cells,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
(HERE / "demo.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"wrote demo.ipynb ({len(cells)} cells, {(HERE / 'demo.ipynb').stat().st_size // 1024} KB)")
