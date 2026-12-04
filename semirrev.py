"""
semirrev.py — semantic irreversibility spectrum of a text under a Hugging Face causal LM.

    sigma_L(y) = (1/B) * [ -ln P(R_L y | h)  -  ( -ln P(y | h) ) ]      (nats per byte)

  y    : a text with a semantic tree (from the LLM chunker of the paper)
  R_L  : frontier reversal at level L: reverse the order of the level-L blocks,
         keep every block's interior intact (R_0 = identity)
  h    : shared prefix, "The following is a text:\n\n"
  B    : UTF-8 byte length of the forward text

Tree format (as stored in the paper's repository):
    {"original_text": str,
     "tokens": [str, ...],              # chunker tokens, each carries its own whitespace
     "span_tree": {"start": i, "end": j, "children": [...]}}   # token index spans

Scoring follows the paper's Pythia protocol: prefix + text is tokenized in one
pass, only tokens that start inside the text are scored, and texts longer than
the model's context are scored in overlapping windows (stride 512).
"""

import json
from typing import Dict, List, Optional, Sequence, Tuple

Span = Tuple[int, int]

PREFIX = "The following is a text:\n\n"


# ─────────────────────────────────────────────────────────────────────────────
# Trees and frontier reversal
# ─────────────────────────────────────────────────────────────────────────────

def load_tree(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def max_depth(node: dict, d: int = 0) -> int:
    ch = node.get("children") or []
    return d if not ch else max(max_depth(c, d + 1) for c in ch)


def frontier(node: dict, L: int, d: int = 0) -> List[Span]:
    """Level-L frontier in forward order: nodes at depth L, plus leaves that ended earlier."""
    ch = node.get("children") or []
    if d == L or not ch:
        return [(node["start"], node["end"])]
    return [s for c in ch for s in frontier(c, L, d + 1)]


def reversed_spans(node: dict, L: int) -> List[Span]:
    """R_L: the level-L blocks in reverse order (interiors untouched)."""
    return frontier(node, L)[::-1]


def assemble(tokens: Sequence[str], spans: Sequence[Span]) -> str:
    """Concatenate blocks. Tokens carry their own whitespace, so blocks are joined
    directly; the new first block loses any leading whitespace (as in the paper)."""
    out = []
    for i, (a, b) in enumerate(spans):
        s = "".join(tokens[a:b])
        out.append(s.lstrip() if i == 0 else s)
    return "".join(out)


def level_text(tree: dict, L: int) -> str:
    """The text R_L y (L = 0 gives the original text)."""
    return assemble(tree["tokens"], reversed_spans(tree["span_tree"], L))


def block_bytes(tree: dict, L: int) -> List[int]:
    toks = tree["tokens"]
    return [len("".join(toks[a:b]).encode("utf-8")) for a, b in frontier(tree["span_tree"], L)]


def _wrap(s: str, line: int) -> str:
    import textwrap
    return "\n".join(textwrap.fill(p, line) if p.strip() else "" for p in s.split("\n"))


def show_level(tree: dict, L: int, width: int = 900, line: int = 100) -> None:
    """Print the level-L blocks separated by ' ‖ ' and the start of R_L y,
    wrapped to `line` characters."""
    toks = tree["tokens"]
    blocks = ["".join(toks[a:b]).strip() for a, b in frontier(tree["span_tree"], L)]
    sizes = block_bytes(tree, L)
    print(f"── L = {L}:  {len(blocks)} blocks, mean {sum(sizes) / len(sizes):.0f} bytes")
    s = " ‖ ".join(blocks)
    print(_wrap(s[:width] + (" …" if len(s) > width else ""), line))
    r = level_text(tree, L)
    print("\n" + _wrap("R_L y  →  " + r[:width // 2] + (" …" if len(r) > width // 2 else ""), line) + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Scoring with a Hugging Face causal LM
# ─────────────────────────────────────────────────────────────────────────────

class Scorer:
    """Total surprisal -ln P(text | prefix) in nats under a causal LM."""

    def __init__(self, model_name: str = "EleutherAI/pythia-1.4b-deduped",
                 revision: Optional[str] = None, device: Optional[str] = None,
                 dtype=None, context: Optional[int] = None, stride: int = 512,
                 cache_dir: Optional[str] = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name, revision=revision, use_fast=True,
                                                 cache_dir=cache_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, revision=revision, torch_dtype=dtype or torch.float32, cache_dir=cache_dir,
        ).to(self.device).eval()
        self.name = model_name.split("/")[-1] + (f"@{revision}" if revision else "")
        n_ctx = getattr(self.model.config, "max_position_embeddings", 2048)
        self.context = context or min(n_ctx, 2048)
        self.stride = stride

    def surprisal(self, text: str, prefix: str = PREFIX) -> float:
        torch = self.torch
        enc = self.tok(prefix + text, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        # targets: tokens that start inside the text (never position 0, which has no predictor)
        targets = [i for i in range(1, len(ids)) if offs[i][0] >= len(prefix)]
        n, C = len(ids), self.context
        if n <= C:
            windows = [(0, n, targets[0], n)]
        else:
            windows, t = [(0, C, targets[0], C)], C
            while t < n:
                e = min(n, t + self.stride)
                windows.append((max(0, e - C), e, t, e))
                t = e
        ids_t = torch.tensor(ids)
        total = 0.0
        with torch.inference_mode():
            for ws, we, ts, te in windows:
                x = ids_t[ws:we].unsqueeze(0).to(self.device)
                logits = self.model(x).logits[0].float()
                loc = torch.arange(ts - ws, te - ws, device=self.device)
                lp = torch.log_softmax(logits[loc - 1], dim=-1)
                total += float(lp.gather(-1, x[0, loc].unsqueeze(-1)).sum())
        return -total


def spectrum(tree: dict, scorer: Scorer, prefix: str = PREFIX, verbose: bool = True) -> List[Dict]:
    """sigma_L for L = 0 .. depth. One dict per level:
    L, n_blocks, mean_block_bytes, surprisal, sigma (nats/byte)."""
    B = len(level_text(tree, 0).encode("utf-8"))
    rows = []
    for L in range(max_depth(tree["span_tree"]) + 1):
        s = scorer.surprisal(level_text(tree, L), prefix)
        sizes = block_bytes(tree, L)
        rows.append(dict(L=L, n_blocks=len(sizes), mean_block_bytes=sum(sizes) / len(sizes),
                         surprisal=s, sigma=(s - rows[0]["surprisal"]) / B if rows else 0.0))
        if verbose:
            r = rows[-1]
            print(f"L={L:>2}  blocks={r['n_blocks']:>5}  mean size={r['mean_block_bytes']:>7.1f} B"
                  f"   sigma_L={r['sigma']:.4f} nats/byte")
    return rows


def fit_power_law(rows: List[Dict], lo: float = 10, hi: float = 1000) -> Tuple[float, float]:
    """Least squares of log10 sigma on log10 block size over lo..hi bytes (as in Fig. 1a).
    Returns (slope, intercept)."""
    import numpy as np
    pts = [(r["mean_block_bytes"], r["sigma"]) for r in rows
           if r["L"] > 0 and lo <= r["mean_block_bytes"] <= hi and r["sigma"] > 0]
    x, y = np.log10([p[0] for p in pts]), np.log10([p[1] for p in pts])
    slope, icpt = np.polyfit(x, y, 1)
    return float(slope), float(icpt)


def plot_spectrum(curves: Dict[str, List[Dict]], fit: Optional[str] = None, ax=None,
                  reference: Optional[List[Dict]] = None, title: str = "",
                  colors: Optional[list] = None):
    """Log-log sigma_L vs mean block size. `curves` = {label: rows}; `fit` names the
    curve to fit a power law to; `reference` = rows with mean_block_bytes and sigma."""
    import matplotlib.pyplot as plt
    import numpy as np
    if ax is None:
        _, ax = plt.subplots(figsize=(5.6, 4.2))
    if reference:
        ax.plot([r["mean_block_bytes"] for r in reference], [r["sigma"] for r in reference],
                color="0.7", lw=5, alpha=.6, zorder=0, label="paper: narrative corpus mean (99 texts)")
    for i, (label, rows) in enumerate(curves.items()):
        rr = [r for r in rows if r["L"] > 0 and r["sigma"] > 0]     # log axis: sigma <= 0 not drawn
        ax.plot([r["mean_block_bytes"] for r in rr], [r["sigma"] for r in rr], "o-",
                ms=5, lw=1.2, label=label, zorder=3, color=colors[i] if colors else None)
    if fit:
        m, c = fit_power_law(curves[fit])
        xf = np.geomspace(10, 1000, 50)
        ax.plot(xf, 10 ** c * xf ** m, "k--", lw=1, zorder=4,
                label=rf"fit over 10–1000 B: $\propto$ size$^{{{m:.2f}}}$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("chunk size (bytes)")
    ax.set_ylabel(r"irreversibility $\sigma_L$ (nats/byte)")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=.25, which="both")
    return ax


# ─────────────────────────────────────────────────────────────────────────────
# Acquisition during pre-training (Fig. 1b)
# ─────────────────────────────────────────────────────────────────────────────

def percent_of_final(by_step: Dict[int, List[Dict]]) -> Dict[int, Dict[int, float]]:
    """{step: spectrum rows} -> {level: {step: 100 * sigma_L(step) / sigma_L(final step)}}.
    Each level is normalized by its own value at the last step; no baseline is subtracted."""
    steps = sorted(by_step)
    final = {r["L"]: r["sigma"] for r in by_step[steps[-1]]}
    return {L: {s: 100 * by_step[s][L]["sigma"] / final[L] for s in steps}
            for L in sorted(final) if L > 0}


def tau50(series: Dict[int, float]) -> Optional[float]:
    """Acquisition time: the first upward crossing of 50% of final, interpolated linearly in
    log10(step) between the two checkpoints around it (as in the paper). None if the crossing
    falls before the first nonzero step."""
    import math
    steps = sorted(series)
    j = next((i for i, s in enumerate(steps) if series[s] >= 50), None)
    if j is None:
        return None
    if j == 0 or steps[j - 1] <= 0:
        return None
    lo, hi = steps[j - 1], steps[j]
    f = (50 - series[lo]) / (series[hi] - series[lo])
    return 10 ** (math.log10(lo) + f * (math.log10(hi) - math.log10(lo)))


def plot_acquisition(curves: Dict[int, Dict[int, float]], sizes: Dict[int, float], ax=None,
                     title: str = "", colorbar: bool = True, levels: Optional[Sequence[int]] = None):
    """Fig. 1b: % of final irreversibility against training step, one line per tree level,
    coloured by mean chunk size, with each level's tau50 marked on the 50% line.
    `curves` = {level: {step: percent}}; `sizes` = {level: mean chunk bytes};
    `levels` = which levels to draw (default: all)."""
    import matplotlib
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import ListedColormap, LogNorm
    if ax is None:
        _, ax = plt.subplots(figsize=(5.6, 4.2))
    if levels is not None:
        curves = {L: curves[L] for L in levels}
    norm = LogNorm(1, 2000)
    cmap = ListedColormap(matplotlib.colormaps["magma"](np.linspace(.08, .88, 256)))
    for L, ser in curves.items():
        st = sorted(ser)
        ax.plot([max(1, s) for s in st], [ser[s] for s in st], color=cmap(norm(sizes[L])), lw=1.6,
                label=f"L = {L}: {sizes[L]:,.0f} B" if sizes[L] >= 10 else f"L = {L}: {sizes[L]:.1f} B")
    ax.axhline(50, color="0.45", ls="--", lw=.8, zorder=0)
    taus = sorted(((tau50(ser), L) for L, ser in curves.items() if tau50(ser)), key=lambda t: sizes[t[1]])
    ax.plot([t for t, _ in taus], [50] * len(taus), color="0.25", lw=.8, zorder=4)
    ax.scatter([t for t, _ in taus], [50] * len(taus), s=30, marker=">", zorder=5,
               c=[cmap(norm(sizes[L])) for _, L in taus], edgecolors="black", linewidths=.5)
    ys = [v for ser in curves.values() for s, v in ser.items() if s >= 6]
    ax.set_xscale("log"); ax.set_xlim(6, 2e5)
    ax.set_ylim(min(-10, min(ys) - 5), max(115, max(ys) + 8))
    ax.set_xlabel("training step")
    ax.set_ylabel(r"irreversibility $\sigma_L$ (% of final)")
    ax.set_title(title)
    ax.grid(alpha=.25)
    ax.legend(frameon=False, fontsize=8, loc="upper left", title="level: chunk size", title_fontsize=8)
    if colorbar:
        cb = ax.figure.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=.02)
        cb.set_label("chunk size (bytes)")
    return ax
