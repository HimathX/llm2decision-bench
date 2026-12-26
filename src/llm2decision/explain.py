"""Plots and internals for the teaching notebook. Not used by experiments."""

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from transformers import AutoModelForCausalLM
from transformers.utils import logging

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # one fixed colour per move
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])

logging.set_verbosity_error()
logging.disable_progress_bar()

plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "text.color": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": AXIS,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.color": GRID, "legend.frameon": False,
})


class Inside:
    """One forward pass that keeps every intermediate result."""

    def __init__(self, scorer, path="models/LFM2.5-350M"):
        self.scorer = scorer
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.float32, attn_implementation="eager"
        ).eval()
        self.kinds = self.model.config.layer_types

    @torch.no_grad()
    def run(self, question, options):
        ids = self.scorer.prompt_ids(question, options)
        out = self.model(
            torch.tensor([ids]), output_hidden_states=True, output_attentions=True
        )
        letters = self.scorer.letter_ids[: len(options)]
        by_layer = []
        for depth, h in enumerate(out.hidden_states):
            h = h[0, -1]
            if depth < len(out.hidden_states) - 1:  # the last one is already normalised
                h = self.model.model.embedding_norm(h)
            by_layer.append(self.model.lm_head(h).softmax(-1)[letters].numpy())
        return {
            "ids": ids,
            "tokens": [self.scorer.tokenizer.decode([i]) for i in ids],
            "logits": out.logits[0, -1].numpy(),
            "letters": letters,
            "by_layer": np.array(by_layer),  # [layers + 1, options]
            # attention paid by the last token, averaged over heads: [layers, tokens]
            "attention": np.array([a[0, :, -1].mean(0).numpy() for a in out.attentions]),
        }


def bars(ax, names, values, colors=COLORS[0], fmt="{:.0%}", title="", xlabel=""):
    y = np.arange(len(names))
    ax.barh(y, values, height=0.55, color=colors)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for i, v in enumerate(values):
        ax.annotate(fmt.format(v), (max(v, 0), i), xytext=(5, 0), color=INK,
                    textcoords="offset points", va="center")
    ax.margins(x=0.18)
    ax.set(title=title, xlabel=xlabel)


def heatmap(ax, values, rows, cols, title="", vmax=1.0):
    ax.imshow(values, cmap=BLUES, vmin=0, vmax=vmax, aspect="auto")
    for (r, c), v in np.ndenumerate(values):
        ax.text(c, r, f"{v:.0%}", ha="center", va="center",
                color="white" if v > 0.45 * vmax else INK)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xticks(np.arange(1, len(cols)) - 0.5, minor=True)
    ax.set_yticks(np.arange(1, len(rows)) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(title)


def show_layers(run, names, kinds):
    probs = run["by_layer"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, name in enumerate(names):
        ax.plot(probs[:, i], color=COLORS[i], linewidth=2, marker="o", markersize=5, label=name)
    short = {"conv": "conv", "full_attention": "attn"}
    ax.set_xticks(range(len(probs)), ["input"] + [f"{i + 1}\n{short[k]}" for i, k in enumerate(kinds)])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set(title="Probability of each letter if the model had to answer after this layer",
           xlabel="layer", ylim=(-0.03, 1.05))
    ax.grid(axis="y")
    ax.legend(loc="upper left")
    plt.show()


def prompt_parts(run, n_options):
    """Name the part of the prompt that every token belongs to."""
    text, labels, starts = "".join(run["tokens"]), [], []
    marks = [("system rule", "<|startoftext|>"), ("question", "Question (move):")]
    marks += [(f"option {c}", f"\n{c}. ") for c in "abcdefghij"[:n_options]]
    marks += [("format rule", "Answer with the letter"), ("answer start", "<|im_start|>assistant")]
    pos = 0
    for name, mark in marks:
        pos = text.index(mark, pos)
        starts.append((pos + (mark[0] == "\n"), name))
    at = 0
    for token in run["tokens"]:
        labels.append([name for start, name in starts if start <= max(at, 0)][-1])
        at += len(token)
    return labels, [name for _, name in starts]


def show_attention(run, n_options, kinds):
    labels, names = prompt_parts(run, n_options)
    labels = np.array(labels)
    share = np.array([[row[labels == n].sum() for n in names] for row in run["attention"]])
    rows = [f"layer {i + 1}" for i, k in enumerate(kinds) if k == "full_attention"]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    cols = [f"{n.replace(' ', chr(10), 1)}\n({(labels == n).sum()} tok)" for n in names]
    heatmap(ax, share, rows, cols, "Where the last token looks (each row adds up to 100%)", share.max())
    plt.show()


def show_sweep(xs, probs, names, xlabel, title):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for i, name in enumerate(names):
        ax.plot(range(len(xs)), probs[:, i], color=COLORS[i], linewidth=2, marker="o",
                markersize=6, label=name)
    ax.set_xticks(range(len(xs)), xs)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set(title=title, xlabel=xlabel, ylim=(-0.03, 1.05))
    ax.grid(axis="y")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.show()
