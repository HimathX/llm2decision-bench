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


def show_passes(tokens, methods):
    """One row per pass through the model, one column per answer token.

    methods maps a title to a (trace, decision positions) pair.
    """
    look = {
        "fixed by the grammar": ("#e7e7e7", INK), "decision, accepted": (COLORS[0], "white"),
        "wrong guess, corrected": (COLORS[1], INK), "thrown away": ("#ffffff", "#9c9c9c"),
    }
    sizes = [len(trace) for trace, _ in methods.values()]
    fig, axes = plt.subplots(len(methods), 1, figsize=(9, 0.42 * sum(sizes) + 1.0 * len(methods)),
                             gridspec_kw={"height_ratios": sizes}, squeeze=False)
    for ax, (title, (trace, decisions)) in zip(axes[:, 0], methods.items()):
        done, one_by_one = 0, len(trace) == len(tokens)
        for row, step in enumerate(trace):
            last = step["checked"] if one_by_one else len(tokens)
            for col in range(done, last):
                kind = "decision, accepted" if col in decisions else "fixed by the grammar"
                if col == step["wrong"]:
                    kind = "wrong guess, corrected"
                elif col >= step["checked"]:
                    kind = "thrown away"
                face, ink = look[kind]
                ax.add_patch(plt.Rectangle((col + 0.04, row + 0.08), 0.92, 0.84, facecolor=face,
                                           edgecolor=AXIS if kind == "thrown away" else face,
                                           linestyle="--" if kind == "thrown away" else "-"))
                ax.text(col + 0.5, row + 0.5, tokens[col], ha="center", va="center", color=ink, fontsize=9)
            done = step["checked"]
        ax.set(xlim=(0, len(tokens)), ylim=(len(trace), 0), title=title, xticks=[])
        ax.set_yticks(np.arange(len(trace)) + 0.5, [f"pass {i + 1}" for i in range(len(trace))])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    keys = [plt.Rectangle((0, 0), 1, 1, facecolor=f, edgecolor=AXIS) for f, _ in look.values()]
    fig.legend(keys, look, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    plt.tight_layout()
    plt.show()


def show_times(names, prompt_ms, answer_ms):
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(names) + 1.2))
    y = np.arange(len(names))
    ax.barh(y, [prompt_ms] * len(names), height=0.55, color=AXIS, label="reading the prompt (same for all)")
    ax.barh(y, answer_ms, left=prompt_ms, height=0.55, color=COLORS[0], edgecolor="white",
            linewidth=2, label="writing the answer")
    for i, ms in enumerate(answer_ms):
        ax.annotate(f"{prompt_ms + ms:.0f} ms  (answer {ms:.0f})", (prompt_ms + ms, i), xytext=(6, 0),
                    textcoords="offset points", va="center")
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.margins(x=0.25)
    ax.set_title("Median time for one decision on this Mac")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 0), ncol=2)
    plt.show()


def show_growth(counts, series):
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    for color, (name, ms) in zip(COLORS, series.items()):
        ax.plot(counts, ms, color=color, linewidth=2, marker="o", markersize=6, label=name)
        ax.annotate(f"{ms[-1]:.0f} ms", (counts[-1], ms[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center")
    ax.set_xticks(counts)
    ax.set(title="Total time, including reading the prompt (ms)", xlabel="decisions in one answer", ylim=(0, None))
    ax.grid(axis="y")
    ax.legend(loc="upper left")
    plt.show()
