"""Read a probability for every option from one forward pass of a frozen LLM."""

import json

import mlx.core as mx
import numpy as np
from mlx_lm import load

LETTERS = "abcdefghij"
SYSTEM = (
    "Respond with a single JSON object in the requested format. "
    "Don't include an explanation."
)
ANSWER_PREFIX = '{"move":"'


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def rotations(k):
    """Row r lists which option sits at each letter after rotating left by r."""
    return [[(i + r) % k for i in range(k)] for r in range(k)]


def align(letter_probs, orders):
    """Convert probabilities per letter into probabilities per option."""
    out = np.empty_like(letter_probs)
    for row, order in enumerate(orders):
        out[row, order] = letter_probs[row]
    return out


class Scorer:
    def __init__(self, path="models/LFM2.5-350M"):
        self.model, self.tokenizer = load(path)
        # The bf16 weights shift probabilities by up to 0.08; float32 by about 0.01.
        self.model.set_dtype(mx.float32)
        # MLX is lazy. Convert the weights now, or first use in another thread fails.
        mx.eval(self.model.parameters())
        encode = self.tokenizer.encode
        self.letter_ids = [encode(c, add_special_tokens=False) for c in LETTERS]
        if any(len(ids) != 1 for ids in self.letter_ids):
            raise ValueError("every option letter must be a single token")
        self.letter_ids = [ids[0] for ids in self.letter_ids]

    def prompt_ids(self, question, options):
        """Token ids up to the point where the model must write its letter."""
        if not 2 <= len(options) <= len(LETTERS):
            raise ValueError(f"need 2 to {len(LETTERS)} options")
        lines = [f"{LETTERS[i]}. {text}" for i, text in enumerate(options)]
        schema = {
            "type": "object",
            "properties": {
                "move": {"type": "string", "enum": list(LETTERS[: len(options)])}
            },
            "required": ["move"],
            "additionalProperties": False,
        }
        user = "\n".join(
            [f"Question (move): {question}", "Options:", *lines]
            + ["Answer with the letter of the single best option.", json.dumps(schema)]
        )
        text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return self.tokenizer.encode(text + ANSWER_PREFIX, add_special_tokens=False)

    def next_logits(self, prompts):
        """Full next-token logits for each prompt, in one batch.

        Padding goes on the right. Every layer is causal, so padding cannot
        affect the last real token. Left padding would leak into the
        convolution layers.
        """
        lengths = mx.array([len(p) for p in prompts])
        width = max(len(p) for p in prompts)
        batch = mx.array([p + [0] * (width - len(p)) for p in prompts])
        hidden = self.model.model(batch)
        last = hidden[mx.arange(len(prompts)), lengths - 1]
        logits = self.model.model.embed_tokens.as_linear(last).astype(mx.float32)
        return np.array(logits)

    def letter_logits(self, question, options, orders):
        """Logits with shape [len(orders), K], indexed by letter."""
        prompts = [self.prompt_ids(question, [options[i] for i in o]) for o in orders]
        return self.next_logits(prompts)[:, self.letter_ids[: len(options)]]

    def score(self, question, options, debias=False):
        """One probability per option. Debiasing averages all K rotations."""
        orders = rotations(len(options)) if debias else [list(range(len(options)))]
        probs = softmax(self.letter_logits(question, options, orders))
        return align(probs, orders).mean(axis=0)
