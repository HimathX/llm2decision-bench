import random

import mlx.core as mx
import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM

from llm2decision.scorer import Scorer, align, rotations, softmax

PATH = "models/LFM2.5-350M"
THINGS = ["apple", "hammer", "river", "violin", "tiger", "bicycle", "cloud", "sandwich"]
TRAITS = ["is alive", "can be eaten", "makes music", "is a tool", "is made of water"]


def cases(n=50):
    rng = random.Random(0)
    out = []
    for _ in range(n):
        question = f"Which one {rng.choice(TRAITS)}?" + " Think carefully." * rng.randint(0, 6)
        out.append((question, rng.sample(THINGS, rng.randint(2, 5))))
    return out


@pytest.fixture(scope="module")
def scorer():
    return Scorer(PATH)


@pytest.fixture(scope="module")
def prompts(scorer):
    return [scorer.prompt_ids(q, o) for q, o in cases()]


def test_align_undoes_rotation():
    # The model always prefers option 2, whichever letter it has.
    orders = rotations(4)
    letter_probs = np.array([[0.7 if i == 2 else 0.1 for i in o] for o in orders])
    np.testing.assert_allclose(align(letter_probs, orders), [[0.1, 0.1, 0.7, 0.1]] * 4)


def test_probabilities_are_valid(scorer):
    for debias in (False, True):
        p = scorer.score("Which one is alive?", ["hammer", "tiger", "cloud"], debias)
        assert p.shape == (3,) and (p >= 0).all() and p.sum() == pytest.approx(1)


def test_batching_does_not_change_probabilities(scorer, prompts):
    batched = scorer.next_logits(prompts)[:, scorer.letter_ids[:5]]
    single = np.concatenate([scorer.next_logits([p]) for p in prompts])
    single = single[:, scorer.letter_ids[:5]]
    diff = np.abs(softmax(batched) - softmax(single)).max()
    print(f"batched vs single: max probability difference {diff:.4f}")
    assert diff < 0.03


def test_matches_transformers(scorer, prompts):
    reference = AutoModelForCausalLM.from_pretrained(PATH, dtype=torch.float32).eval()
    ids = scorer.letter_ids[:5]
    ours = np.concatenate([scorer.next_logits([p]) for p in prompts])[:, ids]
    with torch.no_grad():
        theirs = np.stack(
            [reference(torch.tensor([p])).logits[0, -1, ids].numpy() for p in prompts]
        )
    a, b = softmax(ours), softmax(theirs)
    diff = np.abs(a - b).max()
    top2 = np.sort(b, axis=1)
    clear = top2[:, -1] - top2[:, -2] > 0.06  # rounding may flip near-ties
    same = a.argmax(1) == b.argmax(1)
    print(f"vs transformers: max diff {diff:.4f}, same top {same.sum()}/50, clear {clear.sum()}")
    assert diff < 0.03
    assert same[clear].all()

    # CPU arithmetic is more exact, so any real difference in the code shows here.
    gpu = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cpu = softmax(scorer.next_logits(prompts)[:, ids])
    finally:
        mx.set_default_device(gpu)
    print(f"batched CPU vs transformers: max diff {np.abs(cpu - b).max():.6f}")
    assert np.abs(cpu - b).max() < 0.001


def test_constrained_greedy_picks_same_letter(scorer):
    """Token-by-token decoding with a cache, allowing only option letters."""
    from mlx_lm.generate import generate_step

    agree = 0
    for question, options in cases(20):
        allowed = mx.array(scorer.letter_ids[: len(options)])

        def only_letters(_, logits):
            return mx.put_along_axis(
                mx.full(logits.shape, -mx.inf), allowed[None], logits[:, allowed], axis=-1
            )

        ids = mx.array(scorer.prompt_ids(question, options))
        token, _ = next(
            generate_step(ids, scorer.model, max_tokens=1, logits_processors=[only_letters])
        )
        p = np.sort(scorer.score(question, options))
        picked = scorer.letter_ids.index(int(token))
        match = picked == int(scorer.score(question, options).argmax())
        agree += match
        assert match or p[-1] - p[-2] < 0.06
    print(f"greedy agreement {agree}/20")
