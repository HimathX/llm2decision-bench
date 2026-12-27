import mlx.core as mx
import pytest

from llm2decision.scorer import ANSWER_PREFIX, Scorer
from llm2decision.speculative import (
    decode_normal,
    decode_speculative,
    make_template,
    read_prompt,
)

THINGS = ["goomba", "pit", "pipe", "coin", "koopa", "wall"]
OPTIONS = ["run right", "short hop", "long jump", "walk left"]


@pytest.fixture(scope="module")
def scorer():
    return Scorer()


def setup(scorer, question, fields):
    ids = scorer.prompt_ids(question, OPTIONS)
    ids = ids[: -len(scorer.tokenizer.encode(ANSWER_PREFIX, add_special_tokens=False))]
    return ids[-1], read_prompt(scorer.model, ids), make_template(scorer, fields, 4)


def test_one_decision_same_answer_for_every_guess(scorer):
    for thing in THINGS:
        q = f"A {thing} is ahead of Mario. What should Mario do next?"
        last, cache, template = setup(scorer, q, ["move"])
        normal, trace = decode_normal(scorer.model, last, cache, template)
        assert len(trace) == len(template)
        assert scorer.tokenizer.decode(normal).startswith(ANSWER_PREFIX)
        letter = next(t for t, e in zip(normal, template) if isinstance(e, list))
        assert scorer.letter_ids.index(letter) == scorer.score(q, OPTIONS).argmax()
        for guess in scorer.letter_ids[:4]:
            fast, trace = decode_speculative(scorer.model, last, cache, template, guess)
            assert fast == normal
            assert len(trace) == (1 if guess == letter else 2)


def test_many_decisions_same_answer(scorer):
    fields = [f"m{i}" for i in range(6)]
    q = " ".join(f"{f}: a {t} is ahead." for f, t in zip(fields, THINGS))
    last, cache, template = setup(scorer, q + " Choose a move for each.", fields)
    normal, _ = decode_normal(scorer.model, last, cache, template)
    for guess in scorer.letter_ids[:4]:
        fast, trace = decode_speculative(scorer.model, last, cache, template, guess)
        assert fast == normal
        misses = sum(t != guess for t, e in zip(normal, template) if isinstance(e, list))
        assert len(trace) in (misses, misses + 1)
