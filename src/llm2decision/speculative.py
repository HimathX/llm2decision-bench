"""Speculative decoding for answers whose format is already known.

A template is a list with one entry per answer token:
  an int           a fixed token, the only one the grammar allows here
  a list of ints   a decision, the model picks one of these tokens

The draft is the template with a guess in every decision. The model checks the
whole draft in one pass. At the first wrong guess it writes its own choice, and
the rest is checked again in the next pass.
"""

import mlx.core as mx
from mlx_lm.models.cache import KVCache


def make_template(scorer, fields, k):
    """Template for {"field":"<letter>",...} plus the end token."""
    encode = lambda s: scorer.tokenizer.encode(s, add_special_tokens=False)
    template = []
    for i, field in enumerate(fields):
        template += encode(('{"' if i == 0 else '","') + field + '":"')
        template.append(scorer.letter_ids[:k])
    return template + encode('"}') + [scorer.tokenizer.eos_token_id]


def read_prompt(model, ids):
    """Read all but the last prompt token. Returns a cache that decoding starts from."""
    cache = model.make_cache()
    model.model(mx.array([ids[:-1]]), cache)
    mx.eval([c.state for c in cache])
    return cache


def _copy(cache, model):
    """Independent cache with the same contents.

    Attention caches can be shortened after a wrong guess. The convolution
    cache cannot: it holds only the last two inputs. So every pass starts
    again from the end of the prompt.
    """
    new = model.make_cache()
    for a, b in zip(new, cache):
        if isinstance(b, KVCache):
            a.keys, a.values, a.offset = mx.array(b.keys), mx.array(b.values), b.offset
        else:
            a[0] = b[0]
    return new


def _choose(logits, allowed):
    """Most likely allowed token (greedy)."""
    return allowed[int(mx.argmax(logits[mx.array(allowed)]))]


def decode_normal(model, last_id, prompt_cache, template):
    """One token per pass. The grammar limits what each pass may write."""
    cache, token, answer, trace = _copy(prompt_cache, model), last_id, [], []
    for entry in template:
        logits = model(mx.array([[token]]), cache)[0, -1]
        token = _choose(logits, entry if isinstance(entry, list) else [entry])
        answer.append(token)
        trace.append({"checked": len(answer), "wrong": None})
    return answer, trace


def decode_speculative(model, last_id, prompt_cache, template, guess):
    """Check the whole draft at once and redo the rest after a wrong guess."""
    answer = [guess if isinstance(e, list) else e for e in template]
    decisions = [i for i, e in enumerate(template) if isinstance(e, list)]
    trace, done = [], 0
    while done < len(template):
        cache = _copy(prompt_cache, model)
        logits = model(mx.array([[last_id] + answer[:-1]]), cache)[0]
        wrong = None
        for i in (d for d in decisions if d >= done):
            choice = _choose(logits[i], template[i])
            if choice != answer[i]:
                answer[i], wrong = choice, i
                break
        else:
            mx.eval(logits)
        done = len(template) if wrong is None else wrong + 1
        trace.append({"checked": done, "wrong": wrong})
    return answer, trace
