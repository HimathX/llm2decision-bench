"""Play SnakeBench matches locally, with the game engine unchanged.

    PYTHONPATH=src python -m llm2decision.snake --a normal --b direct --seed 0

Each match is saved to results/snake/ and can be watched in viewer/index.html.
"""

import argparse
import contextlib
import io
import json
import random
import re
import sys
import threading
import time
import types
from pathlib import Path

import mlx.core as mx
import numpy as np

from llm2decision.scorer import ANSWER_PREFIX, align, rotations, softmax

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "games/snakebench/backend"
RESULTS = ROOT / "results/snake"

# Option order is fixed: a = UP, b = DOWN, c = LEFT, d = RIGHT.
MOVES = {"UP": (0, 1), "DOWN": (0, -1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
NAMES = list(MOVES)
OPTIONS = ["UP (y + 1)", "DOWN (y - 1)", "LEFT (x - 1)", "RIGHT (x + 1)"]
MAX_ANSWER_TOKENS = 24
BEFORE_LETTER = re.compile(r'\s*\{\s*"move"\s*:\s*"')


# ---------------------------------------------------------------- engine


def load_engine():
    """Import SnakeBench's main.py without its database and API packages.

    The stand-ins below satisfy its imports. Because the fake data_access has
    no insert_game, the engine itself turns database saving off.
    """
    if "main" in sys.modules and hasattr(sys.modules["main"], "SnakeGame"):
        return sys.modules["main"]

    def unavailable(*args, **kwargs):
        raise RuntimeError("database and API access are disabled in local matches")

    def fake(name, **attributes):
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        sys.modules[name] = module

    fake("dotenv", load_dotenv=lambda *args, **kwargs: False)
    fake("data_access", __path__=[])
    fake("data_access.api_queries", get_model_by_name=unavailable)
    fake("llm_providers", create_llm_provider=unavailable)
    sys.path.insert(0, str(BACKEND))
    with contextlib.redirect_stdout(io.StringIO()):
        import main as engine
    # The engine waits 0.3 s after every round. Skip that; the rules are unaffected.
    engine.time = types.SimpleNamespace(time=time.time, sleep=lambda seconds: None)
    return engine


# ---------------------------------------------------------------- prompt


def describe(state, me):
    """The board as text. Raw coordinates only: no hints about which moves are safe."""
    cells = lambda points: ", ".join(f"({x},{y})" for x, y in points) or "none"
    mine = state.snake_positions[me]
    other = next(body for sid, body in state.snake_positions.items() if sid != me)
    return (
        f"You control a snake on a {state.width}x{state.height} grid. "
        f"x goes from 0 (left) to {state.width - 1} (right). "
        f"y goes from 0 (bottom) to {state.height - 1} (top). "
        "Leaving the grid or hitting a snake body kills you. Eating an apple scores 1 point.\n"
        f"Your head: {cells(mine[:1])}\n"
        f"Your body: {cells(mine[1:])}\n"
        f"Enemy head: {cells(other[:1])}\n"
        f"Enemy body: {cells(other[1:])}\n"
        f"Apples: {cells(state.apples)}\n"
        "Which move is best?"
    )


# ---------------------------------------------------------------- players


class LocalPlayer:
    """Base class. Subclasses return (move, details) from decide()."""

    def __init__(self, snake_id, seed):
        self.snake_id = snake_id
        # A private generator, so a player cannot change where apples appear.
        self.rng = random.Random(f"{seed}-{snake_id}")
        self.turns = []

    def get_move(self, state):
        """Called by the engine once per round, in a separate thread per snake."""
        move, details = self.decide(state)
        self.turns.append({"move": move, **details})
        return {"direction": move, "rationale": ""}


class UniformPlayer(LocalPlayer):
    name = "random"

    def decide(self, state):
        return self.rng.choice(NAMES), {}


class SafePlayer(LocalPlayer):
    """Random among moves that avoid walls and all current bodies except their tails."""

    name = "random-safe"

    def decide(self, state):
        x, y = state.snake_positions[self.snake_id][0]
        blocked = {c for body in state.snake_positions.values() for c in body[:-1]}
        safe = [
            name
            for name, (dx, dy) in MOVES.items()
            if 0 <= x + dx < state.width
            and 0 <= y + dy < state.height
            and (x + dx, y + dy) not in blocked
        ]
        return self.rng.choice(safe or NAMES), {}


class ModelPlayer(LocalPlayer):
    """Shared by both methods: same model, same board text, same options."""

    # Both snakes are asked at the same time. Without the lock each one's
    # latency would include the other's work.
    lock = threading.Lock()

    def __init__(self, snake_id, seed, scorer):
        super().__init__(snake_id, seed)
        self.scorer = scorer

    def decide(self, state):
        question = describe(state, self.snake_id)
        with self.lock:
            start = time.perf_counter()
            result = self.answer(question)
            latency = (time.perf_counter() - start) * 1000
            letter, details = self.explain(result)
        valid = letter is not None
        move = NAMES[letter] if valid else self.rng.choice(NAMES)
        return move, {
            "question": question,
            "valid": valid,
            "latency_ms": latency,
            **details,
        }


class DirectPlayer(ModelPlayer):
    """One forward pass: compare the logits of the four letters."""

    name = "direct"

    def answer(self, question):
        logits = self.scorer.next_logits([self.scorer.prompt_ids(question, OPTIONS)])[0]
        return logits, int(np.argmax(logits[self.scorer.letter_ids[: len(OPTIONS)]]))

    def explain(self, result):
        logits, letter = result
        return letter, {"passes": 1, **letter_details(self.scorer, logits)}


class DebiasedPlayer(ModelPlayer):
    """Ask once per rotation of the options, then average the probabilities per move.

    The same calculation as Scorer.score(debias=True). The four prompts run as one batch.
    """

    name = "debiased"

    def answer(self, question):
        orders = rotations(len(OPTIONS))
        logits = self.scorer.letter_logits(question, OPTIONS, orders)
        probs = align(softmax(logits), orders).mean(axis=0)
        return probs, int(probs.argmax())

    def explain(self, result):
        probs, move = result
        return move, {"passes": len(OPTIONS), "option_probs": dict(zip(NAMES, probs.tolist()))}


class NormalPlayer(ModelPlayer):
    """Greedy, unconstrained text generation, then parse the JSON answer."""

    name = "normal"

    def answer(self, question):
        model, tokenizer = self.scorer.model, self.scorer.tokenizer
        prefix = tokenizer.encode(ANSWER_PREFIX, add_special_tokens=False)
        ids = self.scorer.prompt_ids(question, OPTIONS)[: -len(prefix)]
        cache, tokens, steps = model.make_cache(), [], []
        while len(tokens) < MAX_ANSWER_TOKENS:
            logits = model(mx.array([ids]), cache)[0, -1]
            token = int(mx.argmax(logits))
            steps.append(logits)
            tokens.append(token)
            if token == tokenizer.eos_token_id:
                break
            ids = [token]
        text = tokenizer.decode(tokens, skip_special_tokens=True)
        return text, tokens, steps, parse(text)

    def explain(self, result):
        text, tokens, steps, letter = result
        details = {"passes": len(tokens), "output": text, "clean_json": is_json(text)}
        # Find the step that wrote the letter and show its probabilities.
        for i, logits in enumerate(steps):
            if BEFORE_LETTER.fullmatch(self.scorer.tokenizer.decode(tokens[:i])):
                row = np.array(logits.astype(mx.float32))
                details.update(letter_details(self.scorer, row))
                break
        return letter, details


def parse(text):
    """Option index from the first JSON object in the answer, or None.

    Anything after that object is ignored: the model often adds a stray "} at
    the end. is_json() records separately whether the whole answer was clean.
    """
    try:
        move = json.JSONDecoder().raw_decode(text.strip())[0]["move"]
    except (ValueError, KeyError, TypeError):
        return None
    return "abcd".index(move) if move in ("a", "b", "c", "d") else None


def is_json(text):
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def letter_details(scorer, logits):
    """Probabilities to display. Computed after the timer has stopped."""
    letters = scorer.letter_ids[: len(OPTIONS)]
    full = softmax(logits.astype(np.float64))
    top = np.argsort(full)[::-1][:5]
    return {
        "option_probs": dict(zip(NAMES, softmax(logits[letters]).tolist())),
        "letter_mass": float(full[letters].sum()),
        "top_tokens": [[scorer.tokenizer.decode([int(t)]), float(full[t])] for t in top],
    }


PLAYERS = {p.name: p for p in (UniformPlayer, SafePlayer, NormalPlayer, DirectPlayer, DebiasedPlayer)}


# ---------------------------------------------------------------- match


def play(a, b, seed=0, size=10, max_rounds=100, scorer=None):
    """Play one match and return everything needed to replay it."""
    engine = load_engine()

    def build(name, snake_id):
        cls = PLAYERS[name]
        extra = (scorer,) if issubclass(cls, ModelPlayer) else ()
        return cls(snake_id, seed, *extra)

    players = {"0": build(a, "0"), "1": build(b, "1")}
    # The engine places snakes and apples with the global generator.
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        game = engine.SnakeGame(size, size, max_rounds=max_rounds, game_id=f"{a}-vs-{b}-s{seed}")
        for snake_id, player in players.items():
            game.add_snake(snake_id, player)
        while not game.game_over:
            game.run_round()
    return {
        "id": game.game_id,
        "seed": seed,
        "width": size,
        "height": size,
        "max_rounds": max_rounds,
        "players": {sid: p.name for sid, p in players.items()},
        "result": game.game_result,
        "scores": game.scores,
        "deaths": {sid: getattr(s, "death_reason", None) for sid, s in game.snakes.items()},
        # states[t] is the board on which turns[sid][t] was decided.
        "states": [game.initial_state] + [f["state"] for f in game.replay_frames],
        "turns": {sid: p.turns for sid, p in players.items()},
    }


def save(match):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{match['id']}.json"
    path.write_text(json.dumps(match))
    names = sorted(p.name for p in RESULTS.glob("*.json") if p.name != "index.json")
    (RESULTS / "index.json").write_text(json.dumps(names))
    return path


def main():
    parser = argparse.ArgumentParser(description="Play one local Snake match.")
    parser.add_argument("--a", choices=PLAYERS, default="normal")
    parser.add_argument("--b", choices=PLAYERS, default="direct")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-rounds", type=int, default=100)
    args = parser.parse_args()

    scorer = None
    if any(issubclass(PLAYERS[n], ModelPlayer) for n in (args.a, args.b)):
        from llm2decision.scorer import Scorer

        scorer = Scorer(str(ROOT / "models/LFM2.5-350M"))
        scorer.score("Warm up", OPTIONS)  # the first call is slower
    match = play(args.a, args.b, args.seed, max_rounds=args.max_rounds, scorer=scorer)
    print(f"{match['id']}: {len(match['states']) - 1} rounds")
    for sid, name in match["players"].items():
        turns = match["turns"][sid]
        line = f"  snake {sid} {name}: {match['result'][sid]}, apples {match['scores'][sid]}"
        line += f", death {match['deaths'][sid]}"
        if "latency_ms" in turns[0]:
            line += f", median {np.median([t['latency_ms'] for t in turns]):.0f} ms"
            line += f", passes/turn {np.mean([t['passes'] for t in turns]):.1f}"
            line += f", invalid {sum(not t['valid'] for t in turns)}/{len(turns)}"
        if "clean_json" in turns[0]:
            line += f", clean JSON {sum(t['clean_json'] for t in turns)}/{len(turns)}"
        print(line)
    print(f"  saved {save(match).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
