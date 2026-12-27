import sys

import pytest

from llm2decision import snake
from llm2decision.scorer import Scorer

pytestmark = pytest.mark.skipif(
    not snake.BACKEND.exists(), reason="SnakeBench is not in games/snakebench"
)


@pytest.fixture(scope="module")
def scorer():
    return Scorer()


def board(engine, me, enemy=((9, 9),), apples=()):
    from domain import GameState

    return GameState(
        round_number=0,
        snake_positions={"0": list(me), "1": list(enemy)},
        alive={"0": True, "1": True},
        scores={"0": 0, "1": 0},
        width=10,
        height=10,
        apples=list(apples),
        move_history=[],
        max_rounds=100,
    )


def test_engine_loads_without_database_or_api():
    engine = snake.load_engine()
    assert engine.DB_AVAILABLE is False
    for name in ("openai", "psycopg2", "supabase"):
        assert name not in sys.modules
    with pytest.raises(RuntimeError):
        sys.modules["llm_providers"].create_llm_provider({})


@pytest.mark.parametrize("move", snake.NAMES)
def test_our_directions_match_the_engine(move):
    """If y pointed the wrong way, every model decision would be mislabelled."""
    engine = snake.load_engine()

    class Fixed(snake.LocalPlayer):
        name = "fixed"

        def decide(self, state):
            return move, {}

    game = engine.SnakeGame(10, 10, num_apples=0)
    game.add_snake("0", Fixed("0", 0))
    game.add_snake("1", Fixed("1", 0))
    game.snakes["0"].positions[0] = (3, 3)
    game.snakes["1"].positions[0] = (6, 6)
    game.run_round()
    dx, dy = snake.MOVES[move]
    assert game.snakes["0"].head == (3 + dx, 3 + dy)


def test_same_seed_same_game_and_other_seed_differs():
    first, again, other = (snake.play("random-safe", "random-safe", seed=s) for s in (1, 1, 2))
    assert first == again
    assert first["states"] != other["states"]


def test_every_turn_has_a_board():
    match = snake.play("random", "random-safe", seed=3)
    for turns in match["turns"].values():
        assert len(turns) == len(match["states"]) - 1


def test_safe_player_takes_the_only_safe_move():
    # Head in the bottom-left corner, own body above: only RIGHT is safe.
    engine = snake.load_engine()
    state = board(engine, me=[(0, 0), (0, 1), (0, 2)])
    assert {snake.SafePlayer("0", s).decide(state)[0] for s in range(20)} == {"RIGHT"}


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"move":"a"}', 0),
        ('{"move": "d"}', 3),
        ('{"move": "d"}"}', 3),
        ('{"move":"e"}', None),
        ('{"move":"ab"}', None),
        ('{"move":""}', None),
        ('{"move":["a"]}', None),
        ("UP", None),
        ("[1]", None),
    ],
)
def test_parse(text, expected):
    assert snake.parse(text) == expected


def test_direct_player_matches_scorer(scorer):
    engine = snake.load_engine()
    state = board(engine, me=[(4, 4), (4, 3)], apples=[(6, 4)])
    move, details = snake.DirectPlayer("0", 0, scorer).decide(state)
    expected = scorer.score(snake.describe(state, "0"), snake.OPTIONS)
    assert move == snake.NAMES[expected.argmax()]
    assert list(details["option_probs"].values()) == pytest.approx(expected.tolist(), abs=1e-4)


def test_debiased_player_matches_scorer(scorer):
    engine = snake.load_engine()
    state = board(engine, me=[(4, 4), (4, 3)], apples=[(6, 4)])
    move, details = snake.DebiasedPlayer("0", 0, scorer).decide(state)
    expected = scorer.score(snake.describe(state, "0"), snake.OPTIONS, debias=True)
    assert move == snake.NAMES[expected.argmax()]
    assert list(details["option_probs"].values()) == pytest.approx(expected.tolist(), abs=1e-4)


def test_normal_player_plays_the_letter_it_wrote(scorer):
    """The move must be the greedy letter at the step that wrote it.

    Normal and direct may still disagree: the model writes a space after the
    colon, so its letter follows slightly different text than the direct prompt.
    """
    engine = snake.load_engine()
    for x in range(1, 9):
        state = board(engine, me=[(x, 4), (x, 3)], apples=[(8 - x, 7)])
        move, details = snake.NormalPlayer("0", 0, scorer).decide(state)
        assert details["valid"]
        assert move == max(details["option_probs"], key=details["option_probs"].get)


def test_match_works_without_a_warm_up_call():
    """The engine asks players in other threads, so the weights must be ready at load."""
    match = snake.play("direct", "debiased", seed=0, max_rounds=2, scorer=Scorer())
    assert match["turns"]["0"]
