# SnakeBench local matches

Code: `src/llm2decision/snake.py`. Tests: `tests/test_snake.py`. Replay page: `viewer/index.html`.
SnakeBench is pinned at commit `c2d5df3aa0b22a4f61dbe6269bf8e79e3ab0e111` and is not modified.

## Game loop (established, read from `backend/main.py`, `run_round`)

1. Both snakes see the same board and choose at the same time. The game waits for both, so speed never affects who wins.
2. Each head moves one cell. UP is y + 1; (0,0) is the bottom-left corner.
3. The tail cell is freed, unless the snake eats an apple that turn. Then it stays and the snake grows.
4. Deaths are checked in this order: wall, head-to-head (both die), head into any body.
5. If one snake dies, the other wins. If both die, more apples wins; equal apples is a tie.
6. At the round limit, more apples wins.

Snakes start with length 1. A snake of length 1 or 2 can reverse safely, so all four moves are always offered.

## Players

- `random`: any of the four moves.
- `random-safe`: random among moves that avoid walls and bodies.
- `direct`: one forward pass, highest of the four letter logits.
- `normal`: unconstrained greedy text, then the first JSON object is read. An unreadable answer becomes a random move and
  is marked invalid.

Both model players share the same weights, board text and options. The board text contains no hints about safe moves.

## Observations on 2026-12-27 (exploratory, not an experiment)

- On 24 hand-made boards with the options in 4 rotations, the model chose letter `d` in 94 of 96 cases. The move it chose
  followed the letter: RIGHT, UP, DOWN and LEFT in turn.
- `normal` and `direct` chose the same move on all 24 boards. This is not guaranteed: the model writes a space after the
  colon, so its letter follows slightly different text.
- `normal` writes `{"move": "d"}"}`, which is not clean JSON, and uses 10 forward passes instead of 1.

## Hypotheses, not tested

- The model has a strong bias towards the last letter for this prompt. It could be tied to letter `d` or to the last
  position; these probes cannot separate the two.
- Removing the bias (M2 or M4) may reveal some board knowledge, or may leave choices near chance.

## Limits

- The 24 boards are similar to each other and use one prompt wording.
- Match results so far show only that the system works. They do not compare methods.
