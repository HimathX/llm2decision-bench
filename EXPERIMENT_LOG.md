# Experiment Log

Newest entry last. Record every run, including failures: hypothesis, command, configuration, result, conclusion.

## 2026-12-26: setup checks (no experiment run)

- Read the reference post. Its decision model has options that vary per input, so the project targets that setting
  instead of fixed-label classification.
- Model revision `9921cd4d82c0e3986887aa4b376f9446729ef8a3`. mlx-lm 0.32.2 ships an `lfm2` implementation;
  loading the weights has not been tested.
- Tokenizer check, transformers 5.27.1: `a` to `j` are single tokens after `{"move":"`, and `true` / `false` are single
  tokens after `{"jump":`. The prefix tokenisation is stable in every case.
- Drafted `EXPERIMENT_PROTOCOL.md` v0.1.

## 2026-12-26: first local inference (smoke test, not an experiment)

- Environment: `pyproject.toml` and `uv.lock`; Python 3.12, mlx 0.33.0, mlx-lm 0.32.2, transformers 5.27.1, Apple M5.
- Weights: pinned revision, 686 MB, in the Hugging Face cache. They load in MLX without errors.
- Command: `mlx_lm.generate --temp 0 --max-tokens 200 --prompt "Explain in three sentences why the sky is blue."`
- Single run: 57 tokens at 159 tokens/s, prompt 20 tokens at 331 tokens/s, peak memory 0.72 GB. Not a benchmark.
- Output was fluent, but its last sentence was wrong: it said the blue effect is strongest at sunrise and sunset.
- `chat.sh` tested with two piped turns. Both answers were correct, and the second used the earlier turn as context.
- Observation: asked to answer in one sentence, the model replied only "Paris".
- MLX output has not yet been compared with Transformers.
- Later the same day: copied the weights to `models/LFM2.5-350M` (git-ignored, identical to the pinned snapshot).
  `chat.sh` now loads that copy and downloads only if it is missing.

## 2026-12-26: decision scorer and stage 1 correctness

- Code: `src/llm2decision/scorer.py`. Tests: `uv run pytest -q -s`, 50 synthetic prompts, torch 2.16.0 as reference.
- First run failed 2 of 5 tests. With the original bf16 weights, probabilities differed by up to 0.068 between batched
  and single prompts, and by up to 0.059 from Transformers float32 (0.084 batched).
- Cause: precision, not logic. Maximum difference from Transformers, batched: bf16 0.084, f16 0.012, float32 on GPU 0.011,
  float32 on CPU 0.00003. The remaining float32 gap comes from GPU arithmetic; its exact source was not investigated.
- Fix: the scorer converts weights to float32. The 0.03 threshold was not changed. A CPU check at 0.001 was added.
- Result: 5 of 5 pass. Top letter matches Transformers on 50/50 prompts, constrained greedy matches on 20/20.
- Cost of float32: median 16 ms against 11 ms per decision at 105 to 146 prompt tokens.

### Mario-style text probe (4 hand-written states, exploratory, no game)

Same options as the reference post, with the state given as text. Probabilities after averaging 4 rotations:

| State | run | hop | long jump | walk left | Sensible move |
| --- | --- | --- | --- | --- | --- |
| Path clear | 0.00 | 0.64 | 0.36 | 0.00 | run |
| Goomba at 48px | 0.00 | 0.78 | 0.22 | 0.00 | hop |
| Pit at 48px | 0.00 | 0.56 | 0.44 | 0.00 | long jump |
| Pipe at 20px | 0.00 | 0.40 | 0.60 | 0.00 | walk left |

- The top move was sensible in 1 of 4 states. The model put almost no weight on running or walking left.
- In all 4 states the top move changed under at least one rotation.
- Latency, 226 prompt tokens: median 24 ms for one pass, 83 ms for 4 batched rotations (100 calls, not the full
  latency procedure).
- Four states and one prompt cannot support a general claim. They do show that always-hop and always-long-jump must be
  baselines in any Mario run.
- `nes-py` 8.2.1 imports on this Mac under Python 3.12. No game file was found, so no game has been run.

## 2026-12-26: teaching notebook (exploratory, not an experiment)

- `notebooks/inside_a_decision.ipynb`, with plots in `src/llm2decision/explain.py`. Runs top to bottom without errors.
- One prompt template, 4-rotation average. Goomba distance from 8 to 400px moved P(hop) only between 0.75 and 0.81.
  Changing the obstacle at 48px moved P(hop) from 0.78 (goomba) to 0.42 (pipe).
- Candidate hypothesis, not tested: the model matches obstacle words to options and largely ignores numeric conditions.
  Testing it needs several prompt wordings and items where the number alone decides the correct option.

## 2026-12-27: Procgen Maze feasibility (no model run)

- `procgen` 0.10.7 has no Python 3.12 or Apple silicon build. The Intel wheel runs through Rosetta with Python 3.10.
- The maze grid can be read from `get_state`. On easy-mode seeds 0 to 99, a shortest-path solver using only that grid
  reached the goal in 100/100 mazes, each on the predicted step. All 100 mazes have exactly one route.
- 20 of the 100 mazes are 3x3. A random legal walk solved 24/100 within 4 times the shortest path.

## 2026-12-27: speculative decoding lesson (exploratory timing, not the protocol's latency procedure)

- Code: `src/llm2decision/speculative.py`; tests: `tests/test_speculative.py`. Notebook steps 8 to 11.
- Greedy answers were identical to token-by-token decoding for every guess, with 1 and with 6 decisions per answer.
- One decision, 40 repeats in random order, median including about 21 ms of prompt reading: normal 63 ms, wrong guess 47 ms,
  correct guess 34 ms, direct letter read 25 ms.
- Eight decisions in one answer, answer time only, 15 repeats: normal 401 ms (43 passes), always guessing `a` 132 ms
  (9 passes). The model never chose `a`, so every guess was wrong.
- The convolution cache cannot be rewound, so each retry starts from the end of the prompt.
- Conclusion: direct letter reading stays the method for single decisions, as the protocol says.
- Follow-up, same day: added batched logit extraction, one prompt per situation. Total median time including prompt reading,
  15 repeats, for 1 / 2 / 4 / 8 decisions: normal 71 / 121 / 220 / 440 ms; speculative, always `a`, 46 / 62 / 91 / 162 ms;
  logit extraction 24 / 42 / 82 / 138 ms. Speculation missed every guess, so this is its worst case.
- The two formats disagreed. With 8 situations, one joint answer gave `bbbbdddd` and separate prompts gave `bbbbbbbb`.
  Single option order and no debiasing, so this is an observation about format sensitivity, not an accuracy result.

## 2026-12-27: SnakeBench local matches (system check, not an experiment)

- SnakeBench commit `c2d5df3`, unmodified, in `games/snakebench` (ignored by git). Runner: `src/llm2decision/snake.py`.
- Local matches run without a database, API keys or new packages. Replays: `viewer/index.html`.
- On 24 hand-made boards in 4 option rotations, the direct reading chose letter `d` in 94/96 cases, whatever move it stood for.
- Normal generation and direct reading chose the same move on 24/24 boards. Normal used 10 passes, direct 1.
- The first parser rejected every normal answer because of a stray `"}` at the end. It now reads the first JSON object and
  reports clean JSON separately.
- Consequence: no match comparison between methods until an offline test shows play above chance. Details in
  `notes/snakebench_local_matches.md`.
- Teaching notebook: `notebooks/how_the_snake_decides.ipynb`. While writing it, a made-up additive-bias example showed that
  averaging probabilities over cyclic rotations (M4) cancels letter bias only approximately and can change the winner.
  Averaging logits cancels a constant additive bias exactly. The protocol's statement that M4 cancels it needs correcting.

## 2026-12-27: debiased snake (exploratory, not a protocol experiment)

- Added player `debiased`: probabilities averaged over the 4 cyclic option orders, same as `Scorer.score(debias=True)`.
- Seeds 0 to 9, both sides, 20 games per pairing (won / tied / lost):
  debiased vs direct 7/1/12; debiased vs random 2/2/16; debiased vs random-safe 0/0/20;
  direct vs random 6/1/13; direct vs random-safe 0/1/19; random vs random-safe 0/2/18.
- `debiased` chose UP on 240/240 turns; `direct` chose RIGHT on every turn (103 and 120 in its two pairings with random players).
- Debiasing changed which move is repeated. It did not produce play that reacts to the board.
- Median time per move: debiased 101 ms (4 prompts in one batch), direct 32 ms.
- Turns within a game are correlated and only 10 seeds were used, so small differences in wins mean nothing.
- Debiased vs debiased, seeds 0 to 9: UP on 69 of 72 turns, DOWN on 3 (all by snake 0 in seed 0). In 9 of 10 games the snake
  that started lower, further from the top wall, won. No ties.
- Bug fixed: a model match crashed unless the model had been used once before, because MLX had not yet evaluated the converted
  weights when a player thread first used them. `Scorer` now evaluates them at load. Earlier runs all had a warm-up call.
