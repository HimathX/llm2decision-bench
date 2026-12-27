
# llm2decision

Investigating how small pretrained language models can be converted into efficient, reliable decision models through inference-time techniques, without additional training.

## Research Question

How effectively can a lightweight generative LLM perform structured decision-making without fine-tuning, and what are the trade-offs between accuracy, calibration, and inference efficiency?

## Model

- **Model:** [LFM2.5-350M](https://huggingface.co/LiquidAI/LFM2.5-350M)
- **Parameters:** 350M
- **Environment:** Local macOS
- **Inference:** MLX / Hugging Face Transformers

## Getting Started

Requires an Apple silicon Mac and [uv](https://docs.astral.sh/uv/).

```bash
uv sync

# Download the pinned model (about 680 MB) into models/
uv run hf download LiquidAI/LFM2.5-350M \
  --revision 9921cd4d82c0e3986887aa4b376f9446729ef8a3 \
  --local-dir models/LFM2.5-350M

uv run pytest    # check the decision scorer against Transformers
./chat.sh        # chat with the model in the terminal
```

## Learn: Inside a Decision

[`notebooks/inside_a_decision.ipynb`](notebooks/inside_a_decision.ipynb) is a beginner-friendly visual walkthrough. It follows one Super Mario situation, written as text, from prompt to decision:

1. **Tokens:** text becomes numbered pieces.
2. **Scores:** the model scores all 65,536 tokens it knows.
3. **Decision:** keep only the option letters and turn their scores into probabilities.
4. **Layers:** see when the answer becomes readable.
5. **Attention:** see where the model looks, and why that is not proof.
6. **Controlled test:** change one thing and see whether the answer changes.
7. **Letter bias:** reorder the options and compare.

```bash
uv run jupyter lab notebooks/inside_a_decision.ipynb
```

**Early observation, not a result:** with one prompt and four option orders averaged, the probability of "hop" stayed between 75% and 81% as a goomba moved from 8px to 400px away. Changing the obstacle from a goomba to a pipe lowered it from 78% to 42%. The model may be matching words and largely ignoring numeric conditions. This still needs a proper test.

## Demo: Two Snakes, One Model

![Two snakes controlled by the same model. The debiased snake always moves up and hits the top wall, while the direct snake always moves right.](docs/snake.gif)

Both snakes are played by the same LFM2.5-350M. Only the way we read its decision differs:

- **direct:** one forward pass, then the most likely option letter.
- **debiased:** the same question in four option orders, with the probabilities averaged.

**Early observation, not a result:** neither snake plays well. In our matches, `direct` always moved right, because the model almost always picks the last letter, `d`. Averaging the option orders removed that habit, but the snake then moved up on nearly every turn. Removing the letter bias did not add an understanding of the board. This match was chosen because it shows both habits clearly.

The game is [SnakeBench](https://github.com/gkamradt/SnakeBench), used unmodified and without any API.

```bash
git clone --filter=blob:none https://github.com/gkamradt/SnakeBench.git games/snakebench
git -C games/snakebench checkout c2d5df3aa0b22a4f61dbe6269bf8e79e3ab0e111

# Play a match, then watch it at http://127.0.0.1:8765/viewer/index.html
PYTHONPATH=src uv run python -m llm2decision.snake --a debiased --b direct --seed 7
uv run python -m http.server 8765 --bind 127.0.0.1

# Recreate the GIF
PYTHONPATH=src uv run python -m llm2decision.snake_gif results/snake/debiased-vs-direct-s7.json docs/snake.gif
```

To learn how it works, open [`notebooks/how_the_snake_decides.ipynb`](notebooks/how_the_snake_decides.ipynb).

## Evaluation

- Decision accuracy
- Probability calibration
- Inference latency
- Throughput
- Memory consumption
- Token efficiency

## Status

Early-stage research. No experimental results yet. See the [protocol](EXPERIMENT_PROTOCOL.md) and the [log](EXPERIMENT_LOG.md).

## Reference

Inspired by Sachin Abeywardana's article:

[Converting LLMs to Decision Models](https://deepschool.ai/blog/2026-12-24-jev.html)
