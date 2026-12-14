# When Tools Lie

**Does the type of tool failure decide which recovery strategy keeps a tool using LLM agent reliable?**

Final project for CS 6180 Generative AI (Fall 2026), Northeastern University. Team 33, Hamza Razi.

An agent solves GSM8K math word problems with a calculator tool. A seeded wrapper corrupts calculator output with **loud** failures (errors, timeouts, empty output) or **silent** failures (plausible wrong values about 10% off, or off by an order of magnitude) at fault rates of 20% and 40%. Five recovery strategies are compared on Llama 3.1 8B and Llama 3.3 70B over 13,000 episodes.

## Key results (40% fault rate)

| | Llama 3.1 8B | Llama 3.3 70B |
|---|---|---|
| Clean accuracy (naive) | 85.0% | 99% |
| Loud faults, naive | 77.3% | 98% |
| Silent subtle faults, naive | 27.0% | 67% |
| Silent subtle faults, cross check | **47.3%** (+20.3) | **89%** (+22) |
| Silent large faults, naive | 49.0% | 94% |

* Loud failures barely hurt; retry's main benefit is a 29 to 35% token reduction.
* Subtle silent corruption is the dangerous case and is almost never noticed without help.
* Cross checking against an independent backup calculator is the only strategy with a significant gain on subtle corruption for both models, at about 2x the tokens. The 8B model often cannot resolve conflicts between the two calculators.
* Retry does nothing for silent failures. Self verification prompts help less and depend on wording.

The report PDF is submitted on Canvas; its LaTeX source and figures are in `report/`.

## Repository structure

```
experiment.py         Agent loop, fault injector, five strategies, resumable runner
analyze.py            Bootstrap CIs, paired differences, tables (CSV and LaTeX), figures
pipeline_figure.py    Draws the pipeline diagram (Figure 1)
pilot/pilot.py        The original M2 pilot (one line protocol, 30 problems)
results/
  meta_llama_llama_3_1_8b_instruct.jsonl    9,500 episodes, one JSON object per episode
  meta_llama_llama_3_3_70b_instruct.jsonl   3,500 episodes
  analysis/           summary.csv, outcomes.csv, LaTeX tables, PDF and PNG figures
report/               LaTeX source of the report (NeurIPS 2026 template, preprint option)
requirements.txt      Pinned Python dependencies
```

### How `experiment.py` works

* `FaultyCalculator`: evaluates expressions with a restricted AST evaluator. Whether a call faults is a deterministic function of `(seed, calculator id, question, call index, attempt)`, so every strategy faces the same faults at the same positions (paired design).
* `tool_step`: the strategy specific tool layer. `retry` repeats loud failures up to 2 times; `crosscheck` queries an independent backup calculator with its own fault schedule and reports agreement or conflict; the other strategies pass output through.
* `run_episode`: the text protocol loop (`CALC:` / `RESULT:` / `ANSWER:`), max 12 turns, temperature 0. Records correctness, tokens, tool calls, what each call delivered (ok, wrong, conflict, error), whether the agent recomputed it, and a failure category.
* Runner: appends each finished episode to `results/<model>.jsonl` and its full transcript to `results/<model>_transcripts.jsonl`. Rerunning the same command resumes and skips finished episodes. `--max-total-tokens` is a hard budget cap; requests are routed to the cheapest provider.

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OPENROUTER_API_KEY=...

# Offline pipeline test, no API calls
python3 experiment.py --mock --n 20 --outdir /tmp/mock

# Full grid (100 problems, seeds 0 1 2 for 8B, seed 0 for 70B)
python3 experiment.py --model meta-llama/llama-3.1-8b-instruct --n 100 --seeds 0 1 2 --rates 0.4 0.2
python3 experiment.py --model meta-llama/llama-3.3-70b-instruct --n 100 --seeds 0 --rates 0.4 0.2

# Tables and figures
python3 analyze.py
python3 pipeline_figure.py
```

The full grid cost about $5 on OpenRouter (most of it the 70B run before cheapest provider routing was added).

## Settings

| Setting | Value |
|---|---|
| Problems | 100 from the GSM8K test split, shuffled with seed 1234 |
| Models | `meta-llama/llama-3.1-8b-instruct`, `meta-llama/llama-3.3-70b-instruct` via OpenRouter |
| Decoding | temperature 0, max 400 output tokens per turn, max 12 turns |
| Fault rates | 0.2, 0.4 (clean = 0) |
| Silent subtle | true value times 0.9 or 1.1 |
| Silent large | true value times 0.1 or 10 |
| Fault seeds | 8B: 0, 1, 2; 70B: 0 |
| Statistics | 95% percentile bootstrap over problems, 2,000 resamples; paired differences vs naive |

## Dependencies

Python 3.12 with the packages in `requirements.txt`: openai 3.65.0, datasets 5.2.0, pandas 3.1.2, numpy 2.5.5, matplotlib 3.11.2.
