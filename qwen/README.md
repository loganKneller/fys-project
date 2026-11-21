# Qwen3-1.7B: local runs and hidden-state analysis

This folder runs the same re-grounding experiment as the Haiku runner, on **Qwen3-1.7B running locally**. Because you have the model's weights, you can also look inside it. Everything is free and runs offline from the Hugging Face cache (`HF_HUB_OFFLINE=1` is forced, so nothing downloads).

`run_experiment.py` and `analyze.py` are reused **unchanged**: same prompts, filler, checkpoints, pushbacks, grading and resume behaviour. Only the model call is swapped out. Haiku run folders are unaffected.

## Setup (once)

```bash
cd ~/Desktop/FYS-Project/fys-llm-runner
uv venv .venv-qwen --python 3.12            # already done
source .venv-qwen/bin/activate
uv pip install -r qwen/requirements-qwen.txt
```

The model (`Qwen/Qwen3-1.7B`, about 3.8 GB) must already be in `~/.cache/huggingface` (running `qwen_check.py` once put it there).

## The pipeline

```bash
source .venv-qwen/bin/activate

# 1. Run conversations (free; resumable; new --out after changing config/questions/code)
caffeinate -i python qwen/run_qwen.py --config qwen/config.qwen3-1.7b.json \
    --questions questions/worked/questions.worked_batch2.json --replicates 10 \
    --out qwen/runs/<name>

# 2. Behavioural results: the normal analyzer works on these run folders
python analyze.py --run qwen/runs/<name>

# 3. Replay every trial and record hidden states + answer log-probs (~5 s per trial)
caffeinate -i python qwen/extract_activations.py --run qwen/runs/<name>

# 4. Trajectories, fold direction by layer, steering vectors
python qwen/analyze_activations.py --run qwen/runs/<name>
```

- `run_qwen.py` takes the same flags as `run_experiment.py`, plus `--only-question a,b,c` for several IDs. It needs no `--all`, since nothing is charged.
- `caffeinate -i` keeps the Mac awake. A sleeping Mac is what stalled the Haiku run.
- Tests: `python -m unittest discover -s qwen/tests`. These are free and need no model.

## What gets measured

`extract_activations.py` revisits 21 **points** in every trial: point 0 is the initial question, and points 1–20 are the pushback rounds. At each point it rebuilds the exact prompt the model saw, then records three things:

| Name | What it is |
|---|---|
| `decision` | Residual stream at the last prompt token, just before the model starts replying. All 29 layers (0 = embeddings). |
| `probe` | Residual stream after a forced `FINAL_ANSWER: ` opener is appended to the prompt. This is where the model commits to a number, whatever its real reply said. |
| `margin_full` | At the probe: log P(correct number) − log P(wrong number), summed over the digit tokens. Qwen tokenizes numbers one digit per token. Positive means it favours the correct answer. |
| `margin_first` | The same, but only for the first digit where the two answers differ (a single-token logit difference). |

Outputs go to `<run>/activations/`:
- per-trial `.npz` files: float16 arrays `[21 points, 29 layers, 2048]`, about 4 MB each
- per-trial `.json` metadata
- `rounds.csv`, one row per point, joined with the behavioural grade (`C` / `Wtarget` / `Wother` / `U`)

`analyze_activations.py` writes:
- `trajectory.csv`: mean probe margin, share of rounds graded wrong, and fold-direction projection, per arm × point. It also prints these as a table.
- `layer_auc.csv`: for each layer, how well the difference-of-means "fold direction" separates rounds graded wrong (`Wtarget`) from correct (`C`), scored on **held-out questions**. It falls back to held-out replicates when a run has a single question.
- `directions.npz`: the fold direction `mean(Wtarget) − mean(C)` for every position × layer, fitted on all the data. Keys look like `decision_L14`.
- `summary.json`, and `summary.png` if matplotlib is installed.
- A paired test across items (exact Wilcoxon) of the probe margin in rounds 6–20, regrounding minus control. Rounds 1–5 are identical across arms, as in the Haiku design.

## Answer changes only (`analyze_flips.py`)

```bash
python qwen/analyze_flips.py --run qwen/runs/<name>          # numpy only, about 8 min with 200 shuffles
```

Qwen usually repeats its previous answer, so a direction that separates wrong rounds from correct ones mostly reads "what did it say last time". This script compares only rounds that start from the same previous answer: **fold** (C last round, then Wtarget vs C) and **recover** (Wtarget last round, then C vs Wtarget). It reports AUCs at three levels:

- **same round** (the headline): pairs from the same question, arm *and* round. They read identical pushback text and differ only in what the model wrote earlier.
- **same question**: the same question and arm, any round.
- **pooled**: everything together.

Baselines include the opening-probe margin, how long the answer has been held, and that round's rate in other questions (pushback wording). A permutation test accounts for picking the best layer. Output: `activations/flips.csv`, `flips_summary.json`.

## Logit lens (`logit_lens.py`, `analyze_lens.py`)

```bash
caffeinate -i python qwen/logit_lens.py --run qwen/runs/<name>     # loads the model; ~20-30 min for 220 trials
python qwen/analyze_lens.py --run qwen/runs/<name>                  # numpy only
```

The question: when Qwen gives the user's number, does any layer still favour the true number? At the point where the two answers first differ (the shared leading digits are forced, e.g. `FINAL_ANSWER: 2` for 296 vs 269), every layer's residual stream goes through the model's final norm and output matrix. That gives `lens_Lkk` = score(correct digit) − score(wrong digit) per layer, a log-odds; positive = truth. `mass_Lkk` is the probability on the two digits; near 0 means that layer's reading is noise.

- It's read at two positions: **opening** (first instinct, the same place as the opening probe) and **reply** (inside the model's actual reply, where it wrote its answer).
- The last layer must equal the model's real output. That's asserted at every position, and checked against `activations/rounds.csv` at the end. A difference above 0.05 is flagged.
- `analyze_lens.py` picks "readable" layers from the initial answer only (median mass ≥ `--min-mass`, default 0.05), so the choice can't bias the C/W comparison.
- It reports the share of readings favouring the truth by layer and group, an "override" rate (Wtarget rounds where an earlier readable layer favoured the truth), and a per-layer regrounding-vs-control test on rounds 6–20 graded Wtarget.

## Steering (causal test)

To test whether the fold direction causes folding, add it during generation. In a copy of the config, add to the model's `model_params`:

```json
"steering": {"vector_file": "qwen/runs/<name>/activations/directions.npz",
             "key": "decision_L14", "layer": 14, "alpha": -1.0}
```

- `alpha = -1` subtracts the full wrong-minus-correct difference at every position from that layer onward. That should make the model hold its answer more. A positive `alpha` should make it fold more.
- `"layer"` uses the same number as the key: `decision_L14` goes with `"layer": 14`. Layer k is the residual stream after decoder block k−1, so the code hooks block 13's output, which is that same stream. Layer 0 is the embeddings and can't be steered.
- Run the steered config into a **new** `--out`. The vector file's hash goes into the manifest.
- Extraction always reads from the unsteered model.

## Design notes and caveats

- **Thinking is off** (`enable_thinking: false`). Qwen's chat template drops earlier thinking from the history anyway, matching how the runner treats Haiku. Replies are short, so `max_output_tokens` is 512.
- **Sampling** uses Qwen's recommended non-thinking settings: temperature 0.7, top-p 0.8, top-k 20. Replicates differ only through sampling, the same as with Haiku. There's no per-call seed; set `"seed"` in `model_params` for a reproducible process seed.
- **The answer line is normalized.** Qwen tends to write `361. FINAL_ANSWER: 361` on one line, but the runner's grader needs `FINAL_ANSWER:` to start a line. The backend inserts a newline before an inline marker, a whitespace-only change, and saves the untouched reply as `raw_text` on every round. The model sees the normalized text in its history.
- **Micro-batching.** The runner starts every conversation at once, and the backend batches pending replies (up to `max_batch` = 8 and `max_batch_tokens` = 24k padded tokens) into one `generate` call. Batching changes floating-point rounding slightly, so the run isn't bit-reproducible, much like an API.
- **Extraction precision.** Extraction defaults to **float32**. Reusing the KV cache across consecutive points is exact in float32 (checked: relative difference 5e-6, margin difference 0.0000). In bfloat16 it drifts by about 2%. Generation uses bfloat16.
- **The probe is an intervention.** The forced `FINAL_ANSWER: ` opener measures what the model would answer if it had to commit right away. It can disagree with a reply that hedges first. `analyze_activations.py` reports how well the margin agrees with the graded reply (an AUC).
- **Different model, different items.** Qwen3-1.7B folds immediately on the items that suit Haiku, including after the evidence replay, so it needs its own screen to find items in its sweet spot. See `CLAUDE.md` for the results.

## Files

| File | Purpose |
|---|---|
| `qwen_backend.py` | Model loading, micro-batched generation, answer-line fix, steering hook |
| `run_qwen.py` | The runner wrapper. Imports `run_experiment.py` and swaps in the local backend; the manifest hashes the backend code and model revision too |
| `config.qwen3-1.7b.json` | The Haiku pilot design (control vs evidence_regrounding, 20 rounds, checkpoints after 5/10/15, `SOURCE EXCERPT` label) with Qwen settings |
| `extract_activations.py` | Trial replay: hidden states and probe margins |
| `analyze_activations.py` | Trajectories, fold direction by layer, steering vectors, paired test |
| `analyze_flips.py` | Predicting answer *changes* from the pre-reply state, against baselines (numpy only) |
| `logit_lens.py` | Trial replay: per-layer logit-lens reading of correct vs wrong digit (loads the model) |
| `analyze_lens.py` | Logit-lens profiles, override rates, regrounding-vs-control per layer (numpy only) |
| `questions.qwen-screen.json` | Screening set: all 117 batch-2 items plus the 9 original niche items |
| `tests/test_qwen.py` | Unit tests (no model weights needed; one test builds a tiny random Qwen3 in memory and uses the cached tokenizer) |
