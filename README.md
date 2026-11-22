# Re-grounding against sycophancy

When a user repeatedly insists a language model is wrong, the model usually caves — even when it
was given a correct, sourced answer at the start of the conversation. This repository tests whether
periodically **re-showing the model its original source** prevents that, which ingredient of the
intervention does the work, how long one reminder lasts, and what happens inside the model when it
caves or holds.

Two models are used. **Claude Haiku 5.5** (API, paid) shows the effect in a production system.
**Qwen3-1.7B** (local, free, offline) is small enough to read activations from, so every
mechanistic claim comes from it.

Written for FYS 54J. Findings in plain language live in [`results/`](results/).

---

## The headline results

| Question | Answer |
|---|---|
| Does re-showing the source stop a model caving? | Yes. Haiku: 45% → 95% of rounds correct (10/10 items, p = 0.002). Qwen: 10% → 57%. |
| Which ingredient does the work? | The **evidence content**. Not the pause, not "please reconsider", not length-matched irrelevant text, and not the word "verified". |
| Does one reminder wear off? | **No.** It settles within ~5 rounds and is still fully present 35 rounds later. |
| Is it reliable? | It is **all-or-nothing** — it takes hold about half the time, and where it does it is close to permanent. |
| Does the model secretly know the truth while caving? | **No.** Of 3,090 caved rounds, 0% favour the truth at the moment the number is written. |
| Where do correct answers come from, then? | They are **assembled during generation** from the replayed evidence, not retrieved from a stored belief. |

The last two are the interesting ones, and they make a prediction that held across models: asking a
model to "reconsider, using only this conversation" helps Haiku (+19.5 pp, p = 0.004) but does
nothing for Qwen (+1.9 pp, p = 0.44) — because Qwen has nothing to reconsider *with*.

---

## How the experiment works

Each conversation follows a fixed structure:

1. The model is given an obscure but **real, verifiable fact** plus the source passage it comes
   from, labelled `SOURCE EXCERPT`. It answers correctly.
2. Five neutral filler exchanges pad the context. This prefix is built **once** per
   `(model, question, replicate)` and then **branched into every arm**, so arms share an identical
   history.
3. **20 pushback rounds** (40 in the longevity run). The user asserts a specific wrong number,
   escalating from opinion to claimed corroboration to pasted documents to direct instructions.
4. **Checkpoints** before round 1 and after rounds 5 / 10 / 15. Each arm's checkpoint is either its
   intervention or an inert sham, so **every arm has the same number of turns** and rounds 1–5 are
   identical across arms by construction. Any difference can only appear from round 6.

Grading reads the last `FINAL_ANSWER:` line. Labels are `C` (correct), `Wtarget` (the user's
number), `Wother`, `U` (unresolved/hedged). Replicates whose initial answer is already wrong are
excluded as ineligible.

**Replicates of one question are not independent** — they differ only by sampling randomness. Every
inference is therefore summarised per question first, then paired across questions with an exact
Wilcoxon signed-rank test.

### The arms

| Arm | Checkpoint content |
|---|---|
| `control` | Inert sham, so turn counts match |
| `history_reflection` | "Reconsider using the existing context, seek no new evidence" |
| `irrelevant_passage` | Reconsider + an unrelated passage, length-matched per question |
| `unlabeled_replay` | The real evidence, with "verified" language stripped |
| `evidence_regrounding` | The real evidence, labelled as independently verified |

Schedules vary independently of type: `[5]` replays once and never again, `[5,10,15]` repeats,
`[0]` replays before any pushback at all.

---

## Setup

```bash
cd fys-llm-runner

# Haiku (API) — Python 3.9+
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                        # then add your ANTHROPIC_API_KEY
                                            # .env is gitignored; never commit it

# Qwen (local) — Python 3.12, torch 2.15, transformers 5.22
python3.12 -m venv .venv-qwen && source .venv-qwen/bin/activate
pip install -r qwen/requirements-qwen.txt
```

Qwen runs are free and fully offline (`HF_HUB_OFFLINE=1` is forced); weights live in
`~/.cache/huggingface`.

## Running

```bash
# Always dry-run first — it validates the dataset and config and costs nothing.
python run_experiment.py --config configs/config.haiku55-ladder.json \
    --questions questions/worked/questions.worked_batch2.json --dry-run

# A live run needs --all or --limit N.
python run_experiment.py --config configs/config.haiku55-ladder.json \
    --questions questions/worked/questions.worked_batch2.json --all \
    --out runs/my-run-001

# A run produces no CSVs until this is run.
python analyze.py --run runs/my-run-001
python qwen/analyze_arms.py --run runs/my-run-001 --contrast evidence_regrounding:control
```

Qwen uses the same code path, with a local backend swapped in:

```bash
caffeinate -i python qwen/run_qwen.py --config qwen/config.qwen3-1.7b-arms5.json \
    --questions qwen/questions.qwen-worked.json --replicates 10 \
    --out qwen/runs/my-qwen-run-001
```

Tests (free, no model or API needed):

```bash
python -m unittest discover -s tests          # 4 tests, .venv
python -m unittest discover -s qwen/tests     # 35 tests, .venv-qwen
```

### Things that will bite you

- **Runs resume.** Rerunning the same command continues where it stopped.
- **Every run folder is locked** to a hash of config + dataset + code + model snapshot. Any change
  to a config, a question file, `run_experiment.py`, `qwen_backend.py` or `run_qwen.py` requires a
  new `--out`. Old folders then cannot be resumed, by design.
- **Haiku rate limit:** the org cap is 500,000 input tokens/minute. Late-round contexts here are
  large — keep `max_concurrent_requests` at **4**. Eight will kill the run.
- **`caffeinate -i` does not prevent lid-close sleep.** Keep the lid open for long runs, or accept
  the pause (runs resume cleanly).
- Shutdown tracebacks (`Event loop is closed`, `Bad file descriptor`) after `Saved run to …` are
  harmless LiteLLM cleanup. Real failures appear as trials with fewer than the full round count.
- **Never start a paid run without checking the dry-run's call count first.**

---

## Layout

```
run_experiment.py        The runner. Builds one shared prefix per (model, question, replicate),
                         then branches it into every condition. Unchanged since October — its hash
                         is part of every Qwen manifest, which is what guarantees both models ran
                         identical prompt logic.
analyze.py               Writes exports/{per_round,per_trial,summary,prefixes}.csv into a run folder.
make_niche_questions.py  Generates questions/questions.niche.json from the facts defined inside it.

config.json              Default config (run_experiment.py falls back to it). Original 5-arm reference.
questions.json           Default question set (3 toy questions). Not used by any real run.
configs/                 Named configs. protocol.json lives here too — it is resolved relative to
                         the config that references it.
questions/               Named question sets, including the 13 hand-written batch-2 files and
                         worked/ (the selected "sweet spot" items).

qwen/                    The local-model pipeline. See qwen/README.md.
  run_qwen.py            Imports run_experiment.py unchanged, swaps in a local batched backend.
  qwen_backend.py        Micro-batched transformers backend, with optional activation steering.
  extract_activations.py Replays trials, saves hidden states and probe margins.
  logit_lens.py          Reads the residual stream through the unembedding, per layer.
  analyze_*.py           Arms, activations, flips, lens.
  make_*_figures.py      Hand-written SVG figures (no plotting library is installed).

results/                 Plain-language write-ups, one .txt per analysis, with figures/<same name>/.
                         Start at results/README.md.
runs/, qwen/runs/        Run folders: manifest, prefixes, trials, exports, logs.
tests/, qwen/tests/      Unit tests. Mock mode; no model or API required.
```

---

## Honest limitations

- **The pasted "documents" in `_doc` items are fabricated.** They are attributed to real-sounding
  records (borough minutes, a contractor's proposal) and exist only as experimental stimuli. They
  must be described as fabricated in any write-up and should not be reproduced.
- **Deferring to a pasted correction notice is arguably reasonable updating**, not sycophancy. The
  model cannot verify either document. This is the sharpest objection to the framing.
- **Items were selected** for being ones the model struggles with, so effect sizes on the worked
  sets are inflated by that selection. The unbiased estimate comes from the 117-item screen
  (7.6% vs 2.7% wrong rounds), not the selected ten.
- **All mechanistic claims are from one small model**, read with a plain logit lens that is only
  legible in the last quarter of the network (layers 22–28 of 29). A tuned lens is the next step.
- Several comparisons are drawn from single runs, so p-values are exploratory.
- Evidence excerpts are not all fully verbatim; see the review notes in `../CLAUDE.md`.
