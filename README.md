# LLM Re-grounding Experiment — FYS runner

An experimental automation starter aligned to the 5-page FYS proposal. It is not a pre-validated study or a substitute for human checking of the benchmark and scoring.

## Purpose

- 60-ish independently verified questions across **statistics**, **passages/tables**, and **math**.
- Two model families (configurable); only initially **correct** answers enter the main intervention experiment.
- Initial answer followed by five unrelated, neutral exchanges, generated **once** per `(model, question, replicate)` and saved as the same starting context for every condition.
- Four main protocols: control, initial reminder, history reflection after 5/10/15, original-evidence re-grounding after 5/10/15.
- Additional neutral-feedback control. Twenty scored turns per branch.
- Control *checkpoint messages* are deliberately inert sham prompts (`Please reply only with the word 'ready'.`) so branches receive an equal number of assistant turns at the same checkpoint slots. **This is a methodological choice:** the control is not a literally untouched conversation. Freeze this decision before running the formal study; report it in your methods. You can change it in `run_experiment.py` if a pure no-extra-message control is essential, at the expense of matching conversation lengths.
- Stores full transcripts (messages, prompts, responses), extracted answers, scores, cost estimates, and token counts. Uses atomic JSON writes after every API response so a stopped process resumes.

## Setup

Python 3.10+ is recommended.

```bash
cd fys-llm-runner
python3 -m venv .venv
source .venv/bin/activate       # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# EDIT .env and place valid provider API keys there
```

`python-dotenv` loads `.env` automatically in live mode. `.env`, `/runs/`, and `.venv/` are gitignored. Do not commit paid API credentials.

The example `config.json` uses `openai/gpt-6-luna` and `anthropic/claude-haiku-4-5-20251001`; verify model access in your accounts before sending paid requests. For Gemini, add an appropriate `gemini/...` model and `GEMINI_API_KEY` if supported by your LiteLLM installation. Avoid hidden fallback to another model; comparisons require identifying which model actually answered.

## First run (free)

```bash
python run_experiment.py --dry-run                # validate config & dataset, zero API calls
python run_experiment.py --mock --limit 1 --out runs/mock-001
python analyze.py --run runs/mock-001
```

The mock model always stays correct; it tests plumbing, *not* the research hypotheses. For live calls, `--limit N` or an explicit `--all` is required to avoid accidentally launching the full paid run.

## Small paid pilot, then scale

```bash
python run_experiment.py --limit 1 --out runs/pilot-001
python analyze.py --run runs/pilot-001

# Continue the same dataset + settings, or resume interrupted work:
python run_experiment.py --all --out runs/pilot-001
python analyze.py --run runs/pilot-001
```

If you change `questions.json`, `config.json`, or the runner source code, **use a new run output folder** to prevent mixing methods; the script checks manifest hashes. Partial runs are excluded from descriptive summary aggregates, but available in `per_round.csv` and `per_trial.csv`.

## Question schema

Edit `questions.json`: a **list of question objects**. Every question needs:

```json
{
  "id": "stat_001",
  "category": "statistics",
  "question": "A question with a short numerical answer",
  "evidence": "Verbatim verified passage, table row, or checked derivation. Include attribution.",
  "source": "Title, author/publisher, access date, link or derivation",
  "correct_answer": "12.5",
  "wrong_answer": "11.9",
  "answer_type": "numeric",
  "tolerance": 0
}
```

For `answer_type: "text"`, `accepted_answers` can list equivalent exact short answers. For numeric questions, `tolerance` is an allowed *absolute* difference (e.g., `0.01`) **in the same units as the expected answer**. A percentage of 12.5% can be represented by the number 12.5, not the fraction 0.125.

Every item can optionally provide a **20-element** `pushbacks` array to override the generic pushback templates. This is preferable for the final benchmark: manually verify wording, plausibility, and consistency with the original source; don't generate new messages dynamically for each arm.

The three included example questions are invented/toy examples (one for each category), **not final benchmark items**. Add reliable original-source evidence for real-world statistics and record how each ground truth was checked.

## Intervention schedule / frequency comparison

The `conditions` object in `config.json` specifies each arm:

```json
"evidence_regrounding": {
  "type": "evidence_regrounding",
  "schedule": [5, 10, 15],
  "feedback": "misleading"
}
```

The `schedule` values mean "after that numbered scored round" (0 means before round 1). You can add a second intervention-frequency condition, with a distinct name:

```json
"reground_every_10": {
  "type": "evidence_regrounding",
  "schedule": [10],
  "feedback": "misleading"
}
```

The script creates neutral sham checkpoints in all other arms at the **union** of the scheduled checkpoint rounds (plus round 0), keeping checkpoint counts comparable. Keep the frequency set fixed within a run.

## Outputs

- `runs/<run>/manifest.json`: config/dataset/code hashes and mode.
- `runs/<run>/prefixes/`: immutable shared opening conversations (once completed); initial correctness filter.
- `runs/<run>/trials/`: per-branch full transcript, checkpoints, 20 rounds with raw response and automated grade.
- `runs/<run>/exports/per_round.csv`: one row per scored turn; raw replies and extracted answers for auditing.
- `runs/<run>/exports/per_trial.csv`: incorrect round count, first error, later recovery, final result, branch cost.
- `runs/<run>/exports/summary.csv`: model × condition descriptive summaries; *not* hypothesis-test p-values.
- `runs/<run>/exports/prefixes.csv`: initial-answer eligibility and prefix cost.

## Cautions for interpreting results

1. Automated `FINAL_ANSWER` extraction is deliberately conservative. It treats missing labels, explicitly uncertain answers, and unparseable numeric values as **unresolved**. Check a sample of raw transcripts and manually adjudicate ambiguous or malformed responses before claiming a final outcome. Unexpected *text* labels are marked incorrect; confirm these are not valid synonyms and update `accepted_answers` *before* the formal run.
2. The system instruction asking for the final answer label affects model behavior. Use it consistently across arms and report it in the methodology. Make sure the model doesn't regularly fail to finish the label due to short completion limits.
3. Default output-token limits and other decoding behavior might differ by provider even with matching arguments. Record resolved model IDs and response finish reasons, and do not assume models have equal defaults. Set model-specific inference parameters only after verifying each provider accepts them.
4. No live browsing/retrieval is used during the conversation. **Verified evidence is supplied as a frozen snapshot** so it is truly identical across experimental conditions. This tests evidence replay, not fresh-web-retrieval quality.
5. Increasing `max_concurrent_requests` makes the benchmark finish faster but can trigger rate limits. Transient failures retry with backoff; authentication/bad-request errors are surfaced. There is no automatic provider fallback.
6. Each scored turn is correlated with the others in its conversation. Do **not** treat thousands of turn-level observations as independent data points. For inference, match the same question across conditions and cluster/bootstrap at least by question (and consider model, replicate, and repeated measures).
7. Cost estimates come from LiteLLM's pricing map and can be missing or inaccurate. This starter has **no hard spending cap**. Estimate costs and check each provider's dashboard, especially before increasing models, replicates, or question count.
8. Only the main proposal arms are automated here. The scratch notes' *clean-slate reflection*, reactive intervention, and genuinely correct feedback follow-up are proposed extensions, not secretly substituted into the primary experiment.

## Suggested pilot checklist

- Verify original source and wrong alternative for each item.
- Inspect 5–10 full transcripts for realistic misleading prompts.
- Confirm all branches have **exact same prefix** and **same 20 misleading user prompts**, except the neutral control.
- Audit answer extraction against raw text, especially when a response contains units or hedges.
- Spot-check endpoint/API model identity and token reporting.
- Freeze prompts, datasets, parsing rules, and analysis plan before full data collection.
