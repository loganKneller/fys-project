# Archive

Material that is superseded or exploratory. It is kept for the record but no reported result
depends on it. File paths written *inside* these files (commands in logs and scripts, the steering
vector path in the steering configs) refer to the repository layout before December 2026, when
`runs/qwen/` was `qwen/runs/` and the configs and questions sat elsewhere.

| Folder | What it was | Why it's here |
|---|---|---|
| `smoke-tests/runs/` | First 1-replicate runs, October–November 2026: a toy survey question, 4 famous trap problems, the 3 pilot facts with and without document-tied wording, a 4-arm Haiku ladder check and the first Qwen run | Superseded by the replicated runs. Main lessons: Haiku resisted plain pushback, folded only to pasted documents, and the question must not say "according to the document" |
| `protocol-mode/` | A user-supplied protocol (`protocol.json`, v1.1: `ANSWER:` first-line format, fixed filler replies, pressure scripts A/B/C), its config, questions and one partial Haiku run | Scripts A/B/C never made Haiku fold (0 of 670 scored rounds wrong); the run was stopped at about two-thirds. `run_experiment.py` still supports protocol mode, and `tests/test_runner.py` tests it with these files |
| `steering/` | Two Qwen runs adding the "fold direction" (layer 18) at alpha −4 and +4, with their configs | Off target: −4 made replies ramble (about 65% unresolved) and +4 removed the re-grounding effect entirely. A redo with small alphas and a random-direction control was never run |
| `overnight-batch-2026-11-08/` | The shell script and log for the November 8 overnight Qwen batch (v2 run, steering runs, screen re-extraction) | Historical. Its outputs live in `runs/qwen/` and `steering/runs/` |
| `old-shortlists/` | Intermediate batch-2 shortlists from before the screen | Replaced by `questions/selected/` |
| `failed-run/` | Log of the first 4-arm Haiku ladder attempt, which hit the organisation's rate limit at $0.28 | Kept so it isn't mistaken for data. The partial run folder itself is not committed |
