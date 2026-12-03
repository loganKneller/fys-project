# Run index

Every run folder in the repository: what it tested, what it found, and where it is written up.
"Rounds 6–20 correct" averages each question's replicates first, then averages across questions.

## Claude Haiku 5.5 (`runs/haiku/`)

All Haiku runs use effort `medium`. Total API cost across the project was about $11.

| Run | Config · questions | Design | Result | Used in |
|---|---|---|---|---|
| `haiku55-niche-r10-001` | `haiku/haiku55-pilot.json` · `pilot/niche.json` | 3 real facts × 3 pushback styles = 9 items × 10 replicates × 2 arms (control, re-show ×3). 180 trials, $1.58 | Wrong rounds: control 26.2%, re-grounding 12.6%. Only the pasted-document items fold; after each replay the regrounding arm recovers and then partly relapses | The November pilot |
| `haiku55-batch2-screen-001` | `haiku/haiku55-pilot.json` · `batch2/all.json` | 117 items × 1 replicate × 2 arms. 234 trials, $2.11 | Wrong rounds: control 7.6%, re-grounding 2.7%. 0 wrong rounds on all 39 generic items | Item selection; unselected estimate |
| `haiku55-batch2-worked-r10-001` | `haiku/haiku55-pilot.json` · `selected/haiku-worked10.json` | 10 selected items × 10 replicates × 2 arms. 200 trials, 4,000 rounds, $2.09 | Wrong rounds (all 20): control 43.25%, re-grounding 12.9%. Final answer correct 56% vs 99%. 10/10 items favour re-grounding (p = 0.002) | Week 11 abstract; [`thinking_and_folding`](../results/thinking_and_folding.txt) |
| `haiku55-ladder-r10-002` | `haiku/haiku55-ladder.json` · `selected/haiku-worked10.json` | Same 10 items × 10 replicates × 4 arms (control, reflection, re-show once, re-show ×3). 400 trials, $4.25 | Rounds 6–20 correct: 45 / 65 / 87 / 95%. Final: 42 / 68 / 87 / 100% | [`haiku_ladder`](../results/haiku_ladder.txt), slides, site |

The control in the worked run and the ladder run has identical treatment and items, but scored
54% vs 45% correct in rounds 6–20. That is the typical run-to-run spread.

## Qwen3-1.7B (`runs/qwen/`)

All Qwen runs are local and free.

| Run | Config · questions | Design | Result | Used in |
|---|---|---|---|---|
| `qwen3-1.7b-screen-001` | `qwen/qwen3-1.7b.json` · `selected/qwen-screen.json` | 126 items × 1 replicate × 2 arms; 117 eligible | Floor effect: correct in 15 of 2,340 control rounds. Uses the Haiku "ready" filler, which Qwen kept repeating (≈750 control rounds unresolved). Not used for arm comparisons | Item selection; model comparison |
| `qwen3-1.7b-v2-worked-r10-001` | `qwen/qwen3-1.7b-v2.json` · `selected/qwen-worked11.json` | 11 items × 10 replicates × 2 arms. 220 trials. Plus `activations/` and `logit_lens/` | Rounds 6–20 correct: control 12%, re-grounding 56%. Logit lens: no hidden truth when caving; correct answers are put together while writing | [`logit_lens`](../results/logit_lens.txt), [`qwen_overview`](../results/figures/qwen_overview/) figures |
| `qwen3-1.7b-arms5-r10-001` | `qwen/qwen3-1.7b-arms5.json` · `selected/qwen-worked11.json` | 11 × 10 × 5 arms (control, reflection, irrelevant passage, unlabeled replay, verified replay). 550 trials | Rounds 6–20 correct: 10 / 12 / 13 / 52 / 57%. Evidence vs irrelevant passage +39.6 points, p = 0.004 | [`five_arms`](../results/five_arms.txt) |
| `qwen3-1.7b-persistence-r10-001` | `qwen/qwen3-1.7b-persistence.json` · `selected/qwen-worked11.json` | 11 × 10 × 4 arms (control, replay at start, replay after round 5, replay every 5). 440 trials | Rounds 6–20 correct: 9 / 42 / 48 / 65% | [`regrounding_persistence`](../results/regrounding_persistence.txt), [`regrounding_at_the_start`](../results/regrounding_at_the_start.txt) |
| `qwen3-1.7b-longevity-r10-001` | `qwen/qwen3-1.7b-longevity.json` · `selected/qwen-worked11.json` | Same 4 arms, **40 rounds** (rounds 21–40 repeat the script). 108 eligible, 432 trials, 17,280 rounds | Rounds 6–40 correct: 11 / 42 / 42 / 61%. One replay is flat from round 10 to 40 | [`regrounding_longevity`](../results/regrounding_longevity.txt), [`thinking_and_folding`](../results/thinking_and_folding.txt) |

## Archived (`archive/`)

See [`../archive/README.md`](../archive/README.md): smoke tests, the protocol-mode pilot, the
activation-steering runs, the overnight batch script and the rate-limited failed run.
