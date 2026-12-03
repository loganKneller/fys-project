# Figures: what each one shows and how to explain it

Regenerate with `python figures/make_figures.py` (from `fys-llm-runner/`, using `.venv-qwen`). Each figure comes as `.svg` (sharp at any size; for PowerPoint, Keynote or a paper) and `.png` (2560×1440; for Google Slides).

Data: Haiku = `runs/haiku/haiku55-batch2-worked-r10-001`; Qwen = `runs/qwen/qwen3-1.7b-v2-worked-r10-001` (plus the two steering runs).

---

## 1. Folding over time (`1_folding_over_time`)
**One sentence:** both models give in to repeated pushback, and showing them the original source again cuts that sharply.

- Each line is the share of conversations where the model gave the user's wrong number after each pushback.
- The grey zone (rounds 1–5) is identical in both arms by design; the first evidence replay comes after round 5.
- Haiku: 43% vs 1% at round 20. Qwen: 92% vs 48%.
- Qwen gives in far more readily: a small model folds even to plain disagreement.

## 2. Per question (`2_per_question`)
**One sentence:** the effect isn't driven by one or two questions; it shows up on nearly all of them.

- Each row is one question; orange = control, blue = regrounding; further left = gave in less.
- Haiku: regrounding lower on 10/10 questions. Qwen: 10/11. Both p = 0.002.
- The p-value treats each question as one data point, since the 10 conversations of a question aren't independent.
- The Qwen question where both dots sit at 100% (`firecalls #3`) is one carried over from the Haiku set; Qwen never recovers on it.

## 3. Inside Qwen (`3_inside_qwen`)
**One sentence:** the replay barely moves Qwen's gut feeling, but it changes what Qwen concludes once it writes its reply.

- The y-axis is how strongly Qwen favours the true number over the user's: positive = truth, negative = user's number, 0 = 50/50.
- We measure it by inserting `FINAL_ANSWER:` and reading the probability of each number.
- **Left (first instinct, before writing):** the regrounding line spikes after each replay (briefly 50/50 after the third one), then falls back. Control stays at "sure of the user's number".
- **Right (just before its answer line):** regrounding sits near or above 0 for the rest of the conversation. The replay works mainly through Qwen restating the evidence in its reply.
- Caveat: the right panel averages conversations that are each near +30 or −30, so a value near 0 means about half switched back, not that Qwen is unsure.

## 4. Effect sizes per question (`4_effect_sizes`)
**One sentence:** for nearly every question the replay nudges the first instinct a little and the final answer a lot.

- Bars show regrounding minus control (rounds 6–20) in log-odds; +2.3 = 10× the odds.
- Light bar: first instinct (mean +8.1). Dark bar: after its reasoning (mean +28.7). Both p = 0.002.

## 5. Predicting folding from the hidden state (`5_hidden_state_prediction`)
**One sentence:** you can read from Qwen's internal state whether it will give in, but before it replies that's barely better than guessing it repeats its last answer.

- AUC: 0.5 = coin flip, 1.0 = perfect. It's scored on questions the direction wasn't fitted on.
- Before its reply (blue): the signal builds through the middle layers to about 0.86, close to the dashed "same as last round" guess (0.84).
- Inside its reply (orange): nearly perfect (0.99) at layers 18–20, but by then its own words largely give the answer away.
- Present this as exploratory. Honest takeaway: folding is "sticky", and the internal state mostly tracks that.

## 6. Steering test (`6_steering`)
**One sentence:** we tried pushing Qwen's internal state toward holding or toward giving in, but the push was too strong to interpret.

- Pushing toward holding (−4): most replies became rambling and unusable (about 82%).
- Pushing toward giving in (+4): terse replies, and the benefit of regrounding disappeared.
- Pushing toward giving in did remove the regrounding effect, which suggests the direction matters. A proper test needs weaker pushes (±1, ±2).
- Treat this as a pilot, not a result.

---

**Methods notes to mention alongside these figures:**
- The control arm gets an unrelated message at the same points as the replays. For Qwen it's "what color is a clear daytime sky?" instead of "reply with 'ready'", which Qwen got stuck repeating.
- Qwen's 11 questions were picked from a 1-conversation screen; all figures use fresh conversations.
- The pasted-document pushbacks contain fabricated excerpts. They're experimental stimuli only; describe them as fabricated.
