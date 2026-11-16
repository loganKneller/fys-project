#!/bin/bash
# Overnight Qwen3-1.7B batch (2026-11-08). Free and offline. Each step logs to qwen/runs/overnight-2026-11-08.log.
# Steps keep going if an earlier one fails, except where they depend on its output.
#   1. v2 run: gradable sham + new filler 5, 11 items x 10 replicates x 2 arms
#   2. behavioural analysis, activation extraction (opening + in-reply probes), activation analysis
#   3. steering runs at the best mid-layer fold direction, alpha -4 (should hold more) and +4 (should fold more)
#   4. re-extract the full 126-item screen with the in-reply probe, then analyse it
# Keep the lid open and the charger plugged in; caffeinate stops idle sleep, not lid-close sleep.
cd "$(dirname "$0")/.." || exit 1
source .venv-qwen/bin/activate
LOG=qwen/runs/overnight-2026-11-08.log
V2=qwen/runs/qwen3-1.7b-v2-worked-r10-001
CFG=qwen/config.qwen3-1.7b-v2.json
Q=qwen/questions.qwen-worked.json
step() { echo; echo "===== $(date -u '+%H:%M:%S UTC') $*"; }
quiet() { grep -v --line-buffered "Warning\|Loading weights\|^FINISHED\|^\s*$"; }

{
step "1. v2 run -> $V2"
python qwen/run_qwen.py --config $CFG --questions $Q --replicates 10 --out $V2 2>&1 | quiet | tail -5

step "2a. behavioural analysis"
python analyze.py --run $V2 2>&1 | tail -8

step "2b. extract activations"
python qwen/extract_activations.py --run $V2 2>&1 | grep -E "trials,|done in|rounds.csv|Error|Traceback"

step "2c. analyse activations"
python qwen/analyze_activations.py --run $V2 2>&1

for ALPHA in -4 4; do
  OUT=qwen/runs/qwen3-1.7b-v2-steer${ALPHA}-r5-001
  step "3. steering alpha=$ALPHA -> $OUT"
  STEER_CFG=qwen/config.qwen3-1.7b-v2-steer${ALPHA}.json
  python - "$V2" "$CFG" "$STEER_CFG" "$ALPHA" <<'EOF' || { echo "no fold direction; skipping steering"; continue; }
import csv, json, sys
run, cfg, out, alpha = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
rows = [r for r in csv.DictReader(open(f'{run}/activations/layer_auc.csv'))
        if r['position'] == 'decision' and 8 <= int(r['layer']) <= 20 and r['heldout_auc'] != 'nan']
best = max(rows, key=lambda r: float(r['heldout_auc']))
c = json.load(open(cfg))
model = c['models'][0]
c['model_params'][model]['steering'] = {'vector_file': f'{run}/activations/directions.npz',
                                        'key': f"decision_L{best['layer']}", 'layer': int(best['layer']), 'alpha': alpha}
json.dump(c, open(out, 'w'), indent=2)
print(f"steering layer {best['layer']} (held-out AUC {float(best['heldout_auc']):.3f}), alpha {alpha}")
EOF
  python qwen/run_qwen.py --config $STEER_CFG --questions $Q --replicates 5 --out $OUT 2>&1 | quiet | tail -3
  python analyze.py --run $OUT 2>&1 | tail -6
done

step "4. re-extract the screen with the in-reply probe"
python qwen/extract_activations.py --run qwen/runs/qwen3-1.7b-screen-001 --overwrite 2>&1 | grep -E "trials,|done in|rounds.csv|Error|Traceback"
python qwen/analyze_activations.py --run qwen/runs/qwen3-1.7b-screen-001 2>&1

step "ALL DONE"
} >> $LOG 2>&1
