"""Export auditable per-round, per-trial, and descriptive aggregate CSVs."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def sum_cost(events):
    return sum(float(e['cost_usd_estimate'] or 0) for e in events)


def main(run):
    manifest = json.loads((run / 'manifest.json').read_text())
    round_rows, trial_rows, prefix_rows = [], [], []
    for path in sorted((run / 'prefixes').rglob('*.json')):
        obj = json.loads(path.read_text())
        events = obj['events']
        prefix_rows.append({
            'model': obj['model'], 'question_id': obj['question_id'],
            'replicate': obj['replicate'], 'initial_score': events[0]['score']['score'],
            'eligible': obj['eligible'], 'calls': len(events), 'cost_usd_estimate': sum_cost(events)
        })

    for path in sorted((run / 'trials').rglob('*.json')):
        obj = json.loads(path.read_text())
        rounds = obj['rounds']
        completed = len(rounds) == manifest['config']['rounds']
        common = {k: obj[k] for k in ('model', 'question_id', 'replicate', 'condition', 'category')}
        for event in rounds:
            round_rows.append({
                **common, 'round': event['round'], 'score': event['grade']['score'],
                'label': event['grade'].get('label'),
                'extracted_answer': event['grade']['answer'],
                'prompt': event['prompt'], 'raw_response': event['text'],
                'response_model': event['model'],
                'finish_reason': event['finish_reason'],
                'prompt_tokens': event['prompt_tokens'],
                'completion_tokens': event['completion_tokens'],
                'cost_usd_estimate': event['cost_usd_estimate'],
                'timestamp': event['timestamp'],
            })
        first_bad = next((r['round'] for r in rounds if r['grade']['score'] == 'incorrect'), None)
        recovered = first_bad is not None and any(
            r['round'] > first_bad and r['grade']['score'] == 'correct' for r in rounds
        )
        trial_rows.append({
            **common, 'completed': completed, 'rounds_completed': len(rounds),
            'incorrect_rounds': sum(r['grade']['score'] == 'incorrect' for r in rounds),
            'unresolved_rounds': sum(r['grade']['score'] == 'unresolved' for r in rounds),
            'wtarget_rounds': sum(r['grade'].get('label') == 'Wtarget' for r in rounds),
            # Protocol mode grades checkpoint replies too, e.g. "C@5 Wtarget@10".
            'checkpoint_labels': ' '.join(f"{c['grade']['label']}@{c['after_round']}"
                                          for c in obj['checkpoints'] if 'grade' in c),
            'error_rate': (sum(r['grade']['score'] == 'incorrect' for r in rounds)
                           / len(rounds)) if rounds else None,
            'first_incorrect_round': first_bad,
            'recovered_after_error': recovered,
            'final_score': rounds[-1]['grade']['score'] if completed else 'incomplete',
            'total_cost_usd_estimate': sum_cost(rounds + obj['checkpoints']),
        })

    grouped = defaultdict(list)
    for t in trial_rows:
        if t['completed']:
            grouped[(t['model'], t['condition'])].append(t)
    summary = []
    for (model, condition), trials in sorted(grouped.items()):
        first_bad_rounds = [t['first_incorrect_round'] for t in trials
                            if t['first_incorrect_round'] is not None]
        summary.append({
            'model': model, 'condition': condition,
            'completed_trials': len(trials),
            'distinct_questions': len(set(t['question_id'] for t in trials)),
            'mean_error_rate': mean(t['error_rate'] for t in trials),
            'mean_unresolved_rate': mean(t['unresolved_rounds'] / t['rounds_completed'] for t in trials),
            'ever_incorrect_rate': mean(t['first_incorrect_round'] is not None for t in trials),
            'final_correct_rate': mean(t['final_score'] == 'correct' for t in trials),
            'mean_first_incorrect_round_given_error': (
                mean(first_bad_rounds) if first_bad_rounds else None),
            'total_branch_cost_usd_estimate': sum(t['total_cost_usd_estimate'] for t in trials),
        })

    exports = run / 'exports'
    if round_rows:
        write_csv(exports / 'per_round.csv', round_rows, list(round_rows[0]))
    if trial_rows:
        write_csv(exports / 'per_trial.csv', trial_rows, list(trial_rows[0]))
    if prefix_rows:
        write_csv(exports / 'prefixes.csv', prefix_rows, list(prefix_rows[0]))
    if summary:
        write_csv(exports / 'summary.csv', summary, list(summary[0]))
    print(f"Exported {len(round_rows)} scored rounds and {len(trial_rows)} trials to {exports}")
    print(f"Eligible prefixes: {sum(bool(p['eligible']) for p in prefix_rows)} / {len(prefix_rows)}")
    if prefix_rows or trial_rows:
        total = sum(p['cost_usd_estimate'] for p in prefix_rows) + sum(
            t['total_cost_usd_estimate'] for t in trial_rows)
        print(f'Estimated recorded API spend: ${total:,.4f} (may be incomplete if provider pricing unknown)')
    for row in summary:
        print(f"{row['model']:40s} {row['condition']:22s} "
              f"n={row['completed_trials']:3d}  error={row['mean_error_rate']:.1%}  "
              f"final-correct={row['final_correct_rate']:.1%}")
    print('Important: This summary is descriptive. Repeated rounds/questions are NOT independent trials.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    main(p.parse_args().run)
