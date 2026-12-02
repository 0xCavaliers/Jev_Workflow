"""Compare Spreadsheet strategy experiments by task ID, without model calls."""
import argparse
import json
from collections import Counter
from pathlib import Path


def read_run(directory):
    rows = {}
    for line in (directory / 'results.jsonl').read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            key = str(row['id'])
            if key in rows:
                raise ValueError(f'Duplicate task ID {key} in {directory}')
            rows[key] = row
    return rows


def failure_stage(row):
    if row.get('hard'):
        return 'passed'
    if row.get('strategy_status') == 'error':
        return 'strategy_pipeline_error'
    if row.get('exec_ok'):
        return 'output_mismatch_cause_unresolved'
    if row.get('phase') == 'timeout' or 'timeout' in row.get('fail_reason', '').lower():
        return 'timeout'
    if row.get('code_ok') is False or row.get('llm_ok') is False:
        return 'code_generation_error'
    return 'execution_or_setup_error'


def analyze(baseline_dir, experiment_dir):
    base, experiment = read_run(baseline_dir), read_run(experiment_dir)
    ids = sorted(base.keys() & experiment.keys())
    rows = []
    for key in ids:
        before, after = base[key], experiment[key]
        outcome = ('right' if before.get('hard') else 'wrong') + '_to_' + ('right' if after.get('hard') else 'wrong')
        choices = (after.get('strategy_decision') or {}).get('choices', [])
        rows.append({
            'id': key, 'baseline_hard': before.get('hard', 0), 'experiment_hard': after.get('hard', 0),
            'baseline_soft': before.get('soft', 0), 'experiment_soft': after.get('soft', 0),
            'outcome': outcome, 'jev_used': after.get('jev_used', False),
            'strategy_status': after.get('strategy_status', 'unknown'), 'choices': choices,
            'failure_stage': failure_stage(after), 'failure_reason': after.get('fail_reason', ''),
            'baseline_turns': before.get('n_turns'), 'experiment_turns': after.get('n_turns'),
        })
    n = len(ids)
    mean = lambda run, field: sum(run[i].get(field, 0) for i in ids) / n if n else None
    summary = {
        'aligned_count': n, 'baseline_only_ids': sorted(base.keys() - experiment.keys()),
        'experiment_only_ids': sorted(experiment.keys() - base.keys()),
        'baseline_hard': mean(base, 'hard'), 'experiment_hard': mean(experiment, 'hard'),
        'baseline_soft': mean(base, 'soft'), 'experiment_soft': mean(experiment, 'soft'),
        'outcomes': dict(Counter(r['outcome'] for r in rows)),
        'strategy_status': dict(Counter(r['strategy_status'] for r in rows)),
        'failure_stages': dict(Counter(r['failure_stage'] for r in rows)),
        'operators': dict(Counter(c['operator'] for r in rows for c in r['choices'])),
        'jev_used_count': sum(bool(r['jev_used']) for r in rows),
        'baseline_turns': dict(Counter(str(r['baseline_turns']) for r in rows)),
        'experiment_turns': dict(Counter(str(r['experiment_turns']) for r in rows)),
    }
    summary['subgroups'] = {}
    for used in (True, False):
        subset = [r for r in rows if bool(r['jev_used']) == used]
        summary['subgroups']['jev_used' if used else 'jev_not_used'] = {
            'count': len(subset),
            'baseline_correct': sum(r['baseline_hard'] for r in subset),
            'experiment_correct': sum(r['experiment_hard'] for r in subset),
        }
    return {'summary': summary, 'tasks': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.baseline, args.experiment)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    s = report['summary']
    text = ['# Spreadsheet strategy comparison', '',
            f"Aligned tasks: {s['aligned_count']}", '',
            f"Baseline hard/soft: {s['baseline_hard']} / {s['baseline_soft']}",
            f"Experiment hard/soft: {s['experiment_hard']} / {s['experiment_soft']}",
            f"Jev used: {s['jev_used_count']}", '',
            '## Counts', '', '```json', json.dumps(s, ensure_ascii=False, indent=2), '```', '',
            '## Per-task outcomes', '', '| ID | Baseline | Experiment | Jev | Operators | Failure stage |',
            '|---|---:|---:|---|---|---|']
    for r in report['tasks']:
        ops = ', '.join(c['operator'] for c in r['choices']) or '—'
        text.append(f"| {r['id']} | {r['baseline_hard']} | {r['experiment_hard']} | {r['jev_used']} | {ops} | {r['failure_stage']} |")
    text += ['', '## Interpretation limits', '',
             'Changed outcomes are associations, not causal Jev gains. Each run generates code independently; '
             'turn budgets, prompts and execution settings may differ. An output mismatch alone cannot identify '
             'whether extraction, operator selection or code implementation caused the error. '
             'Inspect strategy_decision.json, solution.py and case reports before assigning a cause.']
    (args.out_dir / 'comparison.md').write_text('\n'.join(text) + '\n')
    print(json.dumps(s, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
