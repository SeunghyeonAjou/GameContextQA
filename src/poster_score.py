"""Compare one complete baseline with the existing outputs on the same source IDs."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from maintain_prepared_quality import audit
from prepare_classifier_input import load_jsonl
from retranslation_context import latest_decisions
from translation_workspace import DEFAULT_INPUT, Workspace


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--prepared-results', type=Path)
    parser.add_argument('--freeze', type=Path, help='folder containing frozen tasks, source mapping and profiles')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--state', type=Path, default=DEFAULT_INPUT.parent / 'work_translation_workspace')
    args = parser.parse_args()
    pairs = read_csv(args.input)
    conditions = [key for key in ('legacy_integrated_export_ko', 'initial_4module_ko', 'current_applied_ko')
                  if key in pairs[0]]
    prepared_identity = None
    if args.prepared_results:
        results = load_jsonl(args.prepared_results)
        by_task = {r['task_id']: r for r in results}
        if len(by_task) != len(results) or set(by_task) != {row['task_id'] for row in pairs}:
            parser.error('Prepared results must cover exactly the experiment task IDs')
        identities = {(r.get('benchmark_provider'), r.get('benchmark_model')) for r in results}
        if len(identities) != 1:
            parser.error('Prepared results must have exactly one provider and model')
        prepared_identity = identities.pop()
        conditions.append('prepared_run_ko')
        for row in pairs:
            prepared = by_task[row['task_id']]
            if prepared['english'] != row['english']:
                parser.error(f"Prepared result source mismatch at {row['task_id']}")
            row['prepared_run_ko'] = prepared['korean'] if prepared['status'] == 'restored' else ''
    if args.baseline:
        baseline = read_csv(args.baseline)
        by_id = {row['occurrence_id']: row for row in baseline}
        if len(by_id) != len(baseline) or set(by_id) != {row['occurrence_id'] for row in pairs}:
            parser.error('Baseline must cover exactly the experiment IDs')
        identity = {(row['provider'], row['model']) for row in baseline}
        if len(identity) != 1:
            parser.error('Baseline must have exactly one provider and model')
        provider, model = identity.pop()
        if prepared_identity and prepared_identity != (None, None) and prepared_identity != (provider, model):
            parser.error('Raw and prepared model IDs must match for a paired benchmark')
        condition = f'{provider}/{model}'
        conditions.append(condition)
        for row in pairs:
            other = by_id[row['occurrence_id']]
            if row['english'] != other['english']:
                parser.error(f"Source mismatch at {row['occurrence_id']}")
            row[condition] = other['korean']

    tasks, sources = [], []
    if args.freeze:
        frozen = {t['task_id']: t for t in load_jsonl(args.freeze / 'prepared_tasks.jsonl')}
        ids = {row['task_id']: row['occurrence_id'] for row in pairs}
        if len(ids) != len(pairs) or set(ids) != set(frozen):
            parser.error('Frozen evaluation expects the complete task set')
        profiles = json.loads((args.freeze / 'syntax_profiles.json').read_text(encoding='utf-8'))
        for row in pairs:
            task = frozen[row['task_id']]
            if task['english'] != row['english']:
                parser.error(f"Source mismatch at {row['task_id']}")
            tasks.append({**task, 'task_id': row['occurrence_id']})
        sources = [{**row, 'task_id': ids[row['task_id']]} for row in read_csv(args.freeze / 'occurrences.csv')
                   if row['task_id'] in ids]
    else:
        work = Workspace(DEFAULT_INPUT, args.state)
        profiles = work.profiles
        source_rows = {row['source_id']: row for row in work.rows if row['game'] == 'doloc'}
        with work.connect() as db:
            dictionary = work.dictionary(db)
            decisions = latest_decisions(db, work.added_decisions)
            for row in pairs:
                uid = row['occurrence_id']
                source = source_rows[uid]
                if source['english'] != row['english']:
                    parser.error(f'Source mismatch at {uid}')
                task = work.retranslation_task(work.tasks[source['task_id']], dictionary, decisions, None, None)
                tasks.append({**task, 'task_id': uid, 'source_uids': [source['row_uid']]})
                sources.append({**source, 'task_id': uid})

    detail, summary = [], {}
    for condition in conditions:
        results = [{**task, 'status': 'restored', 'korean': row[condition]}
                   for task, row in zip(tasks, pairs, strict=True) if row[condition].strip()]
        reports, _, _ = audit(tasks, sources, results, profiles=profiles)
        statuses = Counter(report['status'] for report in reports)
        reasons = Counter(reason for report in reports for reason in report['hard_errors'] + report['warnings'])
        game_status = {}
        for report in reports:
            game = game_status.setdefault(report['game'], {'tasks': Counter(), 'occurrences': Counter()})
            game['tasks'][report['status']] += 1
            game['occurrences'][report['status']] += len(report['source_ids'])
        summary[condition] = {'denominator': len(pairs), 'status': dict(statuses), 'reasons': dict(reasons),
                              'by_game': game_status}
        detail.extend({'condition': condition, **report} for report in reports)
    with args.output.open('x', encoding='utf-8') as output:
        json.dump({'summary': summary, 'rows': detail}, output, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
