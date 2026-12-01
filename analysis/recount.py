"""Recount public benchmark metrics from locally supplied score and input files."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import unicodedata

from reference_similarity import profile, similarity

STRUCTURE_ERRORS = frozenset({
    'protected_token_inventory_mismatch', 'layout_separator_sequence_mismatch',
    'protected_tokens_changed_within_segment', 'fixed_token_order_mismatch',
    'markup_pair_or_nesting_changed', 'empty_markup_scope', 'visible_bracket_count_changed',
    'protected_literal_count_mismatch', 'bracket_delimiter_count_mismatch',
    'angle_delimiter_count_mismatch',
})


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def evaluated_rows(path, condition, tasks):
    data = json.loads(path.read_text(encoding='utf-8'))
    rows = {}
    for row in data['rows']:
        if row['condition'] != condition:
            continue
        uid = row['task_id']
        if uid in rows or uid not in tasks or (row['game'], row['english']) != (
            tasks[uid]['game'], tasks[uid]['english']
        ):
            raise ValueError(f'Task ID, game or source mismatch: {uid}')
        rows[uid] = row
    if rows.keys() != tasks.keys():
        raise ValueError(f'{path.name} does not cover every frozen task')
    return rows


def recount(rows, tasks, references):
    counts = defaultdict(Counter)
    for uid, row in rows.items():
        task = tasks[uid]
        ko = row['korean'] or ''
        translated = bool(ko.strip())
        entries = []
        if task['restoration_tokens']:
            entries.append(('structure', 100 if translated and not
                            STRUCTURE_ERRORS.intersection(row['hard_errors']) else 0))
        if hints := task['spelling_hints']:
            text = unicodedata.normalize('NFC', ko)
            hits = translated and all(unicodedata.normalize('NFC', h['ko']) in text for h in hints)
            entries.append(('hint_literal', 100 if hits else 0))
        for sid in row['source_ids']:
            ref = references.get((row['game'], sid))
            if ref and ref['english'].split() == row['english'].split():
                entries.append(('reference_char_f2', similarity(ref['profile'], ko)[0] if translated else 0))
        for metric, value in entries:
            for game in ('all', row['game']):
                c = counts[game, metric]
                c['denominator'] += 1
                c['translated'] += translated
                c['sum'] += value
    for (game, metric), c in sorted(counts.items()):
        yield dict(game=game, metric=metric, denominator=c['denominator'],
                   translated=c['translated'], missing=c['denominator']-c['translated'],
                   including_missing=round(c['sum']/c['denominator'],4),
                   excluding_missing=round(c['sum']/c['translated'],4) if c['translated'] else '')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', type=Path, required=True)
    parser.add_argument('--scores', type=Path, nargs='+', required=True)
    parser.add_argument('--references', type=Path,
                        help='Optional CSV with game,source_id,english,reference_ko')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.tasks.open(encoding='utf-8-sig') as stream:
        tasks = {t['task_id']: t for t in map(json.loads, stream)}
    refs = {}
    if args.references:
        for row in read_csv(args.references):
            key = row['game'], row['source_id']
            if key in refs or not row['reference_ko'].strip():
                raise ValueError(f'Duplicate or empty reference: {key}')
            refs[key] = {**row,'profile':profile(row['reference_ko'])}
    output = []
    for path in args.scores:
        condition = 'google-protected/nmt' if path.name.startswith('google_') else 'prepared_run_ko'
        rows = evaluated_rows(path, condition, tasks)
        output.extend(dict(file=path.name, **r) for r in recount(rows, tasks, refs))
    if not output:
        parser.error('No evaluable rows')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)


if __name__=='__main__':
    main()
