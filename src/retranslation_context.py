"""Resolve the latest context judgments against a translation task's original spans."""
import csv
from collections import defaultdict
import json

from auto_syntax import protected_spans
from classify_related_context import CONTEXT_VERDICTS
from name_span_checks import name_span_issue


def load_added_decisions(path):
    by_source = defaultdict(dict)
    if path.is_file():
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                by_source[row['game'], row['row_uid']][int(row['start']), int(row['end'])] = (
                    row['candidate'], row['context_verdict']
                )
    return by_source


def latest_decisions(db, added):
    latest = defaultdict(dict)
    for game, payload in db.execute(
        "SELECT r.game,c.payload FROM context_results c JOIN context_runs r ON c.run_id=r.id "
        "WHERE r.state='complete' ORDER BY r.id"
    ):
        row = json.loads(payload)
        latest[game, row['row_uid']][row['start'], row['end']] = row['surface'], row['verdict']
    return {key: {**added.get(key, {}), **latest.get(key, {})} for key in added.keys() | latest.keys()}


def overlay(task, decisions, readings, profile):
    english, game = task['english'], task['game']
    relevant = defaultdict(set)
    for uid in task['source_uids']:
        for span, value in decisions.get((game, uid), {}).items():
            relevant[span].add(value)
    if not relevant:
        return task
    protected = protected_spans(english, profile, include_visible_boundaries=True)
    names = {(item['start'], item['end']): item for item in task['name_candidates']}
    hints = {(item['start'], item['end']): item for item in task['spelling_hints']}
    titles = []
    for span, verdicts in sorted(relevant.items()):
        start, end = span
        if (len(verdicts) != 1 or not 0 <= start < end <= len(english)
                or name_span_issue(english, start, end)
                or any(start < right and left < end for left, right, _ in protected)):
            continue
        surface, verdict = next(iter(verdicts))
        if english[start:end] != surface or verdict not in CONTEXT_VERDICTS:
            continue
        if hints.get(span, {}).get('kind') == 'APPROVED_SPELLING':
            continue
        if verdict in ('TITLE_OR_ROLE', 'ORDINARY', 'UNKNOWN'):
            names.pop(span, None)
            hints.pop(span, None)
            if verdict == 'TITLE_OR_ROLE':
                titles.append({'start': start, 'end': end, 'surface': surface})
            continue
        kind = 'CHARACTER' if verdict == 'CHARACTER_NAME' else 'UNKNOWN'
        if span not in names and any(start < b and a < end for a, b in names.keys() - relevant.keys()):
            continue
        name = {'start': start, 'end': end, 'surface': surface, 'type': kind}
        names[span] = name
        if kind != 'CHARACTER':
            if hints.get(span, {}).get('type') == 'CHARACTER':
                hints.pop(span)
            continue
        if span in hints:
            hints[span] = {**hints[span], 'type': kind}
        elif reading := readings.get(game, {}).get(surface.casefold()):
            if not any(start < b and a < end for a, b in hints):
                hints[span] = {**name, 'kind': 'PROVISIONAL_SPELLING',
                               'ko': reading, 'rule_id': 'latest-context-reading'}
    return {**task, 'name_candidates': [names[k] for k in sorted(names)],
            'spelling_hints': [hints[k] for k in sorted(hints)],
            **({'title_spans': titles} if titles else {})}
