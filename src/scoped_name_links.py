"""Link approved glossary entries to verified source spans."""
import csv
import json
import re

from auto_syntax import protected_spans


def load_scoped_rules(glossary, mapping):
    rules = json.loads(glossary.read_text(encoding='utf-8-sig'))['rules']
    with mapping.open(encoding='utf-8-sig', newline='') as stream:
        verified = {(row['occurrence_id'], row['english']): row['dataset'] for row in csv.DictReader(stream)}
    return rules, verified


def scoped_hints(task, occurrences, rules, verified, profile):
    if task['game'] != 'doloc' or not occurrences:
        return []
    english = task['english']
    datasets = {verified.get((row['source_id'], english)) for row in occurrences}
    if None in datasets:
        return []
    blocked = protected_spans(english, profile, include_visible_boundaries=True)
    hints = {}
    for rule in rules:
        scope = rule.get('scope')
        if (rule.get('status') != 'approved' or rule.get('sense') != 'character_name'
                or rule.get('game', 'Doloc Town') != 'Doloc Town'
                or (rule.get('dataset') and datasets != {rule['dataset']})):
            continue
        term = rule['term']
        if scope == 'speaker_prefix':
            match = re.match(r'^[ \t]*(' + re.escape(term) + r')[ \t]*:[ \t]*\S', english, re.IGNORECASE)
            if not match or datasets != {'dialogue'}:
                continue
            start, end = match.span(1)
        elif scope == 'exact_english':
            if english != rule.get('exact_english', term) or english != term:
                continue
            start, end = 0, len(english)
        else:
            continue
        if any(start < b and a < end for a, b, _ in blocked):
            continue
        hint = {'start': start, 'end': end, 'surface': english[start:end], 'type': 'CHARACTER',
                'kind': 'APPROVED_SPELLING', 'ko': rule['ko'],
                'rule_id': f'legacy-glossary:{scope}:{term}', 'scope': scope}
        if (start, end) in hints and hints[start, end]['ko'] != hint['ko']:
            raise ValueError('Conflicting scoped glossary spellings at the same source span')
        hints[start, end] = hint
    return list(hints.values())


def add_scoped_hints(task, hints):
    if not hints:
        return task
    names = list(task['name_candidates'])
    spellings = list(task['spelling_hints'])
    for hint in hints:
        span = (hint['start'], hint['end'])
        overlap = [item for item in spellings if item['start'] < span[1] and span[0] < item['end']]
        if any(item['kind'] == 'APPROVED_SPELLING' for item in overlap):
            continue
        spellings = [item for item in spellings if item not in overlap]
        spellings.append(hint)
        existing = [name for name in names if (name['start'], name['end']) == span]
        names = [name for name in names if name not in existing]
        names.append({key: hint[key] for key in ('start', 'end', 'surface', 'type')})
    return {**task, 'name_candidates': sorted(names, key=lambda item: (item['start'], item['end'])),
            'spelling_hints': sorted(spellings, key=lambda item: (item['start'], item['end']))}
