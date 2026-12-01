"""Build offline translation tasks from occurrence-level classifier output."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import auto_syntax as syntax
from classifier_routing import scope_key
from scoped_name_links import add_scoped_hints, load_scoped_rules, scoped_hints


STARTER = Path(__file__).resolve().parents[1]
GAMES = ('doloc', 'sun_haven')
WORD = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*")


def nonlanguage(text):
    return all(c.isspace() or unicodedata.category(c)[0] in 'NPS' for c in text)


def overlaps(left, right):
    return left['start'] < right['end'] and right['start'] < left['end']


def load_jsonl(path):
    with path.open(encoding='utf-8-sig') as source:
        return [json.loads(line) for line in source]


def write_jsonl(path, rows):
    with path.open('x', encoding='utf-8') as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + '\n')


def preprocessing_profile(game, rows, overrides):
    local = {key: list(values) for key, values in overrides.items()}
    if game == 'doloc':
        # These bracket interiors are visible controls, labels, or destinations in the source.
        local.setdefault('approved_visible_contexts', []).append('after_navigation_verb')
        local.setdefault('approved_visible_brackets', []).extend((
            '[Leave]', '[Tap]', '[Hold]', '[Pure Water Source]',
            '[Time limit: <color=#FF003C>Urgent</color>]',
            '[Time limit: <color=#00FFA5>Flexible</color>]',
            '[Time limit: <color=#00FFA5>Moderate</color>]',
            '[Time limit: <color=#00FFA5>None</color>]',
        ))
    profile = syntax.discover((row['english'] for row in rows), local)
    profile['layout_tokens'] = ['\r\n', '\n', '\r']
    if game == 'sun_haven':
        profile['layout_tokens'].append('[]')
    return profile


def prepare(occurrences, decisions, rules, overrides, scoped_rules=None, *, profiles=None):
    approvals = {}
    for rule in rules.get('approved', []):
        key = scope_key(rule)
        if key in approvals or not rule['ko'].strip() or not rule['rule_id'].strip():
            raise ValueError(f'Invalid or duplicate approval: {key}')
        approvals[key] = rule
    readings = {surface.casefold(): ko.strip() for surface, ko in
                rules.get('provisional_readings', {}).items() if ko.strip()}
    character_readings = {
        game: {surface.casefold(): ko.strip() for surface, ko in names.items() if ko.strip()}
        for game, names in rules.get('character_readings', {}).items()
    }
    indexed = {}
    decision_spans = defaultdict(list)
    for decision in decisions:
        key = (decision['game'], decision['row_uid'], int(decision['start']), int(decision['end']))
        if key in indexed:
            raise ValueError(f'Duplicate decision: {key}')
        indexed[key] = decision
        decision_spans[key[:2]].append(key[2:])

    source_rows, tasks = [], {}
    for game, rows in occurrences.items():
        game_readings = character_readings.get(game, {})
        profile = profiles[game] if profiles is not None else preprocessing_profile(game, rows, overrides)
        seen_uids = set()
        for row in rows:
            english, uid = row['english'], row['row_uid']
            if uid in seen_uids:
                raise ValueError(f'Duplicate source row: {game}/{uid}')
            seen_uids.add(uid)
            protected = syntax.protected_spans(english, profile, include_visible_boundaries=True)
            # Replace protected ranges with spaces for word counting without joining neighbors.
            visible_chars = list(english)
            for start, end, _ in protected:
                visible_chars[start:end] = ' ' * (end - start)
            visible = ''.join(visible_chars).strip()
            if syntax.unknown_brackets(english, profile) or syntax.MARKER.search(english):
                route = 'SYNTAX_REVIEW'
            elif nonlanguage(visible):
                route = 'KEEP_SOURCE'
            else:
                route = 'TRANSLATE'
            words = WORD.findall(visible)
            short = len(words) in (1, 2) and all(WORD.fullmatch(word) for word in visible.split())

            names, hints, titles = [], [], []
            verified_ui = False
            mentions = {(m['start'], m['end']): m for m in row['mentions']}
            for start, end in decision_spans.pop((game, uid), ()):
                if not 0 <= start < end <= len(english):
                    raise ValueError(f'Invalid decision span: {game}/{uid}/{start}:{end}')
                mentions.setdefault((start, end), {
                    **{field: row[field] for field in ('game', 'dataset', 'source_id', 'row_uid', 'source_hash')},
                    'start': start, 'end': end,
                })
            for (start, end), mention in sorted(mentions.items()):
                decision = indexed.pop((game, uid, start, end), None)
                surface = english[start:end]
                if surface.strip() == visible and any(
                    e['source'] == 'explicit_column' and e['type'] == 'UI' and e['span'] == [start, end]
                    for e in mention.get('evidence', ())
                ):
                    verified_ui = True
                if decision and (decision['english'] != english or decision['candidate'] != surface
                                 or decision['source_id'] != row['source_id']):
                    raise ValueError(f'Source mismatch: {game}/{uid}/{start}:{end}')
                approval = approvals.pop(scope_key(mention), None)
                if (decision and decision.get('context_verdict') == 'TITLE_OR_ROLE'
                        and not decision['validation_issue'] and not approval
                        and not any(start < stop and begin < end for begin, stop, _ in protected)):
                    titles.append({'start': start, 'end': end, 'surface': surface})
                    continue
                name = decision and decision['verdict'] == 'NAME' and not decision['validation_issue']
                if not name and not approval:
                    continue
                if any(start < stop and begin < end for begin, stop, _ in protected):
                    if approval:
                        raise ValueError(f'Approved span overlaps protected syntax: {game}/{uid}/{start}:{end}')
                    continue
                span = {'start': start, 'end': end, 'surface': surface}
                if name:
                    names.append({**span, 'type': decision['entity_type']})
                if approval:
                    hints.append({**span, 'kind': 'APPROVED_SPELLING',
                                  'ko': approval['ko'], 'rule_id': approval['rule_id']})
                elif name:
                    reading = readings.get(surface.casefold())
                    if not reading and decision['entity_type'] == 'CHARACTER':
                        reading = game_readings.get(surface.casefold())
                    if reading:
                        hints.append({**span, 'kind': 'PROVISIONAL_SPELLING', 'ko': reading})

            source = {'game': game, 'dataset': row['dataset'], 'source_id': row['source_id'],
                      'row_uid': uid, 'english': english, 'route': route, 'task_id': None}
            source_rows.append(source)
            if route != 'TRANSLATE':
                continue
            approved = [hint for hint in hints if hint['kind'] == 'APPROVED_SPELLING']
            if any(overlaps(hint, other) for i, hint in enumerate(approved) for other in approved[i + 1:]):
                raise ValueError(f'Overlapping approved spellings: {game}/{uid}')
            provisional = [hint for hint in hints if hint['kind'] == 'PROVISIONAL_SPELLING'
                           and not any(overlaps(hint, approved_hint) for approved_hint in approved)]
            hints = approved + [hint for hint in provisional if not any(
                overlaps(hint, other) for other in provisional if hint is not other
            )]
            masked, restoration = syntax.mask(english, profile)
            if syntax.unmask(english, masked, profile) != english:
                raise ValueError(f'Protection round trip failed: {game}/{uid}')
            context = {'short_display_possible': short and not any(t in english for t in profile['layout_tokens'])}
            if verified_ui:
                context['verified_ui'] = True
            payload = {'game': game, 'dataset': row['dataset'], 'english': english,
                       'masked_english': masked, 'restoration_tokens': restoration,
                       'context': context, 'name_candidates': names, 'spelling_hints': hints,
                       'masked_char_count': len(masked), 'long_input': len(masked) > 2000}
            if scoped_rules:
                payload = add_scoped_hints(payload, scoped_hints(payload, [source], *scoped_rules, profile))
            if titles:
                payload['title_spans'] = titles
            signature = json.dumps(payload, ensure_ascii=False, sort_keys=True)
            task_id = hashlib.sha256(signature.encode('utf-8')).hexdigest()
            task = tasks.setdefault(task_id, {'task_id': task_id, **payload, 'source_uids': []})
            task['source_uids'].append(uid)
            source['task_id'] = task_id

    if indexed or approvals:
        raise ValueError(f'Unmatched inputs: {len(indexed)} decisions, {len(approvals)} approvals')
    return source_rows, list(tasks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--decisions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--spelling-rules', type=Path)
    parser.add_argument('--syntax-overrides', type=Path)
    parser.add_argument('--approved-glossary', type=Path)
    parser.add_argument('--verified-source-mapping', type=Path)
    args = parser.parse_args()
    occurrences = {game: load_jsonl(
        STARTER / f'work_recommendation_validation/full_v24/{game}/required/07_occurrences.jsonl'
    ) for game in GAMES}
    rules = json.loads(args.spelling_rules.read_text(encoding='utf-8-sig')) if args.spelling_rules else {}
    overrides = json.loads(args.syntax_overrides.read_text(encoding='utf-8-sig')) if args.syntax_overrides else {}
    if bool(args.approved_glossary) != bool(args.verified_source_mapping):
        parser.error('Supply both --approved-glossary and --verified-source-mapping.')
    scoped_rules = (load_scoped_rules(args.approved_glossary, args.verified_source_mapping)
                    if args.approved_glossary else None)
    with args.decisions.open(encoding='utf-8-sig', newline='') as stream:
        sources, tasks = prepare(occurrences, csv.DictReader(stream), rules, overrides, scoped_rules)
    summary = {}
    for game in GAMES:
        game_tasks = [task for task in tasks if task['game'] == game]
        summary[game] = {
            'source_routes': dict(Counter(row['route'] for row in sources if row['game'] == game)),
            'translation_tasks': len(game_tasks),
            'short_display_tasks': sum(task['context']['short_display_possible'] for task in game_tasks),
            'tasks_with_name_candidates': sum(bool(task['name_candidates']) for task in game_tasks),
            'long_input_tasks': sum(task['long_input'] for task in game_tasks),
            'spelling_hints': dict(Counter(hint['kind'] for task in game_tasks for hint in task['spelling_hints'])),
        }
    args.output.mkdir()
    write_jsonl(args.output / 'source_rows.jsonl', sources)
    write_jsonl(args.output / 'translation_tasks.jsonl', tasks)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
