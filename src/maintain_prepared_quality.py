"""Audit restored translations and produce a review queue without modifying them."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from auto_syntax import classify_text, protected_spans, strip_protected
from marker_reorder import parse_markup_token
from prepare_classifier_input import load_jsonl, preprocessing_profile, write_jsonl
from review_store import check_quality


def index_tasks(rows):
    indexed = {}
    for row in rows:
        uid = row['task_id']
        if uid in indexed:
            raise ValueError(f'Duplicate task ID: {uid}')
        indexed[uid] = row
    return indexed


LINEBREAKS = {'\r\n', '\n', '\r'}
UNTRANSLATED_NAME = 'untranslated_name_candidate_review'


def untranslated_name_candidates(task, korean, profile):
    if not korean.strip():
        return []
    visible = strip_protected(korean, profile)
    approved = {(h.get('surface'), h.get('start'), h.get('end')) for h in
                task.get('spelling_hints', ()) if h.get('kind', '').startswith('APPROVED_')
                and (h.get('preserve_english') is True or h.get('ko') == h.get('surface'))}
    return sorted({n['surface'] for n in task.get('name_candidates', ())
                   if len(n['surface'].strip()) >= 3 and n['surface'] in visible
                   and (n['surface'], n.get('start'), n.get('end')) not in approved})
ENGLISH_RUN = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*(?:[ \t]+[A-Za-z]+(?:['-][A-Za-z]+)*){4,}")
ARABIC_NUMBER = re.compile(r'(?<![A-Za-z0-9])\d+(?:\.\d+)?(?![A-Za-z0-9])')
ENGLISH_QUANTITY = re.compile(
    r'(?<![\w.,-])(\d+(?:\.\d+)?)[ \t]+(times?|seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b',
    re.IGNORECASE,
)
KOREAN_UNITS = {
    '번': 'time', '회': 'time', '초': 'second', '분': 'minute', '시간': 'hour',
    '일': 'day', '주': 'week', '개월': 'month', '달': 'month', '년': 'year',
}
KOREAN_QUANTITY = re.compile(
    r'(?<![\w.,-])(\d+(?:\.\d+)?|[가-힣]{1,5})[ \t]*'
    r'(시간|개월|번|회|초|분|일|주|달|년)(?=(?:에서|까지|마다|동안|만에|[을를은는이가에씩만])?(?!\w))'
)
NATIVE_ONES = ('', '한', '두', '세', '네', '다섯', '여섯', '일곱', '여덟', '아홉')
NATIVE_TENS = ('', '열', '스물', '서른', '마흔', '쉰', '예순', '일흔', '여든', '아흔')
SINO_ONES = ('', '일', '이', '삼', '사', '오', '육', '칠', '팔', '구')
KOREAN_NUMBERS = {
    NATIVE_TENS[n // 10] + NATIVE_ONES[n % 10]: str(n) for n in range(1, 100)
}
KOREAN_NUMBERS.update({
    (('' if n // 10 == 1 else SINO_ONES[n // 10]) + '십' if n >= 10 else '') + SINO_ONES[n % 10]: str(n)
    for n in range(1, 100)
})
KOREAN_NUMBERS['스무'] = '20'
LEGACY_POSITION_ERRORS = {
    'protected_token_sequence_mismatch', 'newline_count_mismatch',
    'bracket_delimiter_count_mismatch', 'angle_delimiter_count_mismatch',
}


def layout_segments(text, profile, policy):
    layout = set(profile.get('layout_tokens', ())) - LINEBREAKS
    if policy.get('structural_linebreaks'):
        layout.update(LINEBREAKS)
    segments, separators = [], []
    left, tokens = 0, []
    for start, end, token in protected_spans(text, profile):
        if token in layout:
            segments.append((left, start, tokens))
            separators.append(token)
            left, tokens = end, []
        elif token not in LINEBREAKS:
            tokens.append(token)
    segments.append((left, len(text), tokens))
    return segments, separators


def markup_pairs(text, profile, paired):
    stack, pairs, unmatched = [], defaultdict(list), []
    for start, end, token in protected_spans(text, profile):
        parsed = parse_markup_token(token)
        if not parsed or parsed[1:] not in paired:
            continue
        role, *kind = parsed
        if role == 'open':
            stack.append((tuple(kind), token, end))
        elif role == 'close':
            if stack and stack[-1][0] == tuple(kind):
                _, opening, left = stack.pop()
                parents = tuple(parent_open for _, parent_open, _ in stack)
                pairs[(opening, token, parents)].append((left, start))
            else:
                unmatched.append(token)
    unmatched.extend(token for _, token, _ in stack)
    return pairs, Counter(unmatched)


def segment_has_content(text, start, end, profile):
    chunk = text[start:end]
    for left, right, _ in reversed(protected_spans(chunk, profile)):
        chunk = chunk[:left] + chunk[right:]
    return any(char.isalnum() for char in chunk)


def movable_order(tokens, fixed, indexed_reorderable):
    return [
        token for token in tokens if token not in fixed and not parse_markup_token(token)
        and not (indexed_reorderable and re.fullmatch(r'\{\d+\}', token))
    ]


def comparable_quantities(text, korean):
    quantities = []
    remainder = Counter(ARABIC_NUMBER.findall(text))
    written = False
    pattern = KOREAN_QUANTITY if korean else ENGLISH_QUANTITY
    for match in pattern.finditer(text):
        number, unit = match.groups()
        if number in KOREAN_NUMBERS and korean:
            number = KOREAN_NUMBERS[number]
            written = True
        elif ARABIC_NUMBER.fullmatch(number):
            remainder[number] -= 1
        else:
            continue
        quantities.append((number, KOREAN_UNITS[unit] if korean else unit.lower().removesuffix('s')))
    return quantities, +remainder, written


def equivalent_written_quantities(english, korean, profile):
    layout = profile.get('layout_tokens', ())
    split = re.compile('(' + '|'.join(map(re.escape, layout)) + ')') if layout else None
    source = split.split(english) if split else [english]
    target = split.split(korean) if split else [korean]
    if source[1::2] != target[1::2]:
        return False
    recognized = False
    for en, ko in zip(source[::2], target[::2]):
        en_units, en_rest, _ = comparable_quantities(strip_protected(en, profile), False)
        ko_units, ko_rest, written = comparable_quantities(strip_protected(ko, profile), True)
        if en_units != ko_units or en_rest != ko_rest:
            return False
        recognized |= written
    return recognized


def recover_segment_matches(source, target, source_separators, target_separators):
    """Recover intact segments using unique protected tokens and both boundary edges."""
    def anchors(segments):
        locations = defaultdict(list)
        for index, (_, _, tokens) in enumerate(segments):
            for token in tokens:
                locations[token].append(index)
        return {token: indices[0] for token, indices in locations.items() if len(indices) == 1}

    source_anchors, target_anchors = anchors(source), anchors(target)
    links = Counter((i, target_anchors[token]) for token, i in source_anchors.items()
                    if token in target_anchors)
    source_links = Counter(i for i, _ in links)
    target_links = Counter(j for _, j in links)

    def edges(index, separators):
        return (separators[index - 1] if index else None,
                separators[index] if index < len(separators) else None)

    matches = [(i, j) for (i, j), count in links.items()
               if count >= 2 and source_links[i] == target_links[j] == 1
               and edges(i, source_separators) == edges(j, target_separators)]
    return {i: j for i, j in matches
            if all((i - other_i) * (j - other_j) >= 0 for other_i, other_j in matches)}


def position_checks(task, korean, profile, policy=None):
    policy = policy or {}
    english = task['english']
    source_segments, source_separators = layout_segments(english, profile, policy)
    target_segments, target_separators = layout_segments(korean, profile, policy)
    hard_errors, warnings, details = [], [], []
    uncertain_segments = set()
    hints = task['spelling_hints']
    source_tokens = [token for _, _, tokens in source_segments for token in tokens]
    target_tokens = [token for _, _, tokens in target_segments for token in tokens]
    if Counter(source_tokens) != Counter(target_tokens):
        hard_errors.append('protected_token_inventory_mismatch')
        details.append({'check': hard_errors[-1], 'missing': dict(Counter(source_tokens) - Counter(target_tokens)),
                        'extra': dict(Counter(target_tokens) - Counter(source_tokens))})
    if any(span['action'] == 'translate_inside' for span in classify_text(english, profile)):
        def unprotected_brackets(text):
            protected = [token for _, _, token in protected_spans(text, profile)]
            return tuple(text.count(char) - sum(token.count(char) for token in protected) for char in '[]')
        if unprotected_brackets(english) != unprotected_brackets(korean):
            hard_errors.append('visible_bracket_count_changed')
    fixed = set(policy.get('fixed_order_tokens', ()))
    for literal in policy.get('protected_literals', ()):
        pattern = re.compile(r'(?<![A-Za-z\d_])' + re.escape(literal) + r'(?![A-Za-z\d_])' if literal.isdigit()
                             else r'(?<!\w)' + re.escape(literal) + r'(?!\w)')
        if len(pattern.findall(english)) != len(pattern.findall(korean)):
            hard_errors.append('protected_literal_count_mismatch')
            details.append({'check': hard_errors[-1], 'literal': literal})
    if not policy.get('structural_linebreaks'):
        breaks = r'\r\n|\n|\r'
        if re.findall(breaks, english) != re.findall(breaks, korean):
            warnings.append('display_linebreak_change_review')
    aligned = source_separators == target_separators
    if not aligned:
        hard_errors.append('layout_separator_sequence_mismatch')
        details.append({'check': hard_errors[-1], 'source': source_separators, 'target': target_separators})
        matches = recover_segment_matches(source_segments, target_segments, source_separators, target_separators)
    else:
        matches = {i: i for i in range(len(source_segments))}
    if source_separators or target_separators:
        for i, j in matches.items():
            left, right, _ = source_segments[i]
            ko_left, ko_right, _ = target_segments[j]
            if segment_has_content(english, left, right, profile) != segment_has_content(
                korean, ko_left, ko_right, profile
            ):
                uncertain_segments.add(i)
                warnings.append('dialogue_segment_alignment_uncertain')
                details.append({'check': warnings[-1], 'segment': i + 1, 'source_span': [left, right],
                                'target_span': [ko_left, ko_right]})
    matches = {i: j for i, j in matches.items() if i not in uncertain_segments}
    if not aligned and matches:
        details.append({'check': 'independently_matched_segments',
                        'matches': [{'source_segment': i + 1, 'target_segment': j + 1}
                                    for i, j in sorted(matches.items())]})
    spelling = []
    for source_index, target_index in sorted(matches.items()):
        i = source_index + 1
        left, right, tokens = source_segments[source_index]
        ko_left, ko_right, ko_tokens = target_segments[target_index]
        if [t for t in tokens if t in fixed] != [t for t in ko_tokens if t in fixed]:
            hard_errors.append('fixed_token_order_mismatch')
            details.append({'check': hard_errors[-1], 'segment': i})
        if source_separators and Counter(tokens) != Counter(ko_tokens):
            hard_errors.append('protected_tokens_changed_within_segment')
            details.append({'check': hard_errors[-1], 'segment': i, 'source_span': [left, right],
                            'target_span': [ko_left, ko_right], 'source': tokens, 'target': ko_tokens})
        indexed_reorderable = policy.get('indexed_placeholders_reorderable', False)
        before = movable_order(tokens, fixed, indexed_reorderable)
        after = movable_order(ko_tokens, fixed, indexed_reorderable)
        if before != after and Counter(before) == Counter(after):
            warnings.append('unverified_token_order_change_review')
            details.append({'check': warnings[-1], 'segment': i, 'source': before, 'target': after})
        approved = Counter(h['ko'] for h in hints if h['kind'] == 'APPROVED_SPELLING'
                           and left <= h['start'] < h['end'] <= right)
        for hint in hints:
            if not left <= hint['start'] < hint['end'] <= right:
                continue
            found = korean[ko_left:ko_right].count(hint['ko'])
            spelling.append((hint, found > 0, i))
        for ko, expected in approved.items():
            found = korean[ko_left:ko_right].count(ko)
            if found < expected:
                hard_errors.append('approved_spelling_missing_in_scope')
                details.append({'check': hard_errors[-1], 'segment': i, 'expected_ko': ko,
                                'expected_count': expected, 'found_count': found})
    checked_hints = {id(hint) for hint, _, _ in spelling}
    for hint in hints:
        if id(hint) not in checked_hints:
            spelling.append((hint, None, None))
            warnings.append('spelling_scope_unresolved_review')
            details.append({'check': warnings[-1], 'surface': hint['surface'],
                            'source_span': [hint['start'], hint['end']]})
    paired = {parsed[1:] for token in source_tokens + target_tokens
              if (parsed := parse_markup_token(token)) and parsed[0] == 'close'}
    source_pairs, source_unmatched = markup_pairs(english, profile, paired)
    target_pairs, target_unmatched = markup_pairs(korean, profile, paired)
    if source_unmatched != target_unmatched or {k: len(v) for k, v in source_pairs.items()} != {
        k: len(v) for k, v in target_pairs.items()
    }:
        hard_errors.append('markup_pair_or_nesting_changed')
    for pair, spans in source_pairs.items():
        target_spans = target_pairs.get(pair, ())
        if len(spans) != len(target_spans):
            continue
        for index, ((left, right), (ko_left, ko_right)) in enumerate(zip(spans, target_spans), 1):
            source_content, target_content = english[left:right], korean[ko_left:ko_right]
            if source_content.strip() and not target_content.strip():
                hard_errors.append('empty_markup_scope')
            source_markers = Counter(token for _, _, token in protected_spans(source_content, profile)
                                     if token not in LINEBREAKS)
            target_markers = Counter(token for _, _, token in protected_spans(target_content, profile)
                                     if token not in LINEBREAKS)
            uncertain_pair = not any(
                source_segments[i][0] <= left <= right <= source_segments[i][1]
                and target_segments[j][0] <= ko_left <= ko_right <= target_segments[j][1]
                for i, j in matches.items()
            )
            copied = ' '.join(strip_protected(source_content, profile).split())
            target_visible = ' '.join(strip_protected(target_content, profile).split())
            if (not uncertain_pair and copied.casefold() == target_visible.casefold()
                    and len(re.findall(r"[A-Za-z]+(?:['’-][A-Za-z]+)*", copied)) >= 2):
                warnings.append('untranslated_markup_text_review')
                details.append({'check': warnings[-1], 'markup': pair, 'pair': index,
                                'source_content': source_content, 'target_content': target_content})
            if not uncertain_pair and source_markers != target_markers:
                warnings.append('protected_token_changed_markup_scope_review')
                details.append({'check': warnings[-1], 'markup': pair, 'pair': index,
                                'source_content': source_content, 'target_content': target_content})
            for hint in hints:
                if (not uncertain_pair and id(hint) in checked_hints and left <= hint['start'] < hint['end'] <= right
                        and hint['ko'] in korean and hint['ko'] not in target_content):
                    warnings.append('spelling_outside_original_markup_review')
                    details.append({'check': warnings[-1], 'markup': pair, 'pair': index, 'surface': hint['surface'],
                                    'expected_ko': hint['ko'], 'source_content': source_content,
                                    'target_content': target_content})
    return hard_errors, warnings, details, spelling


def audit(tasks, sources, results, policies=None, *, profiles=None):
    prepared = index_tasks(tasks)
    restored = index_tasks(results)
    unexpected = restored.keys() - prepared.keys()
    if unexpected:
        raise ValueError(f'Unexpected translation task IDs: {len(unexpected)}')
    by_game = defaultdict(list)
    linked = defaultdict(list)
    seen = set()
    for row in sources:
        key = (row['game'], row['row_uid'])
        if key in seen:
            raise ValueError(f'Duplicate source row: {key}')
        seen.add(key)
        by_game[row['game']].append(row)
        if row['route'] == 'TRANSLATE':
            task = prepared.get(row['task_id'])
            if not task or any(row[field] != task[field] for field in ('game', 'dataset', 'english')):
                raise ValueError(f'Invalid source-to-task link: {key}')
            linked[row['task_id']].append(row)
        elif row['route'] not in ('KEEP_SOURCE', 'SYNTAX_REVIEW') or row['task_id']:
            raise ValueError(f'Unexpected source route: {key}')
    if profiles is None:
        profiles = {game: preprocessing_profile(game, rows, {}) for game, rows in by_game.items()}
    findings, spelling_stats = {}, defaultdict(Counter)
    for uid, task in prepared.items():
        if not linked[uid] or Counter(task['source_uids']) != Counter(r['row_uid'] for r in linked[uid]):
            raise ValueError(f'Task source rows do not match: {uid}')
        result = restored.get(uid)
        finding = {'task_id': uid, 'game': task['game'], 'dataset': task['dataset'],
                   'english': task['english'], 'source_uids': task['source_uids'],
                   'source_ids': [r['source_id'] for r in linked[uid]], 'korean': None,
                   'hard_errors': [], 'warnings': []}
        findings[uid] = finding
        if result is None:
            finding['status'] = 'PENDING_TRANSLATION'
            continue
        if any(result.get(field) != task[field] for field in task):
            raise ValueError(f'Result does not match the prepared task: {uid}')
        if result.get('status') == 'review':
            finding['status'] = 'TRANSLATION_REVIEW'
            finding['translation_issue'] = result.get('issues', result.get('planning_issue'))
            continue
        if result.get('status') != 'restored' or not isinstance(result.get('korean'), str):
            raise ValueError(f'Unexpected translation result: {uid}')
        ko = result['korean']
        quality = check_quality(task['english'], ko, profiles[task['game']])
        errors = [error for error in quality['hard_errors'] if error not in LEGACY_POSITION_ERRORS
                  and not error.startswith(('color_', 'bracket_'))]
        warnings = quality['warnings']
        if 'numeric_literal_difference_review' in warnings and equivalent_written_quantities(
            task['english'], ko, profiles[task['game']]
        ):
            warnings.remove('numeric_literal_difference_review')
        position_errors, position_warnings, position_findings, scoped_spellings = position_checks(
            task, ko, profiles[task['game']], (policies or {}).get(task['game'])
        )
        errors.extend(position_errors)
        warnings.extend(position_warnings)
        if remaining_names := untranslated_name_candidates(task, ko, profiles[task['game']]):
            warnings.append(UNTRANSLATED_NAME)
            finding['untranslated_name_candidates'] = remaining_names
        if position_findings:
            finding['position_findings'] = position_findings
        if task['english'] == ko and re.search(r'[A-Za-z]', task['english']):
            warnings.append('identical_to_english_review')
        elif re.search(r'[가-힣]', ko):
            profile = profiles[task['game']]
            source_text = strip_protected(task['english'], profile).casefold()
            target_text = strip_protected(ko, profile)
            copied = list(dict.fromkeys(
                match.group() for match in ENGLISH_RUN.finditer(target_text)
                if re.search(r'(?<![a-z])' + re.escape(match.group().casefold()) + r'(?![a-z])', source_text)
            ))
            if copied:
                warnings.append('untranslated_english_fragment_review')
                finding['untranslated_fragments'] = copied
        for hint, present, segment in scoped_spellings:
            key = (task['game'], hint['surface'].casefold(), hint['ko'], hint['kind'])
            spelling_stats[key]['checked'] += 1
            spelling_stats[key]['unresolved' if present is None else 'present' if present else 'absent'] += 1
            if present is not True:
                issue = {'kind': hint['kind'], 'surface': hint['surface'], 'expected_ko': hint['ko'],
                         'start': hint['start'], 'end': hint['end'], 'segment': segment}
                finding.setdefault('spelling_findings', []).append(issue)
        status = 'STRUCTURE_OR_APPROVAL_REVIEW' if errors else 'CONTENT_REVIEW' if warnings else 'CHECKS_PASSED'
        finding.update(korean=ko, status=status, hard_errors=sorted(set(errors)), warnings=sorted(set(warnings)))

    source_findings = []
    for source in sources:
        finding = findings.get(source['task_id'])
        if finding is None:
            finding = {'status': source['route'], 'korean': None}
        source_findings.append({**source, 'quality_status': finding['status'], 'candidate_ko': finding['korean']})
    spelling = [{'game': key[0], 'surface': key[1], 'expected_ko': key[2], 'kind': key[3],
                 'checked': counts['checked'], 'present': counts['present'], 'absent': counts['absent'],
                 'unresolved': counts['unresolved']}
                for key, counts in sorted(spelling_stats.items())]
    return list(findings.values()), source_findings, spelling


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', type=Path, required=True)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--protection-policy', type=Path, help='per-game JSON overrides for confirmed grammar')
    args = parser.parse_args()
    policies = json.loads(args.protection_policy.read_text(encoding='utf-8-sig')) if args.protection_policy else {}
    tasks, sources, spelling = audit(load_jsonl(args.tasks), load_jsonl(args.sources), load_jsonl(args.results), policies)
    priority = {'STRUCTURE_OR_APPROVAL_REVIEW': 0, 'TRANSLATION_REVIEW': 1, 'CONTENT_REVIEW': 2}
    queue = sorted((t for t in tasks if t['status'] in priority), key=lambda t: priority[t['status']])
    queue += [row for row in sources if row['quality_status'] == 'SYNTAX_REVIEW']
    summary = {}
    for game in sorted({r['game'] for r in sources}):
        summary[game] = {
            'tasks': dict(Counter(t['status'] for t in tasks if t['game'] == game)),
            'source_rows': dict(Counter(r['quality_status'] for r in sources if r['game'] == game)),
            'automatic_findings': dict(Counter(
                issue for task in tasks if task['game'] == game
                for issue in task['hard_errors'] + task['warnings']
            )),
        }
    args.output.mkdir()
    write_jsonl(args.output / 'task_checks.jsonl', tasks)
    write_jsonl(args.output / 'source_checks.jsonl', sources)
    write_jsonl(args.output / 'review_queue.jsonl', queue)
    write_jsonl(args.output / 'spelling_checks.jsonl', spelling)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
