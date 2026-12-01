"""Decide what spelling information is safe to attach to each source span."""
from collections import defaultdict
import hashlib
import json
import re

ARTICLE = re.compile(r'^(?:a|an|the)\s+', re.I)
JOIN = re.compile(r'\b(?:and|or)\b|[&;,]|\[\]', re.I)


def verified_article_boundary(mention, verified):
    surface = mention['mention']
    article = ARTICLE.match(surface)
    if not article or surface.casefold() in verified:
        return None
    start,end = mention['start'],mention['end']
    core_start = start+article.end()
    core = surface[article.end():]
    if core.casefold() not in verified:
        return None
    original = mention['english']
    if start and end<len(original) and original[start-1] in '"“' and original[end] in '"”':
        return None
    evidence = mention['evidence']
    determiner = next((e for e in evidence if e['source']=='spaCy_DEP'
                       and e['label']=='det' and e['span'][0]==start
                       and e['span'][1]<=core_start and core_start<=e['governor_start']<end),None)
    if not determiner:
        return None
    if not any(e['source']=='spaCy_DEP' and e['type']=='PROPER'
               and e['span'][0]==determiner['governor_start']
               and e['governor_pos'] in ('VERB','AUX','ADP') for e in evidence):
        return None
    return {'start':core_start,'end':end,'text':core,'reason':'verified_display_name_excludes_determiner'}


def recommendation_hold(mention, count, verified, *, syntax_only=False):
    """Use one model assessment and separately observed span/context evidence."""
    evidence = mention['evidence']
    if any(e['source']=='explicit_column' for e in evidence):
        return ''
    surface = mention['mention']
    original = mention['english']
    start,end = mention['start'],mention['end']
    model = [e for e in evidence if e['source'].startswith('spaCy_')]
    entity = next((e for e in model if e['source']=='spaCy_NER'
                   and e['span']==[start,end]),None)
    proper = [e for e in model if e['source']=='spaCy_POS' and e['label']=='PROPN']
    relations = [e for e in model if e['source']=='spaCy_DEP'
                 and e['type'] in ('PROPER','COMMON')
                 and e['governor_pos'] in ('VERB','AUX','ADP')]
    roles = {(e['governor_start'],e['label']) for e in relations}
    is_verified = surface.casefold() in verified
    quoted_title = (entity and entity['type']=='WORK' and start>0 and end<len(original)
                    and original[start-1] in '"“' and original[end] in '"”')
    if len(roles)>1:
        return 'multiple_external_nominal_roles'
    if not is_verified and not quoted_title:
        for separator in JOIN.finditer(surface):
            left = any(e['span'][1]<=start+separator.start() for e in proper)
            right = any(e['span'][0]>=start+separator.end() for e in proper)
            if left and right:
                return 'possible_joined_referents'
        if ARTICLE.match(surface) or any(
                e['source']=='spaCy_DEP' and e['label']=='det' and e['span'][0]==start for e in model):
            return 'unverified_leading_determiner'
        if any(surface.split(maxsplit=i)[-1].casefold() in verified
               for i in range(1,len(surface.split()))):
            return 'unverified_prefix_before_display_name'
        if proper and any(e['source']=='spaCy_POS' and e['label']=='NOUN'
                          and e['span'][0]==start for e in model):
            return 'unverified_nominal_prefix'
    if not proper or not any(c.isupper() for c in surface):
        return 'insufficient_name_form'
    if not syntax_only and not is_verified and not quoted_title and (not entity or count<2):
        return 'single_model_needs_context_corroboration'
    return ''


def scope_key(entry):
    return tuple(entry[field] for field in (
        'game', 'dataset', 'source_id', 'row_uid', 'source_hash', 'start', 'end'))


def occurrence_context(mention):
    evidence = mention['evidence']
    if any(e['source'] == 'explicit_column' and e['type'] in ('CHARACTER', 'LOCATION')
           for e in evidence):
        return 'verified_role', True
    relations = {e['type'] for e in evidence if e['source'] == 'spaCy_DEP'
                 and e['governor_pos'] in ('VERB', 'AUX', 'ADP')}
    entity = any(e['source'] == 'spaCy_NER' for e in evidence)
    if 'COMMON' in relations:
        return ('conflicting_usage', False) if entity or 'PROPER' in relations else ('ordinary', False)
    if 'PROPER' in relations:
        return 'name_context', entity
    if any(e['source'] == 'text_context' and e['label'] == 'label_prefix' for e in evidence):
        return 'label_context', False
    if any(e['source'] == 'row_shape' for e in evidence):
        return 'display_candidate', False
    return 'unresolved', False


def route_mentions(mentions, rules):
    approvals = {}
    for rule in rules.get('approved', []):
        key = scope_key(rule)
        if (key in approvals or not rule['source_id'].strip()
                or not rule['rule_id'].strip() or not rule['ko'].strip()):
            raise ValueError(f'Invalid or duplicate approved occurrence rule: {key}')
        approvals[key] = rule

    readings = {name.casefold(): value for name, value in rules.get('provisional_readings', {}).items()}
    verified = {name.strip().casefold() for name in rules.get('verified_display_names', []) if name.strip()}
    groups = defaultdict(set)
    examples = defaultdict(dict)
    contexts = []
    for mention in mentions:
        surface = mention['term'].casefold()
        kind, supported = occurrence_context(mention)
        contexts.append((surface, kind, supported))
        groups[surface, kind].add(mention['source_hash'])
        examples[surface].setdefault(kind,{'context':kind,'row_uid':mention['row_uid'],
                                          'start':mention['start'],'end':mention['end'],
                                          'english':mention['english']})

    for mention, (surface, kind, supported) in zip(mentions, contexts):
        count = len(groups[surface, kind])
        group = hashlib.sha256(json.dumps([surface, kind], ensure_ascii=False).encode('utf-8')).hexdigest()[:20]
        key = scope_key(mention)
        rule = approvals.pop(key, None)
        spelling = {}
        reading = readings.get(surface)
        hold = ''
        validated_span = None
        if rule:
            route, reason = 'APPROVED_SPELLING', 'explicit_occurrence_and_source_span_match'
            spelling = {'text': rule['ko'], 'language': 'ko', 'rule_id': rule['rule_id']}
        elif kind == 'ordinary':
            route, reason = 'NO_HINT', 'ordinary_nominal_context'
        elif mention['status'] == 'conflict' or kind == 'conflicting_usage':
            route, reason = 'PRIORITY_REVIEW', 'conflicting_occurrence_evidence'
        elif supported or kind == 'name_context':
            boundary = verified_article_boundary(mention,verified) if kind == 'name_context' else None
            if not boundary and not supported and count<2:
                route, reason = 'NO_HINT', 'insufficient_local_usage_evidence'
            else:
                checked = ({**mention,'start':boundary['start'],'mention':boundary['text']}
                           if boundary else mention)
                hold = recommendation_hold(checked,count,verified)
                if not hold and boundary:
                    validated_span = boundary
                    reading = readings.get(boundary['text'].casefold())
                if hold:
                    route, reason = 'NO_HINT', 'recommendation_validation_hold'
                elif isinstance(reading,str) and reading.strip():
                    route, reason = 'PROVISIONAL_SPELLING', 'locally_supported_usage_with_korean_reading'
                    spelling = {'text': reading.strip(), 'language': 'ko'}
                else:
                    route, reason = 'NO_HINT', 'korean_reading_unavailable'
        elif kind == 'label_context' and (count >= 2 or 'ordinary' in examples[surface]):
            route, reason = 'PRIORITY_REVIEW', 'repeated_or_ambiguous_label_usage'
        elif kind == 'display_candidate' and ('ordinary' in examples[surface]
                and {'name_context','verified_role'} & examples[surface].keys()):
            route, reason = 'PRIORITY_REVIEW', 'standalone_with_conflicting_usage_examples'
        else:
            route, reason = 'NO_HINT', 'insufficient_local_usage_evidence'
        mention.update(usage_group_id=group, usage_group_status=kind,
                       distinct_usage_texts=count, spelling_route=route, route_reason=reason,
                       recommendation_validation=hold,
                       validated_span=validated_span,
                       spelling=spelling, continue_without_hint=route in ('PRIORITY_REVIEW', 'NO_HINT'))
        if route == 'PRIORITY_REVIEW':
            mention['contrasting_uses'] = [sample for context,sample in examples[surface].items()
                                          if context!=kind]
        # The older evidence field is retained for consumers of run().
        mention['no_apply_decision'] = route != 'APPROVED_SPELLING'

    if approvals:
        raise ValueError(f'{len(approvals)} approved occurrence rule(s) did not match an extracted span')
