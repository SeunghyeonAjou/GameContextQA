#!/usr/bin/env python3
"""Corpus-driven markup/placeholder discovery with conservative uncertainty handling.

No Korean references are ever read by this module. The same module can be used
on another game's extracted English strings. Standard library only.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import json
import re

BRACKET = re.compile(r'\[[^\[\]\r\n]{1,160}\]')
GENERIC = re.compile(r'<[^<>\r\n]+>|\{[^{}\r\n]+\}|%(?:\d+\$)?[-+ #0]*\d*(?:\.\d+)?[sdfiuXx]|\\[nrt]', re.I)
MARKER = re.compile(r'⟦P\d{3,}⟧')
TAG = re.compile(r'^(?P<close>/)?(?P<name>[A-Za-z_][A-Za-z0-9_.:-]*)(?P<attributes>(?:\s+|=)[^\[\]]+?)?(?P<selfclose>/)?$')
VARIABLE_INNER = re.compile(r'\{[^{}\r\n]+\}|%(?:\d+\$)?[-+ #0]*\d*(?:\.\d+)?[sdfiuXx]', re.I)


def _tag(token):
    m = TAG.fullmatch(token[1:-1])
    if not m: return None
    return {'name':m.group('name').lower(), 'closing':bool(m.group('close')),
            'selfclosing':bool(m.group('selfclose')), 'attrs':m.group('attributes') or ''}


def _wrapped_variables(token):
    inner=token[1:-1]
    matches=list(VARIABLE_INNER.finditer(inner))
    if not matches:return False
    remainder=VARIABLE_INNER.sub('',inner)
    return bool(re.fullmatch(r'[\s\d/+:|,.*-]*',remainder))


def discover(texts,overrides=None):
    """Infer *syntax*, not semantic correctness. English-only evidence."""
    overrides=overrides or {}
    allowed={'approved_visible_brackets','approved_protected_brackets','approved_visible_contexts','blocked_tags'}
    if set(overrides)-allowed:raise ValueError('Unknown override keys: '+str(set(overrides)-allowed))
    for k in allowed:
        if k in overrides and (not isinstance(overrides[k],list) or not all(isinstance(x,str) for x in overrides[k])):
            raise ValueError('Override '+k+' must be list of literal strings')
    stats=defaultdict(lambda:Counter())
    evidence=defaultdict(list)
    selfclosers=Counter()
    unknown=Counter()
    distinct_seen=0
    for src in dict.fromkeys(texts):
        if not src:continue
        distinct_seen+=1
        tokens=list(BRACKET.finditer(src))
        for m in tokens:
            token=m.group();t=_tag(token)
            if not t:
                unknown[token]+=1;continue
            name=t['name']; role='close' if t['closing'] else ('selfclose' if t['selfclosing'] else 'open')
            stats[name][role]+=1
            if t['selfclosing']:selfclosers[name]+=1
            if len(evidence[name])<3:evidence[name].append(src[:220])
    blocked={x.lower() for x in overrides.get('blocked_tags',[])}
    paired=sorted(k for k,v in stats.items() if v['open'] and v['close'] and k not in blocked)
    selfclosing=sorted(k for k,v in stats.items() if v['selfclose'] and k not in blocked)
    profile={
        'schema':'syntax-profile-v1', 'method':'English-only structural evidence; no ground-truth guarantees',
        'distinct_english_examined':distinct_seen,
        'paired_tag_names':paired,'selfclosing_tag_names':selfclosing,
        'tag_evidence':[{'name':k,'open':v['open'],'close':v['close'],'selfclose':v['selfclose'],
                         'example_english':evidence[k]}
                        for k,v in sorted(stats.items(),key=lambda it:(-(sum(it[1].values())),it[0]))],
        'unknown_bracket_examples':[{'token':k,'distinct_strings':v} for k,v in unknown.most_common(80)],
        'overrides':{k:sorted(set(overrides.get(k,[]))) for k in allowed},
        'confidence_note':'Paired and self-closing tokens are structural candidates, not confirmed engine behavior. Others require review.'
    }
    return profile


def classify_bracket(token,profile):
    o=profile.get('overrides',{})
    if token in o.get('approved_protected_brackets',[]):return 'protected_override'
    if token in o.get('approved_visible_brackets',[]):return 'visible_override'
    if _wrapped_variables(token):return 'protected_variable_wrapper'
    t=_tag(token)
    if t:
        if t['name'] in {x.lower() for x in o.get('blocked_tags',[])}:return 'review_blocked_tag'
        if t['name'] in profile.get('paired_tag_names',[]):return 'protected_paired_tag'
        if t['name'] in profile.get('selfclosing_tag_names',[]) and t['selfclosing']:
            return 'protected_selfclosing_tag'
        # A closing tag lacking an observed matching opener is not enough evidence.
        if t['closing']:return 'review_unmatched_closer'
        if t['selfclosing']:return 'protected_selfclosing_tag'  # selfclosing is explicit syntax
        if t['attrs'] and ('=' in t['attrs']):return 'review_directive_without_pair'
    return 'review_ambiguous_bracket'


def context_class(text,start,end):
    """English-language *review grouping* heuristic, not an automatic syntax truth."""
    left=text[max(0,start-85):start]
    right=text[end:end+30]
    if re.search(r'<[^<>]*?\baction\s*=\s*[^<>]+/>\s*$',left,re.I):return 'after_action_markup'
    if re.search(r'\b(?:enter|exit|visit|go to|travel to|return to|leave|open)\s*$',left,re.I):
        return 'after_navigation_verb'
    if not (left.strip() or right.strip()):return 'standalone_bracket'
    if not left.strip() and right.strip():return 'leading_bracket_in_label'
    if left.strip() and not right.strip():return 'trailing_bracket_in_label'
    return 'inline_other'


def classify_text(text,profile):
    out=[]
    for m in BRACKET.finditer(text):
        kind=classify_bracket(m.group(),profile)
        context=context_class(text,m.start(),m.end())
        if kind.startswith('review_') and context in profile.get('overrides',{}).get('approved_visible_contexts',[]):
            kind='visible_context_override'
        out.append({'token':m.group(),'kind':kind,'start':m.start(),'end':m.end(),
                    'context':context,
                    'action':'protect' if kind.startswith('protected_') else
                             ('translate_inside' if kind.startswith('visible_') else 'review')})
    return out


def unknown_brackets(text,profile):
    return [x['token'] for x in classify_text(text,profile) if x['action']=='review']


def protected_spans(text,profile,include_visible_boundaries=False):
    candidates=[]
    for d in classify_text(text,profile):
        if d['action']=='protect':
            candidates.append((d['start'],d['end'],d['token']))
        elif d['action']=='translate_inside' and include_visible_boundaries:
            candidates.append((d['start'],d['start']+1,'['))
            candidates.append((d['end']-1,d['end'],']'))
    for m in GENERIC.finditer(text):candidates.append((m.start(),m.end(),m.group()))
    layout = profile.get('layout_tokens', ())
    if layout:
        pattern = '|'.join(map(re.escape, layout))
        for m in re.finditer(pattern,text):candidates.append((m.start(),m.end(),m.group()))
    candidates.sort(key=lambda x:(x[0],-(x[1]-x[0])))
    spans=[];last=-1
    for start,end,val in candidates:
        if start>=last:
            spans.append((start,end,val));last=end
    return spans


def ordered_format_tokens(text,profile):
    return [t for _,_,t in protected_spans(text,profile)]


def strip_protected(text,profile,include_visible_boundaries=False):
    pos=0;res=[]
    for a,b,_ in protected_spans(text,profile,include_visible_boundaries):
        res.append(text[pos:a]);pos=b
    res.append(text[pos:])
    return ''.join(res)


def mask(text,profile):
    spans=protected_spans(text,profile,include_visible_boundaries=True)
    if MARKER.search(text):raise ValueError('Source contains reserved marker syntax; manual review required')
    rendered=[]; mapping=[];p=0
    for i,(start,end,tok) in enumerate(spans):
        rendered.append(text[p:start]); rendered.append(f'⟦P{i:03d}⟧')
        mapping.append(tok);p=end
    rendered.append(text[p:])
    return ''.join(rendered),mapping


def unmask(original,candidate,profile):
    _,mapping=mask(original,profile)
    markers=MARKER.findall(candidate)
    expected=[f'⟦P{i:03d}⟧' for i in range(len(mapping))]
    if markers!=expected:raise ValueError(f'Protected markers reordered, lost or duplicated; expected={expected}, actual={markers}')
    result=candidate
    for i,tok in enumerate(mapping):result=result.replace(expected[i],tok,1)
    if MARKER.search(result):raise ValueError('Unresolved marker after restoration')
    if original.count('[')!=result.count('[') or original.count(']')!=result.count(']'):
        raise ValueError('Bracket delimiter count changed')
    if ordered_format_tokens(original,profile)!=ordered_format_tokens(result,profile):
        raise ValueError('Protected structure changed during restoration')
    if original.count('\n')!=result.count('\n'):
        raise ValueError('Newline count changed')
    return result


def report(texts,profile):
    counter=Counter();examples=defaultdict(list);hist=Counter()
    for text in dict.fromkeys(texts):
        decisions=classify_text(text,profile)
        hist['distinct_with_brackets' if decisions else 'distinct_without_brackets']+=1
        if any(d['action']=='review' for d in decisions):hist['distinct_needing_bracket_review']+=1
        for d in decisions:
            counter[d['kind']]+=1
            if len(examples[d['kind']])<8:examples[d['kind']].append(text[:160])
    return {'bracket_occurrences_by_class':dict(counter),'distinct_string_counts':dict(hist),
            'examples_by_class':dict(examples)}


def group_unresolved(task_rows,profile):
    """Group uncertain syntax decisions by generalizable context for manual approval.

    Only English, source ID and category are needed; no Korean references.
    """
    groups=defaultdict(lambda:{'task_ids':set(),'tokens':Counter(),'examples':[]})
    for t in task_rows:
        for d in classify_text(t['english'],profile):
            if d['action']!='review':continue
            key=(d['kind'],d['context'])
            g=groups[key]
            g['task_ids'].add(t['task_id'])
            g['tokens'][d['token']]+=1
            if len(g['examples'])<5:g['examples'].append(t['english'][:200])
    out=[]
    for (kind,context),g in sorted(groups.items(),key=lambda a:(-len(a[1]['task_ids']),a[0])):
        out.append({'kind':kind,'context':context,'affected_unique_tasks':len(g['task_ids']),
                    'bracket_occurrences':sum(g['tokens'].values()),
                    'example_tokens':json.dumps([k for k,_ in g['tokens'].most_common(12)],ensure_ascii=False),
                    'example_english':json.dumps(g['examples'],ensure_ascii=False),
                    'proposed_review':'Confirm whether brackets are game control syntax or visible text; do not auto-approve',
                    'manual_rule_option':'approved_visible_contexts (only after review); or approve exact tokens'})
    return out
