#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evidence-oriented classification of named-entity usages from English only.

No Korean reference, model Korean output, or previous translation is consulted.
Classification is a per-occurrence suggestion, not a forced replacement.
"""
from __future__ import annotations
import re
from collections import Counter
import entity_grammar as GRAMMAR
import entity_corpus_evidence as CORPUS
import entity_relation_evidence as RELATIONS

CLASSIFIER_VERSION = 'v1.9.11-evidence-ledger-classifier'

KIND_LABELS = {
    'speaker': '화자 표기 · 인물 용례 가능',
    'character_id': 'Source ID 문맥 단서 (별도 적용 대상 아님)',
    'person_cue': '인물 지칭 표현 · 적용 후보',
    'general': '일반 어휘·기술 용례 가능',
    'unknown': '용례 불명확 · 확인 필요',
}
KIND_DESCRIPTIONS = {
    'speaker': '대사의 화자 이름',
    'character_id': 'Source ID는 보조 정보이며 이름 적용 결정이 아닙니다',
    'person_cue': '인물의 행동·호칭·서명·문장 구조에 근거한 용례',
    'general': '제작·학문·일반 개념으로 쓰인 용례',
    'unknown': '판단 근거가 부족한 용례',
}

# When a source is unambiguously a sender or an NPC title, it is a good
# contextual signal. Never make all email contents or all document text a person.
_SENDER_ID = re.compile(r'(?:^|_)(?:sender|from_name|author_name)(?:_|$)', re.I)
_NPC_TITLE_ID = re.compile(r'(?:^|_)npc_(?:title|name)(?:_|$)', re.I)
_DOCUMENT_SIGNATURE = re.compile(r'<align\s*=\s*right\s*>\s*[—–\-\s]*\s*%s\s*</align\s*>',re.I)

# Syntactic cues with reasonably unambiguous person reference. These can be
# applied to any proper name without hard-coding a translation for Alchemy.
_PERSON_PREDICATES = (
    'said','says','asked','asks','replied','told','hoped','hopes','wants','wanted',
    'prefers','waits','waited','suggests','suggested','believes','believed',
    'knows','knew','thinks','thought','lives','lived','resides','resided',
    'grew','raised','advised','helped','helps','checks','visited','visits',
    'recommended','recommends','continues','continued','works','worked',
    'arrived','left','returned','joined','called','appeared','responded',
    'cares','cared','took','brought','met','loves','likes','enjoys','studies',
    'studied','promised','promises','hears','heard','remembers',
)
_PERSON_PREDICATE_RE = r'(?:' + '|'.join(_PERSON_PREDICATES) + r')'
_MENTION_CONTEXT = r'(?:visit|meet|find|call|bring|deliver|give|send|show|tell|surprise|contact|consult|assist|help|thank|invite|greet)'  # 'talk about X' is ambiguous

# Extract plain English for syntactic evidence only; keep the original string for
# exact matching, translation and Source-ID decisions. No Korean text is read.
def _without_markup(value):
    return re.sub(r'</?[A-Za-z][^<>]{0,180}>', '', str(value))



def _legacy_classify(term, row, context=None):
    english=str(row.get('english',''))
    term=str(term or '').strip()
    if not term:
        return {'kind':'unknown','label':KIND_LABELS['unknown'],'reason':KIND_DESCRIPTIONS['unknown']}
    t=re.escape(term)
    pattern=re.compile(r'(?<!\w)'+t+r'(?!\w)',re.I)
    found=list(pattern.finditer(english))
    if not found:
        return {'kind':'unknown','label':KIND_LABELS['unknown'],'reason':'해당 영어 용어가 없음'}
    plain=GRAMMAR.clean_markup(english)
    sid=str(row.get('source_id','')).lower()
    dataset=str(row.get('dataset','')).lower()
    exact_case=re.compile(r'(?<!\w)'+t+r'(?!\w)')

    grammar=None
    if dataset=='dialogue' and re.match(r'^\s*'+t+r'\s*:\s*\S',english,re.I):
        kind='speaker'
    else:
        # Lowercase forms and compounds remain common-noun possibilities,
        # including strings beginning with sentence-initial 'Alchemy is a skill'.
        lowercase_only=term[:1].isupper() and all(m.group()==m.group().lower() for m in found)
        common_compound=bool(re.search(pattern.pattern+r'\s+(?:furnace|table|bench|station|crafting|equipment|skill|recipe|machine|workshop|process|technique|art)\b',plain,re.I))
        common_definition=bool(re.search(r'\b'+t+r'\s+(?:is|was|means|refers to)\s+(?:a|an|the)\s+(?:skill|technique|craft|practice|discipline|process|science|field|kind\b)',plain,re.I))
        if lowercase_only or common_compound or common_definition:
            kind='general'
        else:
            tokens=[x for x in re.split('[^a-z0-9]+',sid) if x]
            term_parts=[x for x in re.split('[^a-z0-9]+',term.lower()) if x]
            sid_has_name=bool(term_parts and all(x in tokens for x in term_parts))
            direct_person_id=(bool(_SENDER_ID.search(sid)) and dataset=='localization') or bool(_NPC_TITLE_ID.search(sid))
            entity_id=any(x in tokens for x in ('npc','speaker','character')) or ('email' in tokens and 'favorability' in tokens)
            # Sender/author fields supply a role cue, but ONLY when English
            # itself contains a signature/name-shaped mention of this term.
            # An ID containing a character name is never sufficient alone.
            sender_field=bool(_SENDER_ID.search(sid)) and dataset=='localization'
            sender_name=bool(sender_field and len(plain)<180 and (
                re.search(r'(?:^|[,;:!\s])'+t+r'(?:\s*\([^)]{0,70}\)|\s*[,;].{0,65})?\s*$',plain,re.I) or
                re.search(r'^(?:\s*'+t+r'\s*[,;]|\s*(?:with care|best wishes|sincerely|yours|from|regards|signed)\s*[,;:]?\s*'+t+r'\s*$)',plain,re.I)))
            if (direct_person_id and plain.strip().casefold()==term.casefold()) or sender_name:
                kind='person_cue'
            else:
                # Avoid classifying a capitalized ordinary noun in a long text
                # as a person purely from word frequency or its capitalization.
                person=False
                e=plain
                signatures=(r'<align\s*=\s*right\s*>\s*[—–-]*\s*'+t+r'\s*</align\s*>',
                            r'\b(?:Grandma|Grandpa|Doctor|Professor|Dr\.|Mr\.|Mrs\.|Ms\.|Miss|Mayor|Captain|Chief)\s+'+t+r'\b',
                            r'(?:^|[.!?\n])\s*[—–-]{1,3}\s*'+t+r'\s*$',
                            r'\b(?:help|helps|helped|assist|assists|assisted)\s+'+t+r'\s+(?:with|in|on|by)\b',
                            r'\b'+t+r'\s+(?:could|would|should|will|can|might|may)\s+(?:achieve|accomplish|handle|manage|help|do|say|make|have|be|visit|find|know|return|join|come)\b',
                            r'\b(?:send|sent|deliver|delivered|give|gave|bring|brought|show|showed)\s+(?:something\s+)?(?:to\s+)?'+t+r'\b',
                            r'\b(?:Mushroom Lover|Flower Lover|Grandma|Grandpa|Doctor|Professor|Elder|Researcher|Scientist|Healer)\s+'+t+r'\b',
                            r'\b(?:invited|helped|met|saw|found|visited|spoke to|talked with|learned from|wrote to|sent to)\s+'+t+r'\b',
                            r'\b(?:letter|message|mail|notice|reply|note)\s+(?:from|by|to)\s+'+t+r'\b',
                            r'\b'+t+r'\s+'+_PERSON_PREDICATE_RE+r'\b',
                            r'\b'+t+r'\s+(?:is|was)\s+(?:waiting|speaking|talking|walking|coming|going|sitting|standing|working|visiting|meeting|resting|sleeping|proficient|interested|a\s+(?:researcher|doctor|physician|person|woman|man|child))\b',
                            r'\b'+t+r'\s+(?:can|could|might|may|should|would|will)\s+(?:give|help|love|like|know|be\s+interested|come|visit|meet|talk|tell|explain|find|ask|want)\b',
                            r'\b'+t+r'\s+(?:has|had|have)\s+(?:linked|asked|helped|said|told|been|met|brought|given|sent|promised)\b',
                            r'\baccording\s+to\s+'+t+r'\b',
                            r'\b(?:taken\s+in|stories\s+told|heard\s+about|heard\s+from|writing\s+to)\s+by?\s*'+t+r'\b',
                            r'\b'+_MENTION_CONTEXT+r'\s+(?:(?:to|with|for|about|at)\s+)?'+t+r'\b',
                            r'\b'+t+r'\s+(?:once|regularly|often|usually|always|still|recently)\s+'+_PERSON_PREDICATE_RE+r'\b',
                            r'\b'+t+r'\s+(?:once|regularly|often|usually|always|still|recently)\s+(?:helped|advised|said|asked|suggested|told)\b',
                            r'\b'+t+r'\s+(?:should|could|would|might|may|can|will)\s+be\s+(?:interested|thrilled|happy|pleased|excited)\b',
                            r'\b(?:sorry|hello|hi|goodbye|dear|thanks|thank you)\s*[,!]\s*'+t+r'\b',
                           )
                person=any(re.search(p,e,re.I) for p in signatures)
                if not person:
                    # Clear English-only character listing: at least two capitalized
                    # proper names around this candidate (not generic 'X and Y').
                    listed_names=re.search(r'\b[A-Z][a-z]{2,},\s*'+t+r'\s*,\s*[A-Z][a-z]{2,}\b',e)
                    # Coordinate names with a person-specific predicate.
                    coordinated=re.search(r'\b[A-Z][a-z]{2,}\s+(?:and|or)\s+'+t+r'\b[^.!?\n]{0,50}\b(?:would be thrilled|are excited|want|will come|asked|were pleased)\b',e)
                    person=bool(listed_names or coordinated)
                if not person:
                    grammar=GRAMMAR.evidence(term,english)
                    person=bool(grammar)
                if not person:
                    grammar=RELATIONS.evidence(term,english)
                    person=bool(grammar)
                if not person:
                    grammar=CORPUS.coordination_evidence(term,english,context,row.get('game',''))
                    person=bool(grammar)
                kind='person_cue' if person else 'unknown'
    reason=(f"{grammar['reason']}: {grammar['excerpt']}" if grammar else KIND_DESCRIPTIONS[kind])
    return {'kind':kind,'label':KIND_LABELS[kind],
            'reason':reason+(' · Source ID는 보조 문맥 단서' if kind=='unknown' and (re.search(r'(?:^|_)(?:npc|character|speaker|sender)(?:_|$)',sid) is not None) else '')}


def classify(term, row, context=None):
    """New evidence-ledger classification; legacy regex is not an apply gate."""
    from entity_evidence_v2 import classify as classify_v2
    found=classify_v2(term,row,context)
    found['label']=KIND_LABELS[found['kind']]
    return found


def sample_occurrences(term,rows,limit=25):
    groups={k:[] for k in KIND_LABELS};counts=Counter()
    term=str(term or '').strip()
    if not term:return {'total':0,'counts':{},'catalog':KIND_LABELS,'examples':[]}
    match=re.compile(r'(?<!\w)'+re.escape(term)+r'(?!\w)',re.I)
    for row in rows:
        if not match.search(str(row.get('english',''))):continue
        result=classify(term,row);kind=result['kind'];counts[kind]+=1
        if len(groups[kind])<limit:
            groups[kind].append({**result,'row_uid':row['row_uid'],'source_id':row['source_id'],
                'dataset':row['dataset'],'game':row['game'],'english':row['english'][:400]})
    output=[]
    while len(output)<limit and any(groups.values()):
        for kind in KIND_LABELS:
            if groups[kind] and len(output)<limit:output.append(groups[kind].pop(0))
    return {'total':sum(counts.values()),'counts':dict(counts),'catalog':KIND_LABELS,'examples':output}
