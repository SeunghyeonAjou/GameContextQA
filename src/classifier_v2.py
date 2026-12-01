#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only, English-source-only classifier experiment.

The classifier is an EVIDENCE PRODUCER, not a translation/approval engine.
- Absolute offsets refer to the original, unmasked English string.
- No Korean translation/reference data is used.
- No LLM request, paid API, approval, or translation write occurs.
- ML features are explicitly tagged as predictions, never verified facts.
- Opaque IDs are identifiers only, never semantic evidence.
"""
from __future__ import annotations
import collections
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any
import auto_syntax as SYNTAX
from name_span_checks import name_span_issue

VERSION='v2.8-syntax-only'
ENTITY_TYPES=('CHARACTER','ITEM','LOCATION','ORGANIZATION','SKILL_CONCEPT','EVENT','WORK','TERM','UI','QUEST','OTHER')
DISPLAY_ROLES={
    'speaker':'CHARACTER','character_name':'CHARACTER','npc_name':'CHARACTER','person_name':'CHARACTER',
    'location_name':'LOCATION','place_name':'LOCATION','organization_name':'ORGANIZATION',
    'item_name':'ITEM','event_name':'EVENT','skill_name':'SKILL_CONCEPT','work_title':'WORK',
    'term_label':'TERM','ui_label':'UI','quest_title':'QUEST',
}
NER_MAP={
    'PERSON':'CHARACTER','GPE':'LOCATION','LOC':'LOCATION','FAC':'LOCATION',
    'ORG':'ORGANIZATION','PRODUCT':'ITEM','EVENT':'EVENT','WORK_OF_ART':'WORK',
}
# Language function words, NOT game titles/honorifics; no character-name whitelist.
FUNCTION_STARTERS=set(('a an and are as at be but by can could did do does for from had has have he her here his how i if in into is it its let may might my no not of on or our out she so some than that the their them there these they this those through to too was we were what when where which who why will with would you your yes now then just after before while because please okay ok hello hi hey thanks thank sorry well like one two three first next use get new all another any more very only still also'.split()))
TITLE_WORD=re.compile(r"(?<![\w])(?:[A-Z][a-z]+|[A-Z]{2,}(?:\d+)?|[A-Za-z]+[A-Z][A-Za-z0-9]*)(?:[’'][A-Z][a-z]+)?(?![\w])")
# Entire phrases are potential entities; keep individual terms too, to handle nested name-in-item.
TITLE_PHRASE=re.compile(r"(?<!\w)(?:[A-Z][a-z]+|[A-Z]{2,}|[A-Za-z]+[A-Z][A-Za-z0-9]*)(?:[^\S\r\n]+(?:(?:of|the|and|for|in|at)[^\S\r\n]+)?(?:[A-Z][a-z]+|[A-Z]{2,}|[A-Za-z]+[A-Z][A-Za-z0-9]*)){1,3}(?!\w)")
STRUCTURAL=re.compile(r'<[^<>\r\n]+>|\{[^{}\r\n]+\}|%(?:\d+\$)?[-+ #0]*\d*(?:\.\d+)?[sdfiuXx]|\\[nrt]',re.I)
SUBJECT_DEPS={'nsubj','nsubjpass','nsubj:pass'}
OBJECT_DEPS={'dobj','obj','iobj','dative','pobj','obl'}
NOMINAL_DEPS=SUBJECT_DEPS | OBJECT_DEPS


def text_hash(s):return hashlib.sha256(s.encode('utf-8')).hexdigest()


def safe_csv(value):
    """Spreadsheet formula injection guard. Used for every output string cell."""
    s=str(value if value is not None else '')
    return "'"+s if s.lstrip().startswith(('=','+','-','@')) else s


def intervals_mask(text, spans):
    buf=list(text)
    for span in spans:
        for i in range(span['start'],span['end']):
            if buf[i]!='\n':buf[i]=' '
    return ''.join(buf)


def _syntax_tags(text, profile):
    found=[]
    for x in SYNTAX.classify_text(text,profile):
        found.append({'start':x['start'],'end':x['end'],'text':x['token'],
                      'syntax_type':x['kind'],'action':x['action'],
                      'origin':'square_bracket','reason':'corpus syntax profile'})
    for m in STRUCTURAL.finditer(text):
        if any(m.start()<x['end'] and m.end()>x['start'] for x in found):continue
        tok=m.group()
        kind=('html_or_rich_tag' if tok.startswith('<') else 'variable' if tok.startswith('{') or tok.startswith('%') else 'escaped_control')
        found.append({'start':m.start(),'end':m.end(),'text':tok,
                      'syntax_type':kind,'action':'protect','origin':'general_syntax',
                      'reason':'generic markup or placeholder shape; runtime semantics unverified'})
    return sorted(found,key=lambda x:(x['start'],x['end']))


def syntax_analysis(text,profile):
    """Return tagged source spans; unknown square brackets are REVIEW, not protected facts.

    Ambiguous square-bracket contents are excluded from entity analysis to avoid
    corrupting spans, but are not silently asserted to be game control syntax.
    """
    tags=_syntax_tags(text,profile)
    return tags,intervals_mask(text,tags)


def load_nlp(model='en_core_web_sm', mode='auto'):
    """Only loads existing model. Never downloads or installs anything."""
    if mode=='off':return None, 'disabled by command-line option'
    try:
        import spacy
        nlp=spacy.load(model, disable=['ner'])
        if not set(nlp.pipe_names).intersection(('parser','tagger','morphologizer')):
            raise ValueError(f'{model} has no trained POS/parser components')
        return nlp, f'{model} ({", ".join(nlp.pipe_names)})'
    except Exception as exc:
        if mode=='required':
            raise RuntimeError('spaCy 모델을 불러올 수 없습니다. py -3.13 -m spacy download en_core_web_sm') from exc
        return None, f'not loaded: {type(exc).__name__}; offline heuristic fallback'


@dataclass
class Term:
    text: str
    source: str='discovered'
    type_hint: str=''
    confirmed: bool=False


def is_sentence_initial(text,start):
    preceding=text[:start].rstrip()
    return not preceding or preceding[-1] in '.!?\n:;'


def term_discovery(rows,cleans,docs=None,seed_terms=()):
    """Candidate discovery using case, recurrence and optional NER.

    First-word capitalization without NER or an explicit seed is weak and is
    excluded by default. This reduces bogus UI sentence-openers.
    """
    terms={}
    for t in seed_terms:
        if t.text.strip():
            terms[t.text.casefold()]=t
    stats=collections.defaultdict(lambda:collections.Counter())
    seen=set()
    for i,(row,clean) in enumerate(zip(rows,cleans)):
        if row['english'] in seen:continue
        seen.add(row['english'])
        observed=set()
        for m in TITLE_WORD.finditer(clean):
            name=m.group()
            if len(name)<2 or name.casefold() in FUNCTION_STARTERS:continue
            s=stats[name.casefold()]
            observed.add(name.casefold())
            if not is_sentence_initial(clean,m.start()):s['inner']+=1
            if not clean[:m.start()].strip() and re.match(r'\s*:',clean[m.end():]):s['label']+=1
            if ' ' in name:s['phrase']+=1
            s['display_'+name]+=1
        for m in TITLE_PHRASE.finditer(clean):
            phrase=m.group()
            if phrase!=row['english'][m.start():m.end()]:continue
            if phrase.split()[0].casefold() in FUNCTION_STARTERS:continue
            s=stats[phrase.casefold()]
            observed.add(phrase.casefold())
            s['phrase']+=1
            if not is_sentence_initial(clean,m.start()):s['inner']+=1
            if not clean[:m.start()].strip() and re.match(r'\s*:',clean[m.end():]):s['label']+=1
            s['display_'+phrase]+=1
        if docs is not None and docs[i] is not None:
            for tok in docs[i].tokens:
                if tok.pos_!='PROPN' or tok.dep_ not in NOMINAL_DEPS:continue
                name=clean[tok.idx:tok.end]
                if len(name)<2 or name!=row['english'][tok.idx:tok.end]:continue
                key=name.casefold()
                observed.add(key)
                stats[key]['proper_syntax']+=1
                stats[key]['display_'+name]+=1
            for ent in docs[i].ents:
                if ent.label_ not in NER_MAP:continue
                name=ent.text.strip()
                if ent.text!=row['english'][ent.start_char:ent.end_char]:continue
                if len(name)<2 or len(name)>85:continue
                # NER is a proposed identity, not an automatic application rule.
                s=stats[name.casefold()]
                observed.add(name.casefold())
                s['ner']+=1
                s['display_'+name]+=1
        for key in observed:stats[key]['rows']+=1
    for key,c in stats.items():
        if key in terms:continue
        # A single mid-sentence capitalized name could be real; emit but low confidence.
        if not (c['inner'] or c['ner'] or c['proper_syntax'] or c['label'] or c['rows']>=3):continue
        name=max(((count,k[len('display_'):]) for k,count in c.items() if k.startswith('display_')),default=(0,key))[1]
        if not name.strip():continue
        sources=['source_surface']
        if c['proper_syntax']:sources.append('nlp_proper_syntax')
        if c['ner']:sources.append('nlp_ner')
        terms[key]=Term(name,source='+'.join(sources))
    return sorted(terms.values(),key=lambda t:(-len(t.text),t.text.casefold()))


def compile_terms(terms):
    for j in range(0,len(terms),250):
        batch=terms[j:j+250]
        pat=re.compile(r'(?<!\w)(?:'+ '|'.join(re.escape(t.text) for t in batch)+r')(?!\w)',re.I)
        yield pat,{t.text.casefold():t for t in batch}


def match_terms(clean,patterns,original):
    """Largest non-overlapping term spans with correct word boundaries."""
    found=[]
    for pat,mapt in patterns:
        for m in pat.finditer(clean):
            t=mapt.get(m.group().casefold())
            if t and m.group()==original[m.start():m.end()]:
                found.append((m.start(),m.end(),t,m.group()))
    found.sort(key=lambda x:(x[0],-(x[1]-x[0])))
    result=[];end=-1
    for m in found:
        if m[0]>=end:result.append(m);end=m[1]
    return result


def whole_row_candidate(original,clean,doc):
    """Keep a short display candidate without treating length as name evidence."""
    surface=clean.strip()
    start=len(clean)-len(clean.lstrip())
    end=start+len(surface)
    if (not surface or not any(char.isalpha() for char in surface)
            or len(surface)>64 or len(surface.split())>5
            or re.search(r'[\r\n!?;:]|\.$',surface)
            or original[start:end]!=surface):
        return 'sentence_or_other',None
    shape='ambiguous_short' if doc is None or any(
        tok.pos_ in ('VERB','AUX') for tok in doc.tokens) else 'short_label_candidate'
    return shape,(start,end,Term(surface,source='whole_row'),surface)


def _evidence(source,group,label,points,kind,reason,span=None,level='observed'):
    return {'source':source,'group':group,'label':label,'points':points,
            'type':kind,'reason':reason,'span':list(span) if span else None,
            'reliability':level}


@dataclass
class CompactToken:
    idx: int
    end: int
    pos_: str
    dep_: str
    head_idx: int
    head_pos: str


@dataclass
class CompactEntity:
    text: str
    start_char: int
    end_char: int
    label_: str


class CompactDoc:
    """Minimal source-aligned spaCy features; avoids keeping all Doc objects in RAM."""
    def __init__(self,doc,*,replay_ner=False):
        self.ents=[CompactEntity(e.text,e.start_char,e.end_char,e.label_) for e in doc.ents] if replay_ner else []
        self.tokens=[CompactToken(t.idx,t.idx+len(t),t.pos_,t.dep_,t.head.idx,t.head.pos_) for t in doc]

    def char_span(self,start,end,alignment_mode='expand'):
        return [t for t in self.tokens if t.idx < end and t.end > start]


def _nlp_evidence(doc,start,end):
    evidence=[];usage=[]
    if doc is None:return evidence,usage
    span=doc.char_span(start,end,alignment_mode='expand')
    aligned=[tok for tok in span if start<=tok.idx and tok.end<=end]
    for ent in doc.ents:
        if (ent.start_char,ent.end_char)==(start,end) and ent.label_ in NER_MAP:
            evidence.append(_evidence('spaCy_NER','nlp_ner',ent.label_,3,NER_MAP[ent.label_],
                         f'model predicted entity {ent.label_}: {ent.text[:100]}',
                         (ent.start_char,ent.end_char),'predicted'))
            break
    for tok in aligned:
        if tok.dep_ in ('det','conj','cc','appos'):
            relation=_evidence('spaCy_DEP','nlp_dependency',tok.dep_,0,'STRUCTURE',
                               'boundary or coordination relation',(tok.idx,tok.end),'predicted')
            relation.update(governor_start=tok.head_idx,governor_pos=tok.head_pos)
            evidence.append(relation)
        if tok.pos_ not in ('PROPN','NOUN'):continue
        kind='PROPER' if tok.pos_=='PROPN' else 'COMMON'
        evidence.append(_evidence('spaCy_POS','nlp_pos',tok.pos_,1,kind,
                                  'model predicted token part of speech',(tok.idx,tok.end),'predicted'))
        if tok.dep_ in NOMINAL_DEPS and not start<=tok.head_idx<end:
            relation=_evidence('spaCy_DEP','nlp_dependency',tok.dep_,0,kind,
                               'nominal relation with an external governor',(tok.idx,tok.end),'predicted')
            relation.update(governor_start=tok.head_idx,governor_pos=tok.head_pos)
            evidence.append(relation)
    if any(tok.dep_=='poss' for tok in span):usage.append('possessive_modifier')
    if any(tok.dep_ in ('compound','amod') for tok in span):usage.append('name_or_nominal_modifier')
    if any(tok.dep_ in ('nsubj','nsubjpass','csubj') for tok in span):usage.append('grammatical_subject')
    if any(tok.dep_ in ('dobj','obj','pobj','iobj') for tok in span):usage.append('grammatical_object')
    return evidence,usage


def _usage(text,start,end,doc=None):
    after=text[end:end+45]
    before=text[max(0,start-45):start]
    result=[]
    if re.match(r'\s*[\'’]s\b',after,re.I):result.append('possessive')
    if re.match(r'\s*:',after) and not before.strip():result.append('label_or_speaker_candidate')
    if re.match(r'\s*[,!]',after):result.append('possible_vocative')
    if re.search(r'\b(?:of|in|at|from|to|with)\s*$',before,re.I):result.append('prepositional_phrase')
    if re.match(r'\s+[A-Z][A-Za-z0-9-]+',after):result.append('compound_name_part_candidate')
    return result or ['direct_or_unresolved']


def score_evidence(evidence):
    """Interpretability score ONLY (not probability). Deduplicate groups."""
    by_type=collections.defaultdict(dict)
    for e in evidence:
        label=e['type']
        if label in ENTITY_TYPES or label in ('PROPER','COMMON'):
            grp='spaCy_model' if e['source'].startswith('spaCy_') else e['group']
            if e['points']>by_type[label].get(grp,0):by_type[label][grp]=e['points']
    scores={label:sum(groups.values()) for label,groups in by_type.items()}
    # POS/NER originate from one model and are correlated, hence never added
    # as two independent 'people votes'. Properness remains separate.
    classes={label:val for label,val in scores.items() if label in ENTITY_TYPES}
    order=sorted(classes.items(),key=lambda x:-x[1])
    if order and order[0][1]>=2.5 and (len(order)==1 or order[0][1]-order[1][1]>=1.5):
        status='typed_candidate'
    elif order:
        status='tentative'
    else:
        status='unresolved'
    return (order[0][0] if order else 'UNKNOWN'),status,scores


def classify_mentions(rows, cleans, terms, docs=None, role_column='', corpus_support=True,
                      legacy_hints=False, row_candidates=False, row_shapes=None):
    result=[]
    patterns=list(compile_terms(terms))
    # Count distinct *rows* with type predictions; this evidence is not truly
    # independent of NLP and is deliberately not used to auto-confirm a type.
    signatures=collections.defaultdict(lambda:collections.defaultdict(set))
    if docs is not None:
        for i,doc in enumerate(docs):
            if doc is None:continue
            for ent in doc.ents:
                if (ent.label_ in NER_MAP
                        and ent.text==rows[i]['english'][ent.start_char:ent.end_char]):
                    signatures[ent.text.casefold()][NER_MAP[ent.label_]].add(rows[i]['english'])
    for i,(row,clean) in enumerate(zip(rows,cleans)):
        original=row['english'];doc=docs[i] if docs is not None else None
        old_cache={}
        matches=match_terms(clean,patterns,original)
        shape,whole=whole_row_candidate(original,clean,doc)
        role=str(row.get('role','')).strip().casefold() if role_column else ''
        field_type=DISPLAY_ROLES.get(role)
        if row_candidates and field_type and clean.strip() and clean.strip()==original.strip():
            visible=original.strip()
            start=len(original)-len(original.lstrip())
            whole=(start,start+len(visible),Term(visible,source='verified_display_role'),visible)
        if row_shapes is not None:row_shapes.append(shape)
        whole_span=whole[:2] if row_candidates and whole else None
        if whole_span and not any(match[:2]==whole_span for match in matches):
            matches.append(whole)
        for start,end,t,actual in matches:
            evidence=[]
            usage=_usage(original,start,end,doc)
            if (start,end)==whole_span:
                evidence.append(_evidence('row_shape','whole_row','short_display_candidate',0,
                                          'PROPER','whole short text retained for inspection',(start,end)))
            model_evidence,model_usage=_nlp_evidence(doc,start,end)
            evidence.extend(model_evidence);usage+=model_usage
            after=clean[end:]
            if 'label_or_speaker_candidate' in usage and after.partition(':')[2].strip():
                evidence.append(_evidence('text_context','local_usage','label_prefix',0,
                                          'PROPER','line prefix followed by prose',(start,end)))
            if not is_sentence_initial(clean,start) and actual[0].isupper():
                evidence.append(_evidence('surface_case','source_form','internal_capitalized',0.5,
                                          'PROPER','capitalized word inside text',(start,end),'observed'))
            if actual.casefold()==actual and len(actual)>2:
                evidence.append(_evidence('surface_case','source_form','lowercase',0.5,
                                          'COMMON','lowercase form; not definitive',(start,end),'observed'))
            # Only *explicitly supplied* role columns count; opaque source IDs
            # are never parsed into speaker/name labels.
            if field_type and original.strip()==actual:
                evidence.append(_evidence('explicit_column','confirmed_schema_role',role,3,
                                          field_type,'role field supplied by input',(start,end),'observed_metadata'))
            elif name_span_issue(original,start,end):
                continue
            if t.type_hint in ENTITY_TYPES:
                strength=3 if t.confirmed else 0.75
                evidence.append(_evidence('seed_entity_registry','seed_identity',t.type_hint,strength,
                                          t.type_hint,'known entity identity, NOT confirmation of this mention',
                                          (start,end),'verified_registry' if t.confirmed else 'hypothesis'))
            if legacy_hints:
                # Preserve old classifier as a *weak hypothesis source*, not an
                # independent confirmation or an automatic apply rule.
                from entity_occurrences import classify as legacy_classify
                k=t.text.casefold()
                if k not in old_cache:
                    old_cache[k]=legacy_classify(t.text,row)
                old=old_cache[k]
                if old['kind'] in ('person_cue','speaker'):
                    legacy_points=0 if any(e['source']=='spaCy_NER' and e['type']=='CHARACTER' for e in evidence) else 1.5
                    evidence.append(_evidence('v1911_patterns','legacy_regex','previous_person_pattern',legacy_points,
                                              'CHARACTER','previous version predicted person; weak, pattern-dependent',
                                              (start,end),'heuristic_legacy'))
                elif old['kind']=='general':
                    evidence.append(_evidence('v1911_patterns','legacy_regex','previous_common_pattern',1.5,
                                              'COMMON','previous version predicted common use; weak, pattern-dependent',
                                              (start,end),'heuristic_legacy'))
                # v1.9.11 classifies entire *row*, not a specific mention.
                # Hence mixed rows cannot inherit its result as mention evidence.
                if len(re.findall(r'(?<!\w)'+re.escape(t.text)+r'(?!\w)',original,re.I))>1:
                    evidence=[e for e in evidence if e['source']!='v1911_patterns']
            if corpus_support and signatures.get(t.text.casefold()):
                for typ,indices in signatures[t.text.casefold()].items():
                    if len(indices-{original})>=2:
                        evidence.append(_evidence('spaCy_corpus','nlp_corpus',f'{len(indices)} distinct NER texts',0.5,
                                                  typ,'same NLP model predicted category elsewhere; not independent',
                                                  None,'model_repetition'))
            category,status,scores=score_evidence(evidence)
            # A registry identity applies to the entity itself, not necessarily
            # this surface mention. Record the distinction explicitly.
            if t.confirmed and status=='typed_candidate' and not any(x['source'] in ('spaCy_NER','explicit_column') for x in evidence):
                status='registry_only_unverified_mention'
            if status=='typed_candidate' and not any(x['source']=='explicit_column' for x in evidence):
                # A trained statistical model is useful but cannot itself
                # certify source meaning. This is an attributed prediction.
                status='model_or_registry_candidate'
            e_groups={'spaCy_model' if e['source'].startswith('spaCy_') else e['group']
                      for e in evidence}
            if len({e['type'] for e in evidence if e['type'] in ENTITY_TYPES and e['points']>=2.5})>1:
                status='conflict'
            result.append({
                'row_index':i,'row_uid':row['row_uid'],'source_id':row.get('source_id',''),
                'dataset':row.get('dataset',''),'game':row.get('game',''),
                'english':original,'source_hash':text_hash(original),
                'term':t.text,'mention':actual,'start':start,'end':end,
                'row_shape':shape,
                'term_source':t.source,'legacy_row_kind':old_cache.get(t.text.casefold(),{}).get('kind','not_run'),
                'usage':list(dict.fromkeys(usage)),
                'entity_type':category,'status':status,
                'type_confirmed':status=='typed_candidate' and any(
                    e['source']=='explicit_column' and e['type']==category for e in evidence),
                'scores':scores,
                'evidence':evidence,'evidence_groups':len(e_groups),
                'nlp_used':bool(doc is not None),
                'no_apply_decision':True})
    return result


def run(rows,seed_terms=(),nlp=None,role_column='',discover=True,legacy_hints=False,spelling_rules=None,
        *, replay_ner=False):
    texts=[x['english'] for x in rows]
    profile=SYNTAX.discover(texts)
    syntax=[];cleans=[]
    for i,text in enumerate(texts):
        spans,clean=syntax_analysis(text,profile)
        for s in spans:syntax.append({'row_index':i,'row_uid':rows[i]['row_uid'],'source_id':rows[i].get('source_id',''),
                                       'english':text,**s})
        cleans.append(clean)
    docs=None
    if nlp is not None:
        # Keep lightweight token features. Archived NER is only used for replay.
        # Sequential CPU pipeline: no subprocesses or GPU required.
        docs=[CompactDoc(doc,replay_ner=replay_ner) for doc in nlp.pipe(cleans,batch_size=64,n_process=1)]
    terms=term_discovery(rows,cleans,docs,seed_terms) if discover else sorted(seed_terms,key=lambda x:-len(x.text))
    row_shapes=[]
    mentions=classify_mentions(rows,cleans,terms,docs,role_column=role_column,legacy_hints=legacy_hints,
                              row_candidates=discover,row_shapes=row_shapes)
    from classifier_routing import route_mentions
    route_mentions(mentions,spelling_rules or {})
    from entity_handoff import attach_entity_decisions
    verified_types=(spelling_rules or {}).get('verified_entity_labels',{})
    if not isinstance(verified_types,dict) or any(
            not isinstance(types,list) or any(kind not in ENTITY_TYPES for kind in types)
            for types in verified_types.values()):
        raise ValueError('verified_entity_labels must map display names to lists of supported types')
    attach_entity_decisions(mentions,verified_types,syntax_only=not replay_ner)
    return {'rows':rows,'row_shapes':row_shapes,'mentions':mentions,'syntax':syntax,'terms':terms,'profile':profile,
            'nlp_available':nlp is not None,'classifier_version':VERSION}
