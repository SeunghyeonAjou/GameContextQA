#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Explainable English-only entity usage evidence. Not a translation or approval engine.

A source row can contain both a person and a common-noun occurrence of the same
string; in that case the whole-row decision is deliberately undecided. Source
IDs, visual tags, previous translations, and approved spellings are never
standalone person evidence. Cross-row context may corroborate local grammar but
may not manufacture a confident decision from mere co-occurrence.
"""
from __future__ import annotations
import re
from functools import lru_cache
from collections import Counter
import entity_grammar as G
import entity_corpus_evidence as C
import entity_relation_evidence as REL

VERSION = 'v1.9.11-evidence-ledger-classifier'

# These lists identify English *roles*, never particular game-character names.
_HUMAN_ROLES = r'person|human|woman|man|girl|boy|child|sister|brother|mother|father|grandma|grandpa|doctor|nurse|physician|teacher|botanist|researcher|scientist|resident|friend|mayor|professor|scholar'
_PERSON_VERBS = r'said|says|asked|asks|told|tells|replied|replies|whispered|whispers|shouted|shouts|laughed|laughs|sighed|sighs|cried|cries|scolded|scolds|apologized|apologizes|waved|waves|smiled|smiles|blushed|blushes|nodded|nods|hugged|hugs|kissed|kisses'
_ACTIONS = r'plugged|plugs|unplugged|unplugs|takes|took|hands|handed|pats|patted|raises|raised|sits|sat|stands|stood|puts|put|places|placed|walks|walked|came|comes|left|leaves|arrived|arrives|goes|went|taught|teaches|helped|helps|made|makes|stayed|stays|owns|owned|has|had|wrote|writes|sent|sends|gave|gives|brought|brings|used|uses|agreed|agrees|disagreed|disagrees|knows|knew|studies|studied'
_HUMAN_POSSESSIONS = r'face|hands?|eyes?|fingers?|head|shoulders?|birthday|parents?|mother|father|sister|brother|daughter|son|handwriting|voice|illness|fever|bedroom|back|signature|consent'
_TECHNICAL = r'furnace|recipe|bench|crafting\s+table|station|equipment|workshop|technique|skill|process|discipline|science|practice|training|method|machine|system|technology|scanner|algorithm|program|script|routine|module|function'
_TECH_IDENTITY = r'skill|process|discipline|science|practice|technique|field|craft|method|technology|kind\s+of\s+science'


@lru_cache(maxsize=4096)
def _rule(pattern, strength, polarity, why):
    return (re.compile(pattern, re.I),strength,polarity,why)


def _evidence(term, plain, match, row, context):
    """Return local evidence for ONE occurrence span in a clean English string."""
    t=re.escape(term)
    T=r'(?<!\w)'+t+r'(?!\w)'
    rows=[]
    def find(rule, span=''):
        rx, strength, polarity, why=rule
        for m in rx.finditer(plain):
            if m.start()<=match.start() and m.end()>=match.end():
                rows.append({'source':'english_local','polarity':polarity,'strength':strength,
                             'reason':why,'excerpt':m.group(0)[:130],
                             'span':[match.start(),match.end()]})
                break
    # Explicit common-noun usage. No English name lookup or Korean translations.
    general=[
        _rule(r'\b(?:method|study|science|practice|technique|art|theory)\s+of\s+[\"“]?'+T+r'[\"”]?\b','strong','general','학문·기술의 일반 개념'),
        _rule(T+r'\s+(?:'+_TECHNICAL+r')\b','strong','general','기술·제작 관련 합성 일반어'),
        _rule(T+r'\s+(?:is|was|means|refers\s+to)\s+(?:(?:an?|the)\s+)?(?:'+_TECH_IDENTITY+r')\b','strong','general','일반 개념에 대한 명시적 정의'),
        _rule(r'\b(?:a|the)\s+'+T+r'\s+(?:fish|fillet|steak|soup)\b','strong','general','일반 생물·음식 명사'),
    ]
    person=[
        _rule(r'(?:^|[.!?\n]\s*|\s+)[—–-]{1,3}\s*'+T+r'\s*$', 'strong','person','문서 말미 작성자 서명'),
        _rule(r'\b(?:taken\s+in|raised|adopted|cared\s+for)\s+by\s+'+T+r'\b','strong','person','인물을 돌보고 보호한 주체'),
        _rule(r'\b(?:stories|tales|words|messages)\s+(?:told|written|shared|sent)\s+by\s+'+T+r'\b','strong','person','이야기를 전한 사람'),
        _rule(r'\b(?:live|lives|lived|living)\s+(?:alongside|with)\s+'+T+r'\b','medium','person','인물과의 동거'),
        _rule(T+r'\s+(?:once|often|always|regularly|still|recently)\s+(?:advised|helped|told|asked|suggested|visited|came|went|said|replied)\b','strong','person','실제 발화·조언의 빈도 또는 시점'),
        _rule(T+r'\s+(?:continues|continued)\s+to\s+(?:study|work|research|teach|help|care|ask|talk|visit)\b','medium','person','동작의 지속을 표현'),
        _rule(T+r'\s+(?:could|can|might|may|would|will)\s+(?:love|hate|enjoy|prefer|wish|feel|worry|fear|remember|advise|hope|care)\b','strong','person','감정·생각을 가진 인물 주체'),
        _rule(T+r'\s+(?:can|could|might|may|would|will)\s+(?:achieve|make|build|create|handle|manage)\b','medium','person','성과를 달성하는 주체'),
        _rule(r'\b(?:according\s+to|information\s+from|a\s+letter\s+from)\s+'+T+r'\b','medium','person','인물 혹은 다른 정보 출처'),
        _rule(T+r'\s+(?:prefers|preferred|suggests|suggested|hopes|hoped|believes|believed|knows|knew|recommends|recommended|wants|wanted|mentioned|mentions|explained|explains)\b','strong','person','인물의 발화·판단·희망'),
        _rule(T+r'\s+(?:is|was)\s+(?:waiting|looking|interested|proficient|skilled)\b','medium','person','상태·숙련도를 가진 주체'),
        _rule(r'\b(?:tell|told|surprise|help|helped|ask|asked|find|visit|visited|call|called|invite|invited)\s+'+T+r'\b','strong','person','인물에게 말하거나 도움·방문을 요청'),
        _rule(T+r'\s+(?:hopes|prefers|says|thinks)\s+(?:you|I|she|he|they)\b','strong','person','인물이 청자에게 소망·의견을 표현'),
        _rule(r'(?<!\w)'+T+r'(?=\s*(?:\([^)]{0,80}\))?\s*$)','weak','person','이름 단독 또는 서명 표기 가능성'),
        _rule(r'\b(?:hello|hi|hey|dear|goodbye|bye|thanks|thank\s+you|sorry)\s*[,!]\s*'+T+r'\b','strong','person','인사와 직접 호명'),
        _rule(T+r'\s*[,!]\s*(?:can|could|will|would|do|did|have|are|is|please|listen|look|come|wait|tell|show|help|let\s+me|I|you)\b','strong','person','인물에게 직접 말하는 호격'),
        _rule(T+r'\s*\?\s*(?:what|why|how|where|who|when|are|is|do|did|can|could|would|I|she|he)\b','strong','person','이름을 부르거나 인물에 관해 묻는 질문'),
        _rule(r'\b(?:I\s+am|I[\'’]m)\s+'+T+r'\s*,\s*(?:(?:an?|the|plant)\s+){0,2}(?:'+_HUMAN_ROLES+r')\b','strong','person','직업·인물 정보를 동반한 자기소개'),
        _rule(T+r'\s*,\s*(?:(?:an?|the|amazing|great|famous|experienced|young|old)\s+){0,3}(?:'+_HUMAN_ROLES+r')\b','strong','person','이름 뒤 명시적 인물 역할'),
        _rule(T+r'\s+(?:is|was|has\s+been)\s+(?:(?:an?|the|very|kind|gentle|good)\s+){0,3}(?:'+_HUMAN_ROLES+r')\b','strong','person','인물 신분·직업 서술'),
        _rule(T+r'\s+is\s+proficient\s+in\b','medium','person','기술에 숙련된 주체'),
        _rule(r'\b(?:grandma|grandpa|dr\.?|doctor|professor|mr\.?|mrs\.?|ms\.?|mayor|captain|elder)\s+'+T+r'\b','strong','person','인물 호칭 + 이름'),
        _rule(r'\b(?:resident\s+id|speaker|sender)\s*:\s*'+T+r'\b','strong','person','명시적인 사람·화자·발신자 필드'),
        _rule(T+r'(?:[\'’]s)\s+(?:'+_HUMAN_POSSESSIONS+r')\b','strong','person','신체·가족·개인 정보 소유'),
        _rule(T+r'\s+(?:'+_PERSON_VERBS+r')\b','strong','person','발화·감정·인물 반응'),
        _rule(T+r'\s+(?:keeps\s+an\s+eye\s+on|winks\s+at|gives\s+[^.!?\n]{0,30}?\s+(?:her|his|their)\b)','strong','person','관찰·동작·인물의 소유 표현'),
        _rule(T+r'\s+(?:did\s+not|didn[\'’]t|does\s+not|doesn[\'’]t)\s+(?:agree|want|ask|know|say|tell|come|go|help|visit|meet|teach)\b','strong','person','부정문 속 인물의 의지·발화'),
        _rule(T+r'\s+(?:had|has|have)\s+to\s+(?:ask|tell|go|help|meet|visit|find|leave|come|write)\b','strong','person','인물의 의무 행동'),
        _rule(T+r'\s+(?:had|has|have)\s+(?:stepped|taught|asked|told|said|written|given|sent|helped|promised)\b','strong','person','경험·발화·대인 행동 완료형'),
        _rule(T+r'\s+(?:did|does)\s+(?:not\s+)?(?:agree|want|ask|know|say|tell|come|go|help|visit|meet|teach)\b','strong','person','부정·질문 속 인간 행위'),
        _rule(T+r'\s+(?:is|was|has\s+been)\s+the\s+same\s+age\b','strong','person','동일한 나이로 묘사되는 사람'),
        _rule(T+r'\s+(?:is|was)\s+(?:getting|feeling)\s+(?:older|younger|sick|tired|unwell)\b','strong','person','신체·연령 상태'),
        _rule(T+r'\s+(?:has|had)\s+(?:a\s+similar\s+condition|a\s+fever|an\s+illness)\b','strong','person','의학적 상태'),
        _rule(T+r'\s+(?:would|used\s+to|will)\s+(?:spend|ask|visit|read|write|talk|help|teach|come|go|leave)\b','strong','person','인물의 과거 습관·행동'),
        _rule(T+r'\s+lets\s+out\s+(?:a|an)\s+(?:deep\s+)?(?:sigh|laugh|cry)\b','strong','person','신체·감정 행동'),
        _rule(T+r'\s+(?:isn[\'’]t|is\s+not)\s+around\s+to\s+(?:help|wash|teach|tell)\b','strong','person','인물 부재와 행동'),
        _rule(T+r'\s+(?:just|first|also|usually|always|often|rarely|never|still)\s+(?:'+_PERSON_VERBS+r')\b','strong','person','인물 발화의 시점·빈도'),
        _rule(T+r'\s+(?:just|first|also|usually|always|often|rarely|never|still)\s+(?:'+_ACTIONS+r')\b','medium','person','부사를 동반한 동작 주어'),
        _rule(T+r'\s+(?:taught|let|lets|helped|made|asked|wanted)\s+(?:me|him|her|us|them)\s+(?:to\s+)?(?:stay|go|come|learn|work|talk|live|study)?\b','strong','person','인물 대상 행위·허락'),
        _rule(r'\b(?:a|an)\s+(?:human\s+)?(?:'+_HUMAN_ROLES+r')\s+(?:like|named|called)\s+'+T+r'\b','strong','person','인물 신분을 밝히는 비교·호명'),
        _rule(T+r'\s+(?:will|would|can|could|may|might|should|must)\s+(?:(?:not|never|still|also|just)\s+){0,2}(?:spend|catch|scold|ask|tell|say|go|come|help|visit|meet|know|teach|speak|leave|return|agree|wait|do|make|send)\b','strong','person','조동사 뒤 명시적 인물 행동'),
        _rule(r'\b(?:ask|asked|consult|consulted|meet|met|greet|greeted|visit|visited|hugged|kissed|thanked|scolded|invited|apologized\s+to|meeting|helping|see|saw)\s+'+T+r'\b','strong','person','만남·질문·대인 행위의 대상'),
        _rule(r'\b(?:I\s+am\s+afraid\s+of|I[\'’]m\s+afraid\s+of)\s+'+T+r'\b','strong','person','인물에 대한 두려움 표현'),
        _rule(r'\b(?:talked|spoke|chatted|whispered|argued|conversed)\s+(?:directly\s+)?(?:with|to)\s+'+T+r'\b','strong','person','실제 대화 상대'),
        _rule(r'\b(?:explained|reported|said|told|wrote|replied|responded|listened)\s+(?:[^.!?\n]{0,75}?\s+)?to\s+'+T+r'\b','strong','person','정보·발화의 명시적 수신자'),
        _rule(r'\b(?:sent|gave|handed|brought|delivered|returned|showed|reported)\b[^.!?\n]{0,70}?\bto\s+'+T+r'\b','strong','person','물품·정보를 받는 대상'),
        _rule(r'\b(?:heard|learned|found\s+out)\b[^.!?\n]{0,45}?\bfrom\s+'+T+r'\b','strong','person','직접 소식·정보를 전달한 인물'),
        _rule(T+r'\s+(?:has|had)\s+(?:a\s+)?(?:fever|headache|cold|illness|birthday|daughter|son|mother|father)\b','strong','person','생리·인물 관계 서술'),
        _rule(r'\b(?:scolding|lecture|warning)\s+from\s+'+T+r'\b','strong','person','꾸지람·경고를 한 사람'),
        _rule(r'\b(?:explain|explained|describe|described|update|updated)\s+(?:[^.!?\n]{0,90}?)?\s+to\s+'+T+r'\b','strong','person','상황을 설명받는 상대'),
        _rule(T+r'\s*(?:[\'’]s)\s+(?:in\s+charge|food|handwriting)\b','strong','person','책임자·사적인 정보'),
        _rule(r'\b(?:What|Why|How|Where|When)\s+did\s+'+T+r'\s+and\s+[A-Z][a-z]{2,}\s+(?:say|ask|tell|think|do)\b','strong','person','두 인물의 발화·행동'),
        _rule(T+r'\s+and\s+[A-Z][a-z]{2,}\s+(?:might|could|would|will|can)\s+(?:know|tell|ask|help|remember)\b','strong','person','두 인물의 정보·행동'),
        # Informative but weaker surface cues. Never force when unsupported.
        _rule(T+r'\s+(?:'+_ACTIONS+r')\b','medium','person','행동·소유 동사 주어'),
        _rule(T+r'\s+(?:also|just|first|usually|often|always|recently|still)\s+(?:'+_ACTIONS+r')\b','medium','person','행동 주체와 부사'),
        _rule(T+r'(?:[\'’]s)\s+(?:flowers?|plants?|seeds?|food|garden|research|notes|house|room|machine|analyzer|lab)\b','medium','person','소유격·관계 명사'),
        _rule(T+r'\s+(?:has|had|owns)\s+(?:(?:a|the|some|many|real|beautiful|special|lot\s+of)\s+){0,3}(?:flowers?|plants?|seeds?|books|food)\b','medium','person','소유·재배 관계'),
        _rule(r'\b(?:work|working|worked|research|researching|study|studied|travel|traveled|travelled)\b[^.!?\n]{0,35}?\bwith\s+'+T+r'\b','weak','person','협업 또는 도구 사용의 양면적 관계'),
        _rule(T+r'\s+(?:and|or)\s+[A-Z][a-z]{2,}\b','weak','person','다른 고유명사와 병렬'),
        _rule(T+r'\s+(?:(?:surely|really|truly)\s+)?(?:is|was|seems)\s+(?:amazing|great|wonderful|important)\b','weak','person','평가 형용사만 존재'),
    ]
    for rule in general+person: find(rule)
    # Legacy pattern modules become *named evidence sources*, NOT a direct
    # approval rule. The excerpt must actually contain this occurrence.
    for helper, module in ((G.evidence,'english_grammar'),(REL.evidence,'english_relation')):
        candidate=helper(term,plain)
        if not candidate:continue
        excerpt=str(candidate.get('excerpt',''))
        em=re.search(re.escape(excerpt),plain,re.I) if excerpt else None
        if em is None or not (em.start()<=match.start() and em.end()>=match.end()):continue
        reason=str(candidate.get('reason',''))
        weaker=any(k in reason for k in ('연구 물품','소유','재배','기계','장비','가치','동행','연구','실물','출처','상대와 토론'))
        # A finite verb is not proof of a *person*: a fish, robot, process,
        # organization or abstract subject can also act. Ordinary actor-verb
        # patterns require independent corroboration before name application.
        if '인물 행동·발화 동사' in reason and not re.search(
                r'\b(?:said|says|asked|asks|told|tells|replied|whispered|shouted|laughed|sighed|cried|scolded|apologized|smiled)\s*$',excerpt,re.I):
            weaker=True
        rows.append({'source':module,'polarity':'person',
                     'strength':'medium' if weaker else 'strong',
                     'reason':reason,'excerpt':excerpt[:130],
                     'span':[match.start(),match.end()]})
    # Case is only a warning and visual [pos] never proves a person.
    return rows


def _context_evidence(term,row,corpus):
    """Verified, scoped context is not interchangeable with local syntax."""
    if not isinstance(corpus,dict):return []
    game=str(row.get('game',''))
    uses=C.term_speaker_count(term,corpus,game)
    out=[]
    identity_fields=C.term_identity_sources(term,corpus,game)
    if identity_fields:
        sid,en=identity_fields[0]
        out.append({'source':'same_game_identity_field','polarity':'person','strength':'support',
                    'reason':f'같은 게임의 영어 NPC·발신자 필드 {len(identity_fields)}건 확인 (개별 용례 확정 아님)',
                    'excerpt':en[:100],'span':None,'source_id':sid})
    if uses>=2:
        out.append({'source':'same_game_speaker_corpus','polarity':'person','strength':'support',
                    'reason':f'같은 게임에서 영어 화자 접두어로 {uses}회 확인 (개별 용례 확정 아님)',
                    'excerpt':'','span':None,'source_rows':uses})
    idx=corpus.get('context_index')
    uid=str(row.get('row_uid',''))
    if idx is not None and uid in idx.lookup:
        p=idx.preview(uid,limit=11)
        sender=[]
        for item in p['items']:
            if item['is_target']:continue
            if (('발신자' in item['part'] or '화자' in item['part']) and
                re.search(r'(?<!\w)'+re.escape(term)+r'(?!\w)',item.get('english',''),re.I)):
                sender.append(item)
        if sender:
            a=sender[0]
            out.append({'source':'linked_document_role','polarity':'person','strength':'support',
                        'reason':'확인된 동일 문서의 발신자·화자 단서 (현재 언급의 의미는 미확정)',
                        'excerpt':a['english'][:100],'span':None,'source_id':a['source_id']})
    return out


def classify(term,row,corpus=None):
    english=str(row.get('english',''))
    term=str(term or '').strip()
    if not term:return _empty('empty term')
    plain=G.clean_markup(english)
    pattern=re.compile(r'(?<!\w)'+re.escape(term)+r'(?!\w)',re.I)
    found=list(pattern.finditer(plain))
    if not found:return _empty('term not found')
    links=_context_evidence(term,row,corpus)
    sid=str(row.get('source_id','')).casefold()
    dataset=str(row.get('dataset','')).casefold()
    all_mentions=[]
    for m in found:
        evidence=_evidence(term,plain,m,row,corpus)
        # Explicit speaker label only on actual dialogue data, not source-ID text.
        if (str(row.get('dataset','')).lower()=='dialogue'
            and re.match(r'^\s*'+re.escape(term)+r'\s*:\s*\S',plain,re.I)
            and m.start()==re.search(pattern,plain).start()):
            evidence.append({'source':'english_speaker_label','polarity':'person','strength':'strong',
                             'reason':'실제 대사 첫머리의 화자 레이블','excerpt':plain[:65],'span':[m.start(),m.end()]})
        # A structured sender/author field is evidence only when the English
        # field ITSELF actually names this candidate as a sender/signatory.
        if (dataset=='localization' and
            re.search(r'(?:^|_)(?:sender|from_name|author_name)(?:_|$)',sid) and
            len(plain.strip())<=130 and
            (plain.strip().casefold()==term.casefold() or
             re.search(r'(?<!\w)'+re.escape(term)+r'\s*(?:\([^)]{0,80}\))?\s*$',plain,re.I) or
             re.search(r'^\s*'+re.escape(term)+r'\s*[,;(]',plain,re.I))):
            evidence.append({'source':'structured_sender_role','polarity':'person',
                             'strength':'strong','reason':'영어 발신자 필드에 실제 이름·서명이 존재',
                             'excerpt':plain[:90],'span':[m.start(),m.end()]})
        # An NPC title is a field with an explicitly named entity, not an
        # inference from its Source ID. Require EN text to be exactly the name.
        if (dataset=='localization' and re.search(r'(?:^|_)npc_(?:title|name)(?:_|$)',sid)
            and plain.strip().casefold()==term.casefold()):
            evidence.append({'source':'structured_npc_name','polarity':'person',
                             'strength':'strong','reason':'영어 NPC 이름 필드가 정확히 일치',
                             'excerpt':plain[:90],'span':[m.start(),m.end()]})
        # A lower-case *mention*, not a lower-case character-name speaker,
        # is a negative cue for technical/common noun senses.
        if term[:1].isupper() and m.group()==m.group().lower() and not any(
                x['source']=='english_speaker_label' for x in evidence):
            evidence.append({'source':'english_lowercase','polarity':'general','strength':'support',
                             'reason':'소문자 표기 (단독으로 일반어를 확정하지 않음)','excerpt':m.group(),'span':[m.start(),m.end()]})
        before=plain[max(0,m.start()-10):m.start()]
        if re.search(r'\b(?:the|a|an)\s+$',before,re.I):
            evidence.append({'source':'english_determiner','polarity':'general','strength':'support',
                             'reason':'일반명사도 가능한 관사 앞자리','excerpt':before.strip()+' '+m.group(),
                             'span':[m.start(),m.end()]})
        # Cross-row name coordination is only usable when BOTH people are
        # independently identified by actual dialogue speaker prefixes.
        coordinated=C.coordination_evidence(term,plain,corpus,row.get('game',''))
        if coordinated:
            excerpt=coordinated['excerpt']
            hit=re.search(re.escape(excerpt),plain,re.I)
            if hit and hit.start()<=m.start() and hit.end()>=m.end():
                evidence.append({'source':'verified_speaker_coordination',
                                 'polarity':'person','strength':'strong',
                                 'reason':coordinated['reason'],'excerpt':excerpt,
                                 'span':[m.start(),m.end()]})
        strong_p=any(x['polarity']=='person' and x['strength']=='strong' for x in evidence)
        strong_g=any(x['polarity']=='general' and x['strength']=='strong' for x in evidence)
        medium_p=any(x['polarity']=='person' and x['strength']=='medium' for x in evidence)
        support=any(x['polarity']=='person' and x['strength']=='support' for x in links)
        lowercase=any(x['source']=='english_lowercase' for x in evidence)
        determiner=any(x['source']=='english_determiner' for x in evidence)
        # Genuine conflicts are not collapsed to a confident decision.
        if strong_g and strong_p:
            kind='unknown';confidence='conflict'
        elif strong_g:
            kind='general';confidence='strong'
        elif strong_p and not lowercase and not determiner:
            kind='person_cue';confidence='strong'
        elif strong_p and (lowercase or determiner):
            kind='unknown';confidence='conflict'
        elif medium_p and support and not lowercase:
            kind='person_cue';confidence='corroborated'
        else:
            kind='unknown';confidence='insufficient'
        all_mentions.append({'start':m.start(),'end':m.end(),'text':m.group(),
                             'kind':kind,'confidence':confidence,'evidence':evidence})
    kinds={x['kind'] for x in all_mentions}
    if len(kinds)>1:
        kind='unknown';confidence='mixed_mentions'
    else:
        kind=all_mentions[0]['kind']
        confidence=all_mentions[0]['confidence'] if len(all_mentions)==1 else (
            'strong' if all(x['confidence']=='strong' for x in all_mentions) else 'insufficient')
    if kind=='person_cue' and all(any(e['source']=='english_speaker_label' for e in mention['evidence']) for mention in all_mentions):
        kind='speaker'
    # If repeated mentions are all the same confident kind, keep it; a single
    # unknown mention makes the row undecidable for SOURCE-ID-wide operations.
    if len(all_mentions)>1 and any(x['kind']=='unknown' for x in all_mentions):
        kind='unknown';confidence='mixed_or_ambiguous_mentions'
    person_evidence=[x for m in all_mentions for x in m['evidence'] if x['polarity']=='person']
    general_evidence=[x for m in all_mentions for x in m['evidence'] if x['polarity']=='general']
    # High confidence auto-action is narrower than the displayed classification.
    auto_ok=(kind in ('person_cue','speaker') and confidence=='strong'
             and not any(x['strength']=='strong' for x in general_evidence)
             and all(m['kind']=='person_cue' or kind=='speaker' for m in all_mentions))
    evidence=person_evidence+general_evidence+links
    priority={'strong':0,'medium':1,'support':2,'weak':3}
    evidence.sort(key=lambda x:priority.get(x['strength'],4))
    if kind=='unknown' and (confidence=='conflict' or 'mixed' in confidence):
        unknown_reason='상반되거나 서로 다른 용례가 같은 행에 존재'
    elif kind=='unknown' and support:
        unknown_reason='관련 인물 단서는 있으나 현재 문장 용례의 직접 증거가 부족'
    elif kind=='unknown':
        unknown_reason='현재 문장에서 인물·일반어 근거가 충분하지 않음'
    else:
        unknown_reason=''
    main=evidence[0] if evidence else None
    return {'kind':kind,'confidence':confidence,'evidence':evidence[:12],
            'mentions':all_mentions,'contradictions':bool('conflict' in confidence or 'mixed' in confidence),
            'auto_apply_eligible':auto_ok, 'reason':(
                (main['reason']+(': '+main['excerpt'] if main['excerpt'] else '')) if main and kind!='unknown'
                else unknown_reason),
            'classifier_version':VERSION,
            'missing_evidence':unknown_reason}


def _empty(why):
    return {'kind':'unknown','confidence':'insufficient','evidence':[],
            'mentions':[],'contradictions':False,'auto_apply_eligible':False,
            'reason':why,'classifier_version':VERSION,'missing_evidence':why}
