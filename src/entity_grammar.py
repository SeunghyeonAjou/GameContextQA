#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Conservative, English-only *evidence* for a named entity as a person.

The patterns are grammatical signals, not translations, and do not depend on
Doloc, Alchemy, Source IDs, model Korean or a Korean reference. A visual markup
such as [pos] is deliberately *not* treated as a person tag.
"""
from __future__ import annotations
import re

# Prefer events/conditions that require an animate agent, not arbitrary verbs
# such as 'research', 'matters', 'works' or 'is amazing'.
_ANIMATE_ACTIONS = (
    'plugs','unplugs','connects','disconnects','takes','took','adds','added','gives','gave',
    'hands','handed','pats','pat','rubbed','rubs','winks','winked','smiles','smiled','straightens','straightened',
    'sits','sat','stands','stood','raises','raised','puts','put','places','placed',
    'closes','closed','opens','opened','looks','looked','sees','saw','finds','found',
    'asks','asked','tells','told','said','says','explains','explained','mentions',
    'mentioned','lectures','lectured','chased','chases','scolded','scolds',
    'watches','watched','keeps','kept','catches','caught','meditates','meditated',
    'sighs','sighed','laughs','laughed','cries','cried','spoke','speaks',
    'gave','gives','invites','invited','comes','came','goes','went',
)
# Modals / finite aspect markers. Avoid accepting every token following a modal.
_MODAL_ACTIONS = (
    'catch','scold','ask','tell','say','explain','mention','give','take','bring',
    'come','go','leave','return','help','meet','find','call','visit','wash',
    'stay','sleep','teach','speak','talk','sit','stand','be','make','deliver',
    'appear','work','do','read','write',
)
_AGE_PHRASES = ('the same age','older than','younger than','a gentle person',
                'a kind person','a good person','a doctor','a researcher',
                'a scientist','a botanist','a woman','a man','a girl','a boy')


def clean_markup(text):
    """Strip presentation markup but preserve its contents, variables and text."""
    plain=re.sub(r'</?[A-Za-z][^<>]{0,180}>', '', str(text))
    # Game-specific tags are deliberately not semantically classified.
    return re.sub(r'\[/?[A-Za-z][A-Za-z0-9_=-]{0,100}\]', '', plain)


def evidence(term, english):
    """Return reproducible, local textual evidence or None.

    Do not use translation output or infer a relationship from [pos]/[noun].
    """
    e=clean_markup(english)
    t=re.escape(str(term).strip())
    if not t or not re.search(r'(?<!\w)'+t+r'(?!\w)',e,re.I):return None
    term_bound=r'(?<!\w)'+t+r'(?!\w)'
    # A modest list of person-specific English predicates/relations. A generic
    # metaphoric statement ('Alchemy is amazing') remains uncertain.
    patterns=[
        (r'\b'+t+r'\s+(?:is|was)\s+(?:'+ '|'.join(re.escape(v) for v in _AGE_PHRASES)+r')\b', '명시적 인물·나이 서술'),
        (r'\b'+t+r'\s+(?:is|was)\s+(?:a\s+)?(?:good\s+one\s+herself|good\s+one\s+himself)\b', '인물 대명사를 동반한 인물 서술'),
        (r'\b'+t+r'\s+(?:has|had)\s+(?:a\s+similar\s+condition|a\s+medical\s+condition|a\s+fever|an?\s+illness)\b', '인물의 건강 상태 서술'),
        (r'\b'+t+r'\s+(?:isn\x27t|is\s+not)\s+(?:getting\s+any\s+younger|feeling\s+well)\b', '인물의 나이·상태 서술'),
        (r'\b'+t+r'\s+(?:(?:also|just|first|usually|always|rarely|surely|often|recently|still)\s+){0,2}(?:'+ '|'.join(sorted(set(_ANIMATE_ACTIONS),key=len,reverse=True))+r')\b', '인물 행동·발화 동사'),
        (r'\b'+t+r'\s+(?:can|could|will|would|should|may|might|must|shall|won\x27t|can\x27t|cannot)\s+(?:(?:just|also|still|even|not|never|usually)\s+){0,2}(?:'+ '|'.join(sorted(set(_MODAL_ACTIONS),key=len,reverse=True))+r')\b', '조동사 뒤 인물 행동'),
        (r'\b'+t+r'\s+(?:had|has|have)\s+to\s+(?:ask|tell|go|help|meet|leave|return|visit|find|come|tell|write)\b', '의무·필요 표현과 인물 행동'),
        (r'\b'+t+r'\s+lets\s+out\s+(?:a|an)\s+(?:deep\s+)?(?:sigh|laugh|cry)\b', '인물의 신체·감정 행동'),
        (r'\b'+t+r'\s+(?:and|or)\s+[A-Z][a-z]{2,}\s+(?:live|lived|are|were|went|came|visited|met|talked|spoke|will|can)\b', '병렬 주어의 인물 행동'),
        (r'\b(?:told|tell|asked|ask|warned|warn|helped|help|helping|called|call|calling)\s+'+t+r'\s+(?:everything|about|take\s+care|to\s+help|to\s+come)\b', '인물 대상 발화·도움'),
        (r'\b(?:see|saw|watch|watched|hear|heard)\s+'+t+r'\s+(?:place|take|give|put|sit|stand|speak|walk|leave|come|go)\b', '목격·청취된 인물 행동'),
        (r'\b(?:draw|drew|drawing|pulled|pull)\s+'+t+r'\s+in\s+to\s+(?:mediate|help|assist|intervene)\b', '중재·도움을 요청받는 인물'),
        (r'\b(?:pat|patted|hug|hugged|kiss|kissed|scold|scolded|follow|followed)\s+'+t+r'\s+(?:on\s+the\s+back|on\s+the\s+head|on\s+the\s+shoulder)?\b', '인물 대상의 직접 행동'),
        (r'\b'+t+r'\s+isn\x27t\s+around\s+to\s+(?:help|clean|wash|tell|teach)\b', '인물 부재와 인물 행동'),
        # Direct address is especially useful in very short dialogue strings.
        # The vocative must have a conversational cue, not merely a capital.
        (r'\b(?:hey|hello|hi|dear|goodbye|bye|thanks|thank\s+you|sorry)\s*[,!]\s*'+t+r'\s*[.!?,]?', '직접 호명·인사'),
        (r'(?<!\w)'+t+r'\s*[,!]\s*(?:can|could|would|will|are|do|did|have|please|listen|look|come|wait|stop|help|tell|show|say|remember)\b', '이름을 부른 뒤 상대에게 말함'),
        (r'\b(?:excuse\s+me|pardon\s+me)\s*[,!]\s*'+t+r'\b', '상대에게 직접 말을 거는 표현'),
        # Explicit human roles, family links, body and biological conditions.
        (r'\b'+t+r'\s+(?:has|had)\s+(?:(?:a|an|the)\s+)?(?:daughter|son|mother|father|sister|brother|husband|wife|child|birthday|headache|cold|fever)\b', '인물의 가족·신체 정보'),
        (r'\b'+t+r"(?:'s|’s)"+r'\s+(?:hands?|fingers?|arms?|legs?|shoulders?|face|hair|eyes?|mouth|birthday|parents?|mother|father|sister|brother|bedroom)\b', '인물의 신체·가족·생활 정보'),
        (r'\b'+t+r'\s+(?:felt|feels|seemed|seems|looks|looked|was|is)\s+(?:(?:very|really|a\s+little|quite|so)\s+)?(?:tired|hungry|thirsty|sick|ill|asleep|afraid|nervous|worried|unwell|pregnant|exhausted)\b', '인물의 생리·감정 상태'),
        (r'\b'+t+r'\s+(?:was|is|has\s+been|had\s+been)\s+(?:born|hospitalized|arrested|married|injured|asleep)\b', '인물의 생애·상태'),
        # A preposition alone is NOT evidence; its governing verb must denote
        # an interaction with a person. 'work with Alchemy' stays ambiguous.
        (r'\b(?:spoke|talked|chatted|whispered|argued|conversed|negotiated|discussed)\s+(?:directly\s+)?(?:to|with)\s+'+t+r'\b', '대화 상대를 가리키는 전치사 구문'),
        (r'\b(?:asked|apologized|wrote|replied|responded|listened|reported|confessed)\s+(?:directly\s+)?to\s+'+t+r'\b', '발화·응답 대상 전치사 구문'),
        (r'\b(?:a|the|my|her|his|your)\s+(?:letter|message|invitation|reply|note|gift)\s+(?:to|from|for)\s+'+t+r'\b', '편지·초대·선물의 인물 수신자·발신자'),
        (r'\b(?:hugged|greeted|thanked|scolded|consoled|comforted|invited|met|visited|kissed)\s+'+t+r'\b', '사람을 대상으로 하는 명시적 행동'),
        # Mission objectives usually use imperative human interaction and are
        # not marked with a dialogue speaker prefix.
        (r'\b(?:ask|asked|asking|consult|consulted|consulting|meet|met|greet|greeted|find|found|visit|visited|thank|thanked)\s+'+t+r'\b', '인물에게 질문·상담·방문하는 동작'),
        (r'\b(?:talk|chat|speak|chatted|spoke|talked)\s+(?:(?:directly|again|briefly|first)\s+)?(?:to|with)\s+'+t+r'\b', '명시적인 대화 상대'),
        (r'\b(?:ask|asked|asking|talk|talked|chat|chatted|speak|spoke)\s+[^.!?\n]{0,70}?\s+(?:with|to)\s+'+t+r'\b', '대화 상대와 목적을 명시한 표현'),
        (r'\b(?:report|reported|show|showed|bring|brought|take|took|send|sent|deliver|delivered|hand|handed|give|gave|return|returned|pass|passed)\s+(?:[^.!?\n]{1,75}?)?\s+to\s+'+t+r'\b', '물건·정보를 받는 구체적인 수신자'),
        (r'\b(?:hear|heard|learn|learned|found\s+out)\s+[^.!?\n]{0,60}?\s+from\s+'+t+r'\b', '이야기를 직접 전한 인물'),
        (r'\b(?:records|seeds|supplies|samples|notes|flowers|plants)\s+(?:were\s+)?(?:brought|sent|delivered|received)\s+from\s+'+t+r'\b', '물품·기록의 인물 발신자'),
        (r'\b(?:discuss|discussed|argue|argued|share|shared|coordinate|coordinated)\s+(?:[^.!?\n]{0,85}?)\s+with\s+'+t+r'\b', '상대와 토론·협력하는 행위'),
        (r'\b'+t+r"(?:'s|’s)"+r'\s+(?:place|backyard|garden|bedroom|house|home|room|balcony|birthday|authorization|permission|consent|signature|handwriting|letter|diary)\b', '인물 소유의 장소·허가·기록'),
        # Pronoun continuation, including a new sentence. Check only the
        # nearest clause so another named person's pronoun is not borrowed.
        # Expanded subject verbs: avoid broad 'works', 'research', 'matters'.
        (r'\b'+t+r'\s+(?:(?:still|just|suddenly|quietly|happily|softly|slowly)\s+){0,2}(?:nodded|nods|blinked|blinks|whispered|whispers|shouted|shouts|yelled|yells|shivered|shivers|trembled|trembles|knelt|kneels|bowed|bows|blushed|blushes|smirked|smirks|sneezed|sneezes|coughed|coughs|giggled|giggles|waved|waves|stared|stares|rushed|rushes|held|holds|reached|reaches|grabbed|grabs|reassured|reassures|complained|complains|confessed|confesses|apologized|apologizes|consoled|consoles|comforted|comforts)\b', '확장된 인물 행동·반응 동사'),
    ]
    for p,reason in patterns:
        m=re.search(p,e,re.I)
        if m:
            return {'kind':'person_cue','reason':reason,'excerpt':m.group(0)[:120]}
    # Strong local anaphora: the named subject is explicitly resumed by she/he
    # as the next clause/sentence subject. Do not treat generic 'it' this way.
    for named in re.finditer(term_bound,e,re.I):
        following=e[named.end():named.end()+105]
        candidate=re.match(r'^\s*(?:[,:;]\s*|[.!?]\s+)?(?:(?:is|was|will|would|can|could|might|may|should|must|has|had|does|did|seems|looks|appears|just|also|usually|often|always|rarely|really|quite|so|too|only|apparently|probably)\s+){0,3}[^.?!\n]{0,65}?[.!?;]\s+(She|He)\s+(?:is|was|has|had|will|would|can|could|does|did|seems|looks|said|told|asked|went|came|gave|took|made|left|lives|works)\b',following,re.I)
        if candidate:
            intervening=following[:candidate.start(1)]
            # Avoid attaching pronouns to a different intervening named entity.
            if not re.search(r'\b[A-Z][a-z]{2,}\b',intervening):
                return {'kind':'person_cue','reason':'문장 내 인물 대명사 이어받기','excerpt':e[named.start():named.end()+candidate.end(1)][:120]}
    return None


def marker_hints(term,english):
    """Expose tag evidence, *not* person classification."""
    t=re.escape(str(term or ''))
    hints=[]
    if t:
        for m in re.finditer(r'\[([A-Za-z][\w-]*)\]([^\[\]]{0,300})\[/\1\]',str(english),re.I):
            if re.search(r'(?<!\w)'+t+r'(?!\w)',m.group(2),re.I):
                hints.append('['+m.group(1)+']')
    return list(dict.fromkeys(hints))
