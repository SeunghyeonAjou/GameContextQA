#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Additional conservative English grammatical roles for person-name senses.

This does not infer the meaning of [pos], use Korean model/reference text, or
turn an entity's Source ID into a person name. All rules require a textual role.
"""
from __future__ import annotations
import re
from entity_grammar import clean_markup

# More predicates than the small fixed-list first pass; only ones where an
# explicit animate agent / address / interpersonal role is strongly suggested.
_ACTOR = (r'would\s+(?:spend|go|take|leave|meet|ask|teach|stay|help|give|work|come|write|send|bring|try|want|need)|'
          r'(?:could|can|should|will|might|may|must)\s+(?:know|tell|visit|meet|ask|help|go|stay|send|bring|find|teach)|'
          r'did\s+not\s+(?:agree|want|come|go|ask|help|know)|didn[\x27’]t\s+(?:agree|want|come|go|ask|help|know)|'
          r'(?:has|have|had)\s+(?:taught|written|wrote|stepped|seen|known|sent|found|taken)|'
          r'(?:used|wrote|sent|agreed|agrees|taught|let|lets|researched|researches|studies|studied|needed|needs|happened\s+to\s+(?:step|leave|come|go))\b')

# Human properties, not just any owned research or unnamed technical artifact.
_PERSONAL_POSSESSION = (r'food|handwriting|strained\s+lower\s+back|(?:lower\s+)?back|'
                        r'clothes|pocket|bed|room|lunch|dinner|breakfast|parents|'
                        r'family|voice|face|fingers|birthday|signature|'
                        r'(?:research\s+)?notes|(?:research\s+)?machines?|'
                        r'(?:special\s+)?plants|flowers|garden')


def evidence(term, english):
    """Return {kind,reason,excerpt} on an explicit person-role match, else None.

    No action is taken on existing approvals or translations.
    """
    e = clean_markup(english)
    t = re.escape(str(term or '').strip())
    if not t or not re.search(r'(?<!\w)'+t+r'(?!\w)',e,re.I):
        return None
    T=r'(?<!\w)'+t+r'(?!\w)'
    # Patterns are sorted by the strength / specificity of the evidence.
    patterns = [
        # Explicit identities, addresses, and appositions outrank ambiguous
        # surface punctuation or topic-related co-occurrence.
        (r'\b(?:human\s+doctor|researcher|scholar|person|friend|sister|brother|mom|dad)\s+(?:as\s+well\s*,?\s*just\s+)?like\s+'+T+r'\b', '인물 역할에 대한 비교'),
        (r'\b(?:want|wanted|need|needed|ask|asked|persuaded|persuade)\s+'+T+r'\s+to\s+(?:live|stay|visit|help|go|come|work|teach|meet|leave|join|stop)\b', '인물에게 생활·행동을 요청함'),
        (r'\b(?:What\s+did|Why\s+did|When\s+did|How\s+did)\s+'+T+r'\s+and\s+[A-Z][A-Za-z-]{2,35}\s+(?:say|tell|ask|do|think)\b', '두 이름을 발화·행동의 공동 주체로 명시'),
        (r'\b(?:go|going|went|walk|walked|walking|head|headed|travel|traveled|travelled)\s+[^.?!\n]{0,65}?\s+with\s+'+T+r'\b', '함께 이동한 인물 동행자'),
        (r'\b(?:met|meet|meeting|visited|visit|visiting|greeted|greet|greeting)\s+'+T+r'\b', '만남·방문의 상대'),
        (r'\bit\s+was\s+'+T+r'\s+who\s+(?:asked|told|said|helped|visited|wanted|invited|called|brought)\b', '행동 주체를 밝히는 강조 구문'),
        (r'\b(?:brought|delivered|made|prepared|saved|carried)\s+(?:[^.?!\n]{2,65}?\s+)?for\s+'+T+r'\b', '물품을 준비해 준 상대'),
        (T+r'\s*\?\s*(?:Then\s+)?(?:she|he)\s+(?:is|was|has|had|must|can|could|will|would)\b', '이름 질문 뒤 인물 대명사'),
        (r'\b(?:it|this|that)(?:\s+(?:is|was)|[\x27’]s)\s+from\s+'+T+r'\s*[,?!]\s*(?:right|isn[\x27’]t\s+it)\b', '물품을 보낸 인물 확인 질문'),
        (T+r'\s*(?:\x27s|’s)\s+(?:[A-Z][A-Za-z]+\s+)?(?:Analyzer|Machine|Device|Lab\s+Notebook|Flower\s+Seed)\b', '인물의 명명된 연구 물품·장비'),
        (T+r'\s*(?:\x27s|’s)\s*!?\s*(?:is|are)?\s*[.!?]?\s*$', '소유격만 남은 능력·소유 비교'),
        (r'\bas\s+(?:good|skilled|capable|talented)\s+as\s+'+T+r'(?:\x27s|’s)\b', '개인의 숙련도를 비교함'),
        (T+r'\s+(?:agrees|agress|disagrees)\s+with\s+[^.?!\n]{3,75}\b', '동의·반대하는 판단 주체'),
        (T+r'\s+has\s+(?:a\s+lot\s+of|many|some)\s+(?:beautiful\s+|special\s+|rare\s+)?(?:plants|flowers|seeds)\b', '식물을 보유·재배하는 주체'),
        (r'\b(?:And|and)\s+[^.?!\n]{0,70}?\b'+T+r'\s*\.{2,}\s*so\s+many\s+people\b', '다른 인물과 함께 나열된 사람 목록'),
        (r'\bfrom\s+(?:books|documents|people)\s*,\s*from\s+'+T+r'\s*,\s*and\s+from\s+you\b', '책·인물·청자에게서 얻은 정보 출처'),
        (r'\b(?:I\s+believe|I\s+trust|I\s+think)\s+'+T+r'\s*,\s*[^.?!\n]{0,65}(?:the\s+mayor|big\s+sis|my\s+friends?|people)\b', '다른 인물과 신뢰 관계로 나열됨'),
        (T+r'\s+and\s+[A-Z][A-Za-z-]{2,35}\s+(?:might|may|could|will|would)\s+(?:know|ask|answer|tell|help|remember|come)\b', '둘이 정보를 알고 있거나 답할 수 있는 주체'),
        (r'\b\w+\s+[^.?!\n]{0,60}\b'+T+r'\s*\(?(?:she|he)\s+(?:asked|told|said|sent|gave|made)\b', '이름과 다음 인물 대명사의 발화 연계'),
        # The speaker directly addresses the named listener, with exclamation,
        # hesitation, followed by a question or first-person speech.
        (T+r'\s*[!?]\s*(?:I\b|What\b|Why\b|How\b|Where\b|Are\b|Can\b|Did\b|Do\b|Have\b|I[\x27’]ve\b)', '상대에게 직접 묻거나 호명함'),
        (T+r'\s*(?:\.{2,}|…|,)\s*(?:I\b|I[\x27’](?:m|ve|ll)\b|you\b|to\s+be\s+honest\b|Can\b|Could\b|What\b)', '이름을 부른 뒤 직접 대화함'),
        (r'\b(?:I\s+am|I[\x27’]m)\s+'+T+r'\s*,\s*(?:an?\s+)?(?:plant\s+)?(?:researcher|doctor|scientist|botanist|person|medic|teacher|resident)\b', '자기소개와 직업·인물 역할'),
        (r'\bResident\s+ID\s*:\s*'+T+r'\b', '주민 식별자의 명시적인 인물 역할'),
        (T+r'\s*,\s*(?:an?\s+)?(?:amazing|renowned|great|famous|brilliant|young|old|experienced)?\s*(?:researcher|doctor|scholar|botanist|scientist|teacher|person|woman|man)\b', '인물의 직업·신분을 덧붙인 동격'),
        (r'\b(?:human\s+doctor|researcher|scholar|person|friend|sister|brother|mom|dad)\s+(?:as\s+well\s*,?\s*just\s+)?like\s+'+T+r'\b', '인물 역할에 대한 비교'),
        (T+r'\s*(?:\x27s|’s)\s+in\s+charge\b', '책임자의 인물 역할'),
        (T+r'\s+(?:'+_ACTOR+r')\b', '인물의 행동·인지·발화 또는 의무 표현'),
        (T+r'\s+(?:(?:also|just|first|usually|often|always|never|sometimes|recently)\s+){0,2}(?:'+_ACTOR+r')\b', '인물 행동 동사와 부사'),
        # Recipient or person-target of explicitly informational communication.
        (r'\b(?:explain|explained|describe|described|update|updated|report|reported|tell|told)\s+(?:(?:to|for)\s+)?'+T+r'\s+(?:in\s+detail|about|on|where|that|how)\b', '설명·보고를 받는 인물'),
        (r'\b(?:explain|explained|describe|described|update|updated)\s+(?:[^.!?\n]{1,70}?)\s+to\s+'+T+r'\b', '정보를 전달받는 대상'),
        (r'\b(?:get|getting|got|take|taking|took)\s+(?:a\s+)?scolding\s+from\s+'+T+r'\b', '꾸지람을 하는 인물'),
        (r'\b(?:go|going|went|come|coming|came)\s+to\s+(?:see|visit|meet|help|find)\s+'+T+r'\b', '직접 방문·만남의 대상'),
        (r'\b(?:for|from|with)\s+'+T+r'\s+(?:to\s+(?:conduct|study|research|ask|speak|meet|help)|she\b|he\b)', '전치사 뒤 인물 행동·대명사'),
        (T+r'\s*(?:\x27s|’s)\s+(?:'+_PERSONAL_POSSESSION+r')\b', '인물의 신체·생활 물품·개인 기록'),
        # A third-person pronoun resumed immediately after a clause where X is
        # the logical subject. Avoid paragraphs with multiple potential agents.
        (T+r'\s*[,;]\s*(?:he|she)\s+(?:asked|said|told|went|came|has|had|was|is|would|will|could|can)\b', '인물 지칭 후 성별 대명사 이어받기'),
        (T+r'\s+(?:has|had|owns|owned)\s+(?:(?:a|an|the|some|many)\s+)?(?:real\s+)?(?:flowers|plants|seeds|books)\b', '인물의 구체적인 소유·재배 활동'),
        (r'\bOnly\s+'+T+r'\s+has\s+real\s+(?:flowers|plants|seeds)\b', '실물 소유의 명시적 주체'),
        # These statements name someone as a sender of actual objects, not
        # generic 'from alchemy' (a technical discipline could be the source).
        (r'\b(?:it|this|that)\s+(?:is|was|\x27s)\s+(?:actually\s+)?from\s+'+T+r'\s*[,;.?!]\s*(?:she|he|I\b)', '선물·물품 출처와 인물 대명사 연결'),
        (r'\b(?:I\s+believe|I\s+trust|I\s+think)\s+'+T+r'\s*,\s*[^.?!\n]{0,65}(?:the\s+mayor|big\s+sis|my\s+friends?|people)\b', '다른 인물과 신뢰 관계로 나열됨'),
        (T+r'\s*,\s*[^.?!\n]{0,75}\b(?:so\s+many\s+people|all\s+my\s+friends)\b', '다른 사람들과 명시적인 인물 목록'),
    ]
    for p,reason in patterns:
        m = re.search(p,e,re.I)
        if m:
            return {'kind':'person_cue','reason':reason,'excerpt':m.group(0)[:120]}
    return None
