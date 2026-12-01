#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""English-only, per-workspace cross-row speaker evidence.

No reference translations, Korean model output, Source ID name matching or
user's application decisions are inputs. A verified speaker is a visible,
repeated English dialogue prefix `NAME: spoken words` (including lowercase speaker prefixes). This index *only*
helps resolve explicit coordination of two such names; it does not globally
force every mention of a name to be a person.
"""
from __future__ import annotations
import re
import threading
from collections import Counter
from collections import OrderedDict

# A very small process cache keyed by dict identity, with strong references
# to prevent a recycled id being accidentally applied to a different dataset.
_CACHE = OrderedDict()
_LOCK = threading.RLock()
_MAX_CACHED_WORKSPACES = 2
_SPEAKER = re.compile(r'^\s*([A-Za-z][A-Za-z-]{2,35}(?:\s+[A-Za-z][A-Za-z-]{2,25})?)\s*:\s*(?=\S)')
_META_PREFIXES = frozenset({'aside','narrator','system','choice','dialogue','description','note','tip','warning','info','quest','mission'})


def _build(rows):
    speakers_by_game = {}
    identity_field_rows = {}
    for row in rows.values():
        if str(row.get('dataset', '')).lower() == 'localization':
            sid=str(row.get('source_id','')).casefold()
            if (re.search(r'(?:^|_)(?:sender|from_name|author_name)(?:_|$)',sid)
                or re.search(r'(?:^|_)npc_(?:title|name)(?:_|$)',sid)):
                identity_field_rows.setdefault(str(row.get('game','')).casefold(),[]).append(
                    (sid,str(row.get('english',''))))
        if str(row.get('dataset', '')).lower() != 'dialogue':
            continue
        m = _SPEAKER.match(str(row.get('english', '')))
        if m and m.group(1).casefold() not in _META_PREFIXES:
            game = str(row.get('game', '')).casefold()
            speakers_by_game.setdefault(game, Counter())[m.group(1).casefold()] += 1
    # Cross-game mentions must never be merged. Two utterances per game are
    # required before a visible prefix becomes verified speaker evidence.
    by_game = {game:{n:c for n,c in counts.items() if c>=2}
               for game,counts in speakers_by_game.items()}
    # One scoped document index per in-memory corpus, built once. It carries
    # only English source rows and does not infer chronology for opaque IDs.
    document_index=None
    try:
        if len(rows)>=2 and all('row_uid' in r for r in rows.values()):
            from context_links import ContextIndex
            document_index=ContextIndex(rows.values())
    except (TypeError, ValueError, KeyError):
        document_index=None
    return {'speakers_by_game': by_game, 'identity_field_rows': identity_field_rows, 'context_index':document_index,
            'version': 'speaker-and-verified-docs-english-only-v4'}


def for_rows(rows):
    key = id(rows)
    with _LOCK:
        entry = _CACHE.get(key)
        if entry is not None and entry[0] is rows:
            _CACHE.move_to_end(key)
            return entry[1]
        context = _build(rows)
        _CACHE[key] = (rows, context)
        _CACHE.move_to_end(key)
        while len(_CACHE) > _MAX_CACHED_WORKSPACES:
            _CACHE.popitem(last=False)
        return context


def _speakers(context, game):
    if not context or not isinstance(context, dict):
        return {}
    by_game = context.get('speakers_by_game') or {}
    key = str(game or '').casefold()
    # For rows without a game name, only use the game-free index; never
    # merge verified speakers from two independent games.
    return by_game.get(key, {})


def coordination_evidence(term, english, context, game=''):
    """Evidence only if BOTH explicit names have independent dialogue turns.

    The second term can't be a sentence-initial capitalized noun or a game
    markup tag inferred to be a person. In isolation, 'Alchemy and Zenis?'
    must remain unknown, because metadata may not contain both speakers.
    """
    if not context or not isinstance(context, dict):
        return None
    known = _speakers(context, game)
    if known.get(str(term).casefold(), 0) < 2:
        return None
    import entity_grammar as G
    text = G.clean_markup(english)
    t = re.escape(str(term))
    checks = [
        re.compile(r'(?<!\w)' + t + r'\s+(?:and|or)\s+([A-Z][A-Za-z-]{2,35}(?:\s+[A-Z][A-Za-z-]{2,25})?)(?!\w)', re.I),
        re.compile(r'(?<!\w)([A-Z][A-Za-z-]{2,35})\s+(?:and|or)\s+' + t + r'(?!\w)', re.I),
    ]
    for p in checks:
        for match in p.finditer(text):
            other = match.group(1)
            if other.casefold() != str(term).casefold() and known.get(other.casefold(), 0) >= 2:
                return {'kind': 'person_cue',
                        'reason': '두 이름이 각각 영어 대사 화자로 검증된 병렬 표현',
                        'excerpt': match.group(0)[:120]}
    return None


def term_speaker_count(term, context, game=''):
    return int(_speakers(context, game).get(str(term).casefold(), 0))


def term_identity_sources(term,context,game=''):
    """Independent name identity, not an occurrence-level meaning decision.

    Metadata qualifies only if the ENGLISH field actually names that entity;
    a source ID that merely contains the string is never enough.
    """
    if not isinstance(context,dict):return []
    source=context.get('identity_field_rows',{}).get(str(game or '').casefold(),[])
    t=re.escape(str(term or '').strip())
    if not t:return []
    rx=re.compile(r'(?<!\w)'+t+r'(?!\w)',re.I)
    out=[]
    for sid,en in source:
        if not rx.search(en):continue
        if re.search(r'(?:^|_)npc_(?:title|name)(?:_|$)',sid):
            if en.strip().casefold()==str(term).casefold():out.append((sid,en))
        elif re.search(r'(?:^|_)(?:sender|from_name|author_name)(?:_|$)',sid):
            # Typical signatures: "Love, Mody", "Mody, the researcher",
            # "Mushroom Lover Alchemy", "Alchemy (garden notes)".
            plain=en.strip()
            if (len(plain)<=130 and (
                re.search(r'^(?:(?:sincerely|warm wishes|best wishes|love|regards|with care)\s*,?\s*)?'+t+r'(?=\s*[,;(]|\s*$)',plain,re.I)
                or re.search(r'(?<!\w)'+t+r'\s*(?:[.)!]|$)',plain,re.I))):
                out.append((sid,en))
    return out[:12]
