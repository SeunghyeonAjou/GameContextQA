#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Conservative, ENGLISH-ONLY links across Doloc Town source records.

A shared prefix is NOT sufficient evidence of dialogue chronology. This module
only links proven structured source-ID field families and explicit line markers.
It never reads `reference_korean` (or any translated/approved text) and never
writes to the user's workspace or submits API requests.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import hashlib
import json
import re

EMAIL_PARTS=(('_ad_content','추가 메일 본문',1),('_ad_sender','추가 메일 발신자',2),('_pre_content','사전 메일 본문',1),('_pre_sender','사전 메일 발신자',2),('_content','메일 본문',1),('_sender','메일 발신자',2),('_ad','추가 메일 제목',0),('_pre','사전 메일 제목',0))
MISSION_PARTS=(('_ad_desc','추가 목표 설명',3),('_mission_desc','임무 설명',1),('_desc','임무 설명',1),('_ad','추가 목표',2),('_mission','임무 제목',0))
NOTE_PARTS=(('_content','기록 본문',1),('_subhead','기록 설명',2))
EXPLICIT_DIALOGUE=re.compile(r'^(?P<root>.+)_(?:line|dialogue|sentence|utterance|speech|say|text)_(?P<n>\d{1,4})$',re.I)
DOCUMENT_NUMBERED=re.compile(r'^(?P<root>document_.+)_(?P<n>\d{1,4})$',re.I)
SPEAKER_PREFIX=re.compile(r'^\s*([A-Za-z][A-Za-z .\-]{0,40}):\s',re.M)


def _group(row):
    sid=str(row.get('source_id','')).strip()
    ds=str(row.get('dataset','')).casefold()
    if not sid:return None
    if sid.startswith('email_'):
        variant=''
        part='메일 제목';order=0
        for suffix,label,rank in EMAIL_PARTS:
            if sid.endswith(suffix):
                base=sid[:-len(suffix)];part=label;order=rank
                if suffix.startswith('_ad_') or suffix=='_ad':variant='_ad'
                elif suffix.startswith('_pre_') or suffix=='_pre':variant='_pre'
                break
        else:base=sid
        # email_x_ad + email_x_ad_content: same exact message, not another email.
        if variant and not base.endswith(variant):base+=variant
        if base.startswith('email_') and len(base)>len('email_'):
            return ('email',base,order,part,'같은 메일의 제목·본문·발신자 필드')
    if sid.startswith('mission_'):
        # mission_chain_detail_X_mission_0_tip -> mission_chain_X_mission.
        # Encodes quest identity, NOT chronology of gameplay events.
        detail=re.fullmatch(r'mission_chain_detail_(.+?_mission)_(\d+)_(tip|append|desc)',sid)
        if detail:
            return ('mission','mission_chain_'+detail.group(1),
                    10+int(detail.group(2)),'임무 세부 안내','같은 임무 식별자의 세부 목표·설명')
        for suffix,label,order in MISSION_PARTS:
            if sid.endswith(suffix):
                base=sid[:-len(suffix)]
                if suffix in ('_mission','_mission_desc'):
                    base=base+'_mission'
                if len(base)>len('mission_'):
                    return ('mission',base,order,label,'같은 임무의 제목·설명 필드')
                break
    if sid.startswith('note_'):
        for suffix,label,order in NOTE_PARTS:
            if sid.endswith(suffix):
                base=sid[:-len(suffix)]
                return ('note',base,order,label,'같은 기록의 제목·본문·설명 필드')
        return ('note',sid,0,'기록 제목','같은 기록의 제목·본문·설명 필드')
    doc=DOCUMENT_NUMBERED.fullmatch(sid)
    if doc:
        return ('document',doc['root'],int(doc['n']),'문서 단락','연속 번호가 있는 같은 문서의 단락')
    if ds=='dialogue':
        seq=EXPLICIT_DIALOGUE.fullmatch(sid)
        if seq:
            return ('dialogue',seq['root'],int(seq['n']),'명시적 대사 번호','같은 이벤트 ID와 명시적 대사 번호')
    return None


def _clip(text,limit):
    text=str(text or '')
    return text[:limit] + ('…' if len(text)>limit else '')


class ContextIndex:
    def __init__(self, rows):
        self.rows={str(r['row_uid']):r for r in rows}
        grouped=defaultdict(list)
        for row in self.rows.values():
            g=_group(row)
            if g:
                typ,base,order,role,evidence=g
                # Cross-game and cross-dataset links are never permitted.
                key=(str(row.get('game','')),str(row.get('dataset','')),typ,base)
                grouped[key].append((order,str(row['row_uid']),role,evidence))
        self.lookup={}
        self.groups={}
        for key,entries in grouped.items():
            # Two or more distinct source records are required to prove a link.
            if len(entries)<2:continue
            entries=sorted(entries,key=lambda e:(e[0],e[1]))
            # Ambiguous duplicate sequence numbers are not assumed to be ordered.
            if key[2] in ('document','dialogue') and len({e[0] for e in entries})!=len(entries):continue
            gid=hashlib.sha256(json.dumps(key,ensure_ascii=False).encode()).hexdigest()[:20]
            self.groups[gid]=(key,entries)
            for i,(_,uid,role,evidence) in enumerate(entries):
                self.lookup[uid]=(gid,i,role,evidence)
        self.counts=dict(Counter(k[2] for k,_ in self.groups.values()))

    def preview(self,uid,limit=11):
        if uid not in self.rows:raise ValueError('Unknown row_uid')
        if uid not in self.lookup:
            return {'row_uid':uid,'linked':False,'group_size':0,'group_type':'',
                    'items':[],'group_id':None,'target':{'row_uid':uid},
                    'note':'확인된 문맥 연결 없음'}
        gid,index,role,evidence=self.lookup[uid]
        (game,dataset,kind,base),members=self.groups[gid]
        # Target-centered window; do not load/transmit entire document per request.
        start=max(0,min(index-5,max(0,len(members)-limit)))
        chosen=members[start:start+limit]
        out=[]
        for order,rid,part,_ in chosen:
            row=self.rows[rid]
            en=row.get('english','')
            speaker_match=SPEAKER_PREFIX.match(en) if dataset.casefold()=='dialogue' else None
            out.append({'row_uid':rid,'source_id':row.get('source_id',''),
                        'part':part,'sequence':order if kind in ('document','dialogue') else None,
                        'speaker_cue':speaker_match.group(1) if speaker_match else '',
                        'english':_clip(en,900 if rid==uid else 440),
                        'is_target':rid==uid})
        return {'row_uid':uid,'linked':True,'group_size':len(members),'group_id':gid,
                'group_type':kind,'source_group':base,'evidence':evidence,
                'sequence_verified':kind=='dialogue',
                'speaker_listener_verified':False,
                'position':index+1,'window_start':start+1,
                'items':out,'truncated':len(members)>len(chosen),
                'note':('대사 번호는 확인됐지만 화자·청자 관계는 확정되지 않음' if kind=='dialogue'
                        else '같은 문서·이벤트의 연결이며 실제 대화 순서를 의미하지 않음')}

    def prompt(self,uid):
        """Read-only EN-only context payload for later P2 translation work."""
        p=self.preview(uid)
        target=self.rows[uid]
        context=[]
        if p['linked']:
            for entry in p['items']:
                if entry['is_target']:continue
                context.append({'source_id':entry['source_id'],'field':entry['part'],
                                'english':entry['english'], 'speaker_cue':entry['speaker_cue']})
        return {'mode':'CONTEXT_PREVIEW_ONLY_NO_API',
                'target':{'row_uid':uid,'source_id':target.get('source_id',''),
                          'dataset':target.get('dataset',''),'english':_clip(target.get('english',''),5500)},
                'link_type':p.get('group_type',''),
                'evidence':p.get('evidence',''),
                'context_only_not_for_translation_output':context,
                'constraints':{'translate_target_only':True,
                               'do_not_assume_unknown_speaker_listener':True,
                               'do_not_infer_chronology_from_source_id_alone':True,
                               'korean_reference_included':False}}

    def summary(self):
        linked=len(self.lookup)
        return {'source_rows':len(self.rows),'linked_rows':linked,
                'unlinked_rows':len(self.rows)-linked,
                'linked_groups':len(self.groups),
                'groups_by_type':self.counts,
                'meaning':'문서·이벤트 연결 수이며 시간순 대화 연결 수가 아님'}
