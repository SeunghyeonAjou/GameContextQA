#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local-only human review: edits/approval/history keyed by source row or translation task.

NO API keys and NO network. Human decisions are kept separately from LLM responses.
The source-keyed export has precedence over task/global output; row-specific conflicts
are never inserted into a globally keyed English->Korean cache.
"""
from __future__ import annotations
import csv
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import re
from collections import Counter
from difflib import SequenceMatcher

import auto_syntax as AS
import quality_gate as Q

DB_NAME='v16_human_review.sqlite'


def now():return datetime.now(timezone.utc).isoformat(timespec='seconds')


def dbconnect(work:Path,create=False):
    db=work/DB_NAME
    if not create and not db.exists():return None
    con=sqlite3.connect(db,timeout=30)
    con.row_factory=sqlite3.Row
    con.execute('PRAGMA busy_timeout=30000')
    con.execute('PRAGMA journal_mode=WAL')
    con.executescript('''
        CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS decisions (
          scope TEXT NOT NULL CHECK(scope IN ('row','task')),
          target TEXT NOT NULL,
          task_id TEXT NOT NULL,
          row_uid TEXT,
          translation TEXT NOT NULL DEFAULT '',
          status TEXT NOT NULL CHECK(status IN ('draft','approved','rejected')),
          meaning_score INTEGER CHECK(meaning_score BETWEEN 1 AND 5),
          naturalness_score INTEGER CHECK(naturalness_score BETWEEN 1 AND 5),
          note TEXT NOT NULL DEFAULT '',
          updated_at TEXT NOT NULL,
          PRIMARY KEY(scope,target)
        );
        CREATE TABLE IF NOT EXISTS history (
          event_id INTEGER PRIMARY KEY AUTOINCREMENT,
          scope TEXT NOT NULL,
          target TEXT NOT NULL,
          task_id TEXT NOT NULL,
          row_uid TEXT,
          action TEXT NOT NULL,
          before_status TEXT,
          after_status TEXT,
          before_translation TEXT,
          after_translation TEXT,
          meaning_score INTEGER,
          naturalness_score INTEGER,
          note TEXT,
          changed_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS provisional_retranslations (
          row_uid TEXT PRIMARY KEY,
          task_id TEXT NOT NULL,
          translation TEXT NOT NULL,
          source_english_sha256 TEXT NOT NULL,
          candidate_sha256 TEXT NOT NULL,
          mode TEXT NOT NULL CHECK(mode IN ('full')),
          term TEXT NOT NULL,
          applied_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS provisional_retranslation_history (
          event_id INTEGER PRIMARY KEY AUTOINCREMENT,
          row_uid TEXT NOT NULL,
          action TEXT NOT NULL,
          translation TEXT,
          changed_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_decisions_task ON decisions(task_id);
        CREATE INDEX IF NOT EXISTS idx_history_target ON history(scope,target,event_id);
    ''')
    fingerprint=json.loads((work/'00_summary.json').read_text(encoding='utf-8-sig'))['dataset_fingerprint']
    existing=con.execute("SELECT value FROM meta WHERE key='dataset_fingerprint'").fetchone()
    if existing and existing['value']!=fingerprint:
        con.close()
        raise RuntimeError('Review database belongs to another dataset. DO NOT reuse old approved translations.')
    if not existing:
        con.execute("INSERT INTO meta(key,value) VALUES ('dataset_fingerprint',?)",(fingerprint,))
        con.commit()
    return con


def load_decisions(work:Path):
    """Only current approved/rejected verdicts. A draft never changes exports."""
    con=dbconnect(work)
    if con is None:return {},{}
    try:
        decisions={}
        for x in con.execute("SELECT * FROM decisions WHERE status IN ('approved','rejected')"):
            d=dict(x);decisions[(d['scope'],d['target'])]=d
        task={k[1]:v for k,v in decisions.items() if k[0]=='task'}
        row={k[1]:v for k,v in decisions.items() if k[0]=='row'}
        return task,row
    finally:con.close()


def load_drafts(work:Path):
    con=dbconnect(work)
    if con is None:return {},{}
    try:
        rs=[dict(x) for x in con.execute("SELECT * FROM decisions WHERE status='draft'")]
        return ({x['target']:x for x in rs if x['scope']=='task'},
                {x['target']:x for x in rs if x['scope']=='row'})
    finally:con.close()


def source_data(work):
    with (work/'02_translation_tasks_NO_REFERENCES.csv').open(encoding='utf-8-sig',newline='') as f:
        tasks={r['task_id']:r for r in csv.DictReader(f)}
    with (work/'01_normalized_private.csv').open(encoding='utf-8-sig',newline='') as f:
        rows={r['row_uid']:r for r in csv.DictReader(f)}
    return tasks,rows


def profile(work):
    return json.loads((work/'05_syntax_profile_ENGLISH_ONLY.json').read_text(encoding='utf-8-sig'))


def check_quality(english,translation,profile_data):
    """Conservative, explicit QA. Warnings do NOT establish translation quality."""
    errors=[];warnings=[]
    if not translation.strip():errors.append('empty_translation')
    if AS.MARKER.search(translation):errors.append('unresolved_protection_marker')
    try:
        src=AS.ordered_format_tokens(english,profile_data)
        dst=AS.ordered_format_tokens(translation,profile_data)
        if src!=dst:errors.append('protected_token_sequence_mismatch')
    except (ValueError,TypeError):errors.append('protected_token_parse_failure')
    if english.count('\n')!=translation.count('\n'):errors.append('newline_count_mismatch')
    if english.count('[')!=translation.count('[') or english.count(']')!=translation.count(']'):
        errors.append('bracket_delimiter_count_mismatch')
    if english.count('<')!=translation.count('<') or english.count('>')!=translation.count('>'):
        errors.append('angle_delimiter_count_mismatch')
    errors.extend(Q.find_empty_markup_spans(english,translation))
    if len(english)>=25 and len(translation.strip())<max(3,len(english)//8):
        warnings.append('unusually_short_translation_review')
    if re.search(r'[a-zA-Z]',english) and not re.search(r'[가-힣ㄱ-ㅎㅏ-ㅣ]',translation):
        warnings.append('no_hangul_detected_review')
    # A source-wide numeric diff may be legitimate; flag instead of auto-rejecting.
    numerics=lambda s:Counter(re.findall(r'(?<![A-Za-z0-9])\d+(?:\.\d+)?(?![A-Za-z0-9])',s))
    if numerics(english)!=numerics(translation):warnings.append('numeric_literal_difference_review')
    # Preserve script-like speaker labels as a warning, not a forced global dictionary.
    speaker=re.match(r'^\s*([A-Za-z][A-Za-z\s]{0,28}):\s',english)
    if speaker and not re.match(r'^\s*[^:\n]{1,35}:\s',translation):
        warnings.append('speaker_prefix_might_be_missing')
    return {'hard_errors':list(dict.fromkeys(errors)),'warnings':list(dict.fromkeys(warnings)),'safe_for_manual_approval':not errors}



def validated_salvage(work:Path,row_uid,english,translation):
    """Only exact, source-hash-matching v166 local machine salvage is exempted.

    Editing any markup or Korean text removes the exception and must pass the
    normal conservative validator or be reviewed separately.
    """
    log=Path(work)/'v166_marker_salvage_responses.jsonl'
    if not log.exists() or not row_uid:return None
    src_sha=hashlib.sha256(english.encode('utf-8')).hexdigest()
    with log.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():continue
            rec=json.loads(line)
            if (rec.get('row_uid')==row_uid and rec.get('status')=='accepted'
                    and rec.get('source_english_sha256')==src_sha
                    and rec.get('translation')==translation
                    and rec.get('v166_validation')=='balanced_sibling_tag_reorder'):
                return rec
    return None


def validated_long_document(work:Path,row_uid,english,translation):
    path=Path(work)/'v167_long_document_responses.jsonl'
    if not path.exists() or not row_uid:return None
    source_sha=hashlib.sha256(english.encode('utf-8')).hexdigest()
    with path.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():continue
            rec=json.loads(line)
            if (rec.get('row_uid')==row_uid and rec.get('status')=='accepted'
                and rec.get('source_english_sha256')==source_sha
                and rec.get('translation')==translation
                and rec.get('v167_validation')=='chunked_full_document_structure'):
                return rec
    return None


def check_quality_for_row(work:Path,row_uid,english,translation,profile_data):
    result=check_quality(english,translation,profile_data)
    rec=validated_salvage(work,row_uid,english,translation)
    if rec:
        # The literal tag order differs, but its numbered raw marker pair order
        # was checked with original receipts and original English source.
        result['hard_errors']=[x for x in result['hard_errors']
                               if x!='protected_token_sequence_mismatch']
        result['warnings']=list(dict.fromkeys(result['warnings']+
                           ['paired_tag_reorder_semantics_unverified']))
        result['safe_for_manual_approval']=not result['hard_errors']
    long_doc=validated_long_document(work,row_uid,english,translation)
    if long_doc and long_doc.get('reordered'):
        result['hard_errors']=[x for x in result['hard_errors']
                               if x!='protected_token_sequence_mismatch']
        result['warnings']=list(dict.fromkeys(result['warnings']+
                       ['long_document_tag_reorder_semantics_unverified']))
        result['safe_for_manual_approval']=not result['hard_errors']
    return result


def decision(work,scope,target):
    con=dbconnect(work)
    if con is None:return None
    try:
        row=con.execute('SELECT * FROM decisions WHERE scope=? AND target=?',(scope,target)).fetchone()
        return dict(row) if row else None
    finally:con.close()


def similar_approved(work:Path,source_row:dict,task_byid:dict,row_byid:dict,limit=5):
    """Suggest near-matching *human approved* sentences, never auto-apply.

    Similar text can have the opposite meaning. A human must explicitly inspect
    and select a candidate before approval. The source's reference Korean is
    NEVER treated as an approved translation.
    """
    con=dbconnect(work)
    if con is None:return []
    try:
        found=[]
        en=source_row['english'].strip().casefold()
        if not en:return []
        for d in con.execute("SELECT scope,target,task_id,row_uid,translation FROM decisions WHERE status='approved'"):
            if d['scope']=='row':
                r=row_byid.get(d['target']);prev_en=r['english'] if r else ''
                dataset=r.get('dataset') if r else None
            else:
                t=task_byid.get(d['target']);prev_en=t['english'] if t else ''
                dataset=t.get('dataset') if t else None
            other=(r if d['scope']=='row' else t)
            if not prev_en or dataset!=source_row['dataset'] or not other or other.get('game')!=source_row.get('game'):
                continue
            if d['scope']=='row' and d['target']==source_row['row_uid']:
                continue
            if d['scope']=='task' and d['target']==source_row['task_id']:
                continue
            ratio=SequenceMatcher(None,en,prev_en.strip().casefold(),autojunk=False).ratio()
            if ratio>=.70:
                found.append({'scope':d['scope'],'target':d['target'],'english':prev_en,
                              'translation':d['translation'],'similarity':round(ratio,3)})
        found.sort(key=lambda r:-r['similarity'])
        return found[:limit]
    finally:con.close()


def history(work,scope,target):
    con=dbconnect(work)
    if con is None:return []
    try:
        return [dict(x) for x in con.execute('''SELECT event_id,action,before_status,after_status,
         before_translation,after_translation,meaning_score,naturalness_score,note,changed_at
         FROM history WHERE scope=? AND target=? ORDER BY event_id DESC LIMIT 50''',(scope,target))]
    finally:con.close()


def save_decision(work,scope,target,action,translation='',note='',meaning_score=None,naturalness_score=None):
    if scope not in ('row','task') or action not in ('draft','approve','reject','clear'):
        raise ValueError('Invalid scope/action')
    if not target or len(target)>80 or len(translation)>10000 or len(note)>4000:
        raise ValueError('Invalid target/text length')
    tasks,rows=source_data(work)
    if scope=='row':
        if target not in rows:raise ValueError('Unknown row_uid')
        row_uid=target;task_id=rows[target]['task_id']
        if task_id not in tasks:raise ValueError('Source row is not an eligible translation task.')
    else:
        if target not in tasks:raise ValueError('Unknown task_id')
        task_id=target;row_uid=None
        # Prevent unsafe expansion of source-specific EN/KO conflicts into English-wide cache.
        if tasks[task_id]['translate_status']!='ready':
            raise ValueError('This task is held/ambiguous. Use source-row approval, not task-wide approval.')
    if action=='approve':
        quality=(check_quality_for_row(work,row_uid,tasks[task_id]['english'],translation,profile(work))
                 if scope=='row' else check_quality(tasks[task_id]['english'],translation,profile(work)))
        if quality['hard_errors']:
            raise ValueError('Cannot approve damaged structure: '+', '.join(quality['hard_errors'])+'; save draft and fix.')
    else:quality={'hard_errors':[],'warnings':[],'safe_for_manual_approval':False}
    def score(v):
        if v is None or v=='':return None
        k=int(v)
        if k not in range(1,6):raise ValueError('Quality scores must be 1 to 5')
        return k
    meaning_score=score(meaning_score);naturalness_score=score(naturalness_score)
    if action=='reject':translation=''
    newstatus={'draft':'draft','approve':'approved','reject':'rejected','clear':None}[action]
    con=dbconnect(work,create=True)
    try:
        with con:
            previous=con.execute('SELECT * FROM decisions WHERE scope=? AND target=?',(scope,target)).fetchone()
            before=dict(previous) if previous else {}
            if action=='clear':
                con.execute('DELETE FROM decisions WHERE scope=? AND target=?',(scope,target))
            else:
                con.execute('''INSERT INTO decisions
                 (scope,target,task_id,row_uid,translation,status,meaning_score,naturalness_score,note,updated_at)
                 VALUES (?,?,?,?,?,?,?,?,?,?)
                 ON CONFLICT(scope,target) DO UPDATE SET
                   translation=excluded.translation,status=excluded.status,
                   meaning_score=excluded.meaning_score,naturalness_score=excluded.naturalness_score,
                   note=excluded.note,updated_at=excluded.updated_at''',
                 (scope,target,task_id,row_uid,translation,newstatus,meaning_score,naturalness_score,note,now()))
            if action in ('approve','reject'):
                if scope=='row':
                    con.execute('DELETE FROM provisional_retranslations WHERE row_uid=?',(row_uid,))
                else:
                    con.execute('DELETE FROM provisional_retranslations WHERE task_id=?',(task_id,))
            con.execute('''INSERT INTO history
              (scope,target,task_id,row_uid,action,before_status,after_status,before_translation,
               after_translation,meaning_score,naturalness_score,note,changed_at)
              VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)''',
              (scope,target,task_id,row_uid,action,before.get('status'),newstatus,
               before.get('translation'),translation,meaning_score,naturalness_score,note,now()))
        return {'status':newstatus,'quality':quality,'scope':scope,'target':target,'history_logged':True}
    finally:con.close()


def patch_production_export(out:Path,task_override=None,row_override=None):
    """Reserved hook: merges manual decisions within doloc_pretranslate.do_export.

    Do not call on existing CSVs: merge happens BEFORE export generation so the
    source mapping and cached results cannot drift apart.
    """
    return load_decisions(out) if task_override is None else (task_override,row_override)


def review_stats(work):
    con=dbconnect(work)
    if con is None:return {'decisions':0,'approved':0,'draft':0,'rejected':0,'history_events':0}
    try:
        statuses=dict(con.execute('SELECT status,count(*) FROM decisions GROUP BY status').fetchall())
        rated=con.execute('''SELECT COUNT(*) AS count,AVG(meaning_score) AS meaning,
                             AVG(naturalness_score) AS naturalness
                             FROM decisions WHERE meaning_score IS NOT NULL
                             OR naturalness_score IS NOT NULL''').fetchone()
        return {'decisions':sum(statuses.values()),'approved':statuses.get('approved',0),
                'draft':statuses.get('draft',0),'rejected':statuses.get('rejected',0),
                'history_events':con.execute('SELECT COUNT(*) FROM history').fetchone()[0],
                'human_scored_decisions':rated['count'],
                'mean_meaning_score':round(rated['meaning'],2) if rated['meaning'] is not None else None,
                'mean_naturalness_score':round(rated['naturalness'],2) if rated['naturalness'] is not None else None}
    finally:con.close()
