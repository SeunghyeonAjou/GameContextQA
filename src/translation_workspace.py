"""Local SQLite-backed browser workspace for the prepared translation pipeline."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
from getpass import getpass
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sqlite3
from threading import Lock, Thread
from urllib.parse import parse_qs, urlsplit

from auto_syntax import MARKER, classify_text, protected_spans
from classify_related_context import classify as classify_context, collect as collect_context
from maintain_prepared_quality import audit, position_checks
from name_span_checks import name_span_issue
from prepare_classifier_input import load_jsonl, prepare, preprocessing_profile, write_jsonl
from retranslation_context import latest_decisions, load_added_decisions, overlay
from scoped_name_links import add_scoped_hints, load_scoped_rules, scoped_hints
from translate_prepared_pilot import plan_parts, prompt_for, receipt_key, retry_part_prompt, translate_plans


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parent / 'work_preprocessing_character_readings'
REVIEW_PRIORITY = {'STRUCTURE_OR_APPROVAL_REVIEW': 0, 'TRANSLATION_REVIEW': 1,
                   'SYNTAX_REVIEW': 2, 'CONTENT_REVIEW': 3, 'CHECKS_PASSED': 4}
ENGLISH_NAME = re.compile(r"[A-Za-z][A-Za-z'’-]*(?: [A-Za-z][A-Za-z'’-]*)*")
INLINE_SYNTAX = re.compile(r"<[^>]+>|\[/?[a-z]+\]|\{[^}]*\}")
# Sun Haven's prepared dialogue uses XX where the player's name would appear.
ENGLISH_RETRY_PLACEHOLDERS = {'sun_haven': {'XX'}}


def untranslated_names(task, korean):
    visible = INLINE_SYNTAX.sub(' ', korean)
    return sorted({name['surface'] for name in task['name_candidates']
                   if ENGLISH_NAME.fullmatch(name['surface'])
                   and name['surface'] not in ENGLISH_RETRY_PLACEHOLDERS.get(task['game'], ())
                   and not name_span_issue(task['english'], name['start'], name['end'])
                   and not any(name['start'] < hint['end'] and hint['start'] < name['end']
                               for hint in task['spelling_hints'])
                   and re.search(r'(?<![A-Za-z0-9])' + re.escape(name['surface']) + r'(?![A-Za-z0-9])',
                                 visible, re.IGNORECASE | re.ASCII)})


@lru_cache(maxsize=2)
def load_quality_preview(folder, stamp):
    reports = {row['task_id']: row for row in load_jsonl(folder / 'task_checks.jsonl')}
    syntax_rows = [
        {**row, 'task_id': None, 'source_ids': [row['source_id']], 'status': 'SYNTAX_REVIEW',
         'korean': None, 'hard_errors': [], 'warnings': [], 'preview_only': True}
        for row in load_jsonl(folder / 'review_queue.jsonl') if row.get('quality_status') == 'SYNTAX_REVIEW'
    ]
    return reports, syntax_rows


class Workspace:
    def __init__(self, data, state):
        self.data, self.state = data, state
        self.prepared_tasks = {t['task_id']: t for t in load_jsonl(data / 'translation_tasks.jsonl')}
        self.tasks = dict(self.prepared_tasks)
        self.rows = load_jsonl(data / 'source_rows.jsonl')
        games = defaultdict(list)
        for row in self.rows:
            games[row['game']].append(row)
        use_reference_data = data.resolve() == DEFAULT_INPUT.resolve()
        approved_brackets = json.loads((HERE / 'doloc_visible_brackets.json').read_text(encoding='utf-8'))
        self.profiles = {game: preprocessing_profile(game, rows,
                         approved_brackets if use_reference_data and game == 'doloc' else {})
                         for game, rows in games.items()}
        self.recovered_syntax = set()
        if use_reference_data and 'doloc' in games:
            pending = [row for row in games['doloc'] if row['route'] == 'SYNTAX_REVIEW']
            recovered, tasks = prepare({'doloc': [{**row, 'mentions': []} for row in pending]},
                                       [], {}, {}, profiles=self.profiles)
            by_uid = {row['row_uid']: row for row in recovered if row['route'] == 'TRANSLATE'}
            self.recovered_syntax = {row['source_id'] for row in by_uid.values()}
            self.tasks.update((task['task_id'], task) for task in tasks)
            for row in pending:
                if replacement := by_uid.get(row['row_uid']):
                    row.update(replacement)
        self.sources = defaultdict(list)
        for row in self.rows:
            if row['task_id']:
                self.sources[row['task_id']].append(row)
        self.scoped_tasks = {}
        self.added_decisions = {}
        self.character_readings = {}
        if use_reference_data:
            handoff = HERE.parent / 'work_entity_handoff'
            self.added_decisions = load_added_decisions(handoff / 'classifier_context_added_results.csv')
            readings = handoff / 'character_readings_draft.json'
            if readings.is_file():
                self.character_readings = json.loads(readings.read_text(encoding='utf-8'))['character_readings']
            rules = load_scoped_rules(HERE / 'glossary_approved.json',
                       HERE.parent / 'Doloc_Classifier_Modular/reference_input/02_source_occurrences.csv')
            for uid, task in self.prepared_tasks.items():
                if task['game'] != 'doloc':
                    continue
                hints = scoped_hints(task, self.sources[uid], *rules, self.profiles['doloc'])
                if hints:
                    self.scoped_tasks[uid] = add_scoped_hints(task, hints)
        self.candidates = defaultdict(set)
        self.surfaces, self.suggestions = {}, {}
        self.evidence = {}
        decisions = HERE.parent / 'work_entity_handoff' / 'llm_full_20261124_011328_revalidated.csv'
        if data.resolve() == DEFAULT_INPUT.resolve() and decisions.is_file():
            with decisions.open(encoding='utf-8-sig', newline='') as stream:
                for row in csv.DictReader(stream):
                    self.evidence[row['game'], row['row_uid'], int(row['start']), int(row['end'])] = {
                        key: row[key] for key in ('reason', 'quote', 'verdict', 'entity_type')
                    }
        for uid, original in self.tasks.items():
            task = self.scoped_tasks.get(uid, original)
            provisional = {(hint['start'], hint['end']): hint['ko']
                           for hint in task['spelling_hints'] if hint['kind'] == 'PROVISIONAL_SPELLING'}
            for name in task['name_candidates']:
                if name_span_issue(task['english'], name['start'], name['end']):
                    continue
                key = task['game'], name['surface'].casefold(), name['type']
                self.candidates[key].add(uid)
                self.surfaces.setdefault(key, name['surface'])
                if reading := provisional.get((name['start'], name['end'])):
                    self.suggestions.setdefault(key, reading)
        state.mkdir(parents=True, exist_ok=True)
        self.worker = Lock()
        with closing(self.connect()) as db, db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS dictionary (
                    game TEXT, name TEXT, kind TEXT, ko TEXT NOT NULL, decision TEXT NOT NULL,
                    PRIMARY KEY (game, name, kind)
                );
                CREATE TABLE IF NOT EXISTS dictionary_history (
                    id INTEGER PRIMARY KEY, game TEXT, name TEXT, kind TEXT,
                    before_rule TEXT, after_rule TEXT, affected_tasks INTEGER,
                    created TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS manual_terms (
                    game TEXT, name TEXT, kind TEXT, surface TEXT NOT NULL,
                    PRIMARY KEY (game, name, kind)
                );
                CREATE TABLE IF NOT EXISTS versions (
                    id INTEGER PRIMARY KEY, task_id TEXT, korean TEXT, status TEXT NOT NULL,
                    report TEXT NOT NULL, origin TEXT NOT NULL,
                    created TEXT DEFAULT CURRENT_TIMESTAMP, UNIQUE(task_id, origin)
                );
                CREATE TABLE IF NOT EXISTS applied (
                    task_id TEXT PRIMARY KEY, version_id INTEGER REFERENCES versions(id)
                );
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY, task_id TEXT, before_id INTEGER, after_id INTEGER,
                    action TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY, state TEXT NOT NULL, tasks TEXT NOT NULL,
                    message TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS run_baselines (
                    run_id INTEGER, task_id TEXT, version_id INTEGER,
                    PRIMARY KEY (run_id, task_id)
                );
                CREATE TABLE IF NOT EXISTS context_runs (
                    id INTEGER PRIMARY KEY, game TEXT, name TEXT, state TEXT, total INTEGER, message TEXT
                );
                CREATE TABLE IF NOT EXISTS context_results (
                    run_id INTEGER, occurrence INTEGER, verdict TEXT, payload TEXT,
                    PRIMARY KEY (run_id, occurrence)
                );
            ''')
            columns = {row['name'] for row in db.execute('PRAGMA table_info(dictionary)')}
            if 'applied_ko' not in columns:
                db.execute('ALTER TABLE dictionary ADD COLUMN applied_ko TEXT')
                db.execute('ALTER TABLE dictionary ADD COLUMN applied_scope TEXT')
                db.execute("UPDATE dictionary SET applied_ko=ko WHERE decision='approved'")
            if 'applied_kind' not in columns:
                db.execute("ALTER TABLE dictionary ADD COLUMN applied_kind TEXT NOT NULL DEFAULT 'APPROVED_SPELLING'")
            db.execute("UPDATE runs SET state='interrupted' WHERE state IN ('running','queued')")
            db.execute("UPDATE context_runs SET state='interrupted' WHERE state IN ('running','queued')")

    def connect(self):
        connection = sqlite3.connect(self.state / 'workspace.sqlite3', timeout=20)
        connection.row_factory = sqlite3.Row
        return connection

    def quality_preview(self):
        if self.data.resolve() == DEFAULT_INPUT.resolve():
            folder = self.data.parent / 'work_quality_character_readings_v2'
            if not folder.is_dir():
                folder = self.data.parent / 'work_quality_character_readings'
            reports = folder / 'task_checks.jsonl'
            queue = folder / 'review_queue.jsonl'
            if reports.is_file() and queue.is_file():
                return load_quality_preview(folder, (reports.stat().st_mtime_ns, queue.stat().st_mtime_ns))
        return {}, []

    def explain_review(self, report, origin):
        if report['status'] == 'SYNTAX_REVIEW':
            details = [d for d in classify_text(report['english'], self.profiles[report['game']])
                       if d['action'] == 'review']
            if MARKER.search(report['english']):
                details.append({'token': MARKER.search(report['english']).group(), 'kind': 'reserved_marker'})
            return {'stage': 'before_task', 'syntax': details}
        issue = report.get('translation_issue')
        if report['status'] != 'TRANSLATION_REVIEW':
            return None
        if isinstance(issue, str):
            return {'stage': 'before_request', 'reason': issue}
        explanation = {'stage': 'rejected_response', 'parts': []}
        if not isinstance(issue, list):
            return explanation
        receipt_dir = (self.data / 'translation_full_results.receipts' if origin in ('initial-import', None)
                       else self.state / origin)
        try:
            parts = {p['task_id']: p for p in plan_parts(self.tasks[report['task_id']]) if 'task_id' in p}
        except ValueError:
            parts = {}
        for item in issue:
            detail = dict(item)
            part = parts.get(item.get('part_id'))
            if part:
                detail['source'] = part['masked_english']
                detail['expected_markers'] = list(part['markers'])
                retry_path = receipt_dir / f"{receipt_key('gpt-6-luna', retry_part_prompt(part))}.json"
                path = (retry_path if retry_path.is_file() else
                        receipt_dir / f"{receipt_key('gpt-6-luna', prompt_for([part]))}.json")
                if path.is_file():
                    try:
                        returned = json.loads(json.loads(path.read_text(encoding='utf-8'))['reply'])['items']
                        expected_id = '1' if path == retry_path else part['task_id']
                        response = next((r['ko'] for r in returned if r['id'] == expected_id), None)
                        if isinstance(response, str):
                            detail['response'] = response
                            detail['received_markers'] = MARKER.findall(response)
                        else:
                            detail['returned_ids'] = [r['id'] for r in returned]
                    except (ValueError, TypeError, KeyError, OSError):
                        pass
            explanation['parts'].append(detail)
        return explanation

    def review_items(self, db, game, query, status, reason, page, search_in='source'):
        preview, syntax_rows = self.quality_preview()
        latest = {row['task_id']: row for row in db.execute('''
            SELECT v.id, v.task_id, v.report, v.origin, a.version_id, applied_version.korean AS applied_ko
            FROM versions v JOIN (SELECT task_id, MAX(id) latest FROM versions GROUP BY task_id) x
            ON v.id=x.latest LEFT JOIN applied a ON v.task_id=a.task_id
            LEFT JOIN versions applied_version ON applied_version.id=a.version_id
        ''')}
        reports = dict(preview)
        reports.update({uid: json.loads(row['report']) for uid, row in latest.items()
                        if uid not in preview or row['origin'] != 'initial-import'})
        syntax_rows = [row for row in syntax_rows
                       if row['game'] != 'doloc' or row['source_id'] not in self.recovered_syntax]
        for uid, sources in self.sources.items():
            if uid not in reports and any(row['game'] == 'doloc' and row['source_id'] in self.recovered_syntax
                                          for row in sources):
                reports[uid] = {**sources[0], 'source_ids': [row['source_id'] for row in sources],
                                'status': 'PENDING_TRANSLATION', 'korean': None,
                                'hard_errors': [], 'warnings': []}
        fixes = {row['task_id']: row for row in self.context_fixes(db)} if status == 'context_fixes' else {}
        counts, issues, filtered = Counter(), Counter(), []
        needle = query.casefold()
        for report in [*reports.values(), *syntax_rows]:
            if game and report['game'] != game:
                continue
            if needle:
                if search_in == 'translation':
                    row = latest.get(report['task_id'])
                    fields = (report.get('korean'), row['applied_ko'] if row else None)
                else:
                    fields = (report['english'], *report['source_ids'])
                if not any(needle in (field or '').casefold() for field in fields):
                    continue
            current = report['status']
            counts[current] += 1
            if status == 'attention' and current not in REVIEW_PRIORITY.keys() - {'CHECKS_PASSED'}:
                continue
            if status == 'context_fixes' and report['task_id'] not in fixes:
                continue
            if status not in ('', 'attention', 'context_fixes') and status != current:
                continue
            codes = [*report['hard_errors'], *report['warnings']]
            issues.update(codes)
            if not reason or reason in codes:
                filtered.append(report)
        filtered.sort(key=lambda report: REVIEW_PRIORITY.get(report['status'], 9))
        items = []
        for report in filtered[(page - 1) * 30:page * 30]:
            row = latest.get(report['task_id'])
            items.append({**report, 'applied_ko': row['applied_ko'] if row else None,
                          'version_id': row['id'] if row else None,
                          'applied_id': row['version_id'] if row else None,
                          'preview_only': not bool(row),
                          'name_fix': fixes.get(report['task_id']),
                          'diagnosis': self.explain_review(report, row['origin'] if row else None)})
        return {'total': len(filtered), 'items': items, 'reasons': dict(issues), 'counts': dict(counts),
                'has_preview': bool(preview)}

    def dictionary(self, db):
        manual = self.manual_terms(db)
        return {(r['game'], r['name'], r['kind']): {
            **dict(r), 'applied_scope': json.loads(r['applied_scope']) if r['applied_scope'] else None,
            'manual_surface': manual.get((r['game'], r['name'], r['kind'])),
        } for r in db.execute('SELECT * FROM dictionary')}

    def manual_terms(self, db):
        return {(r['game'], r['name'], r['kind']): r['surface'] for r in db.execute('SELECT * FROM manual_terms')}

    @lru_cache(maxsize=128)
    def manual_matches(self, game, surface, kind):
        pattern = re.compile(r'(?<!\w)' + re.escape(surface) + r'(?!\w)')
        matches = {}
        for uid, task in self.tasks.items():
            if task['game'] != game or surface not in task['english']:
                continue
            english = task['english']
            blocked = [(a, b) for a, b, _ in protected_spans(
                english, self.profiles[game], include_visible_boundaries=True)]
            spans = [{'start': m.start(), 'end': m.end(), 'surface': m.group(), 'type': kind}
                     for m in pattern.finditer(english)
                     if not any(m.start() < b and a < m.end() for a, b in blocked)]
            if spans:
                matches[uid] = spans
        return matches

    def register_term(self, db, body):
        game, surface, kind = body['game'], body['surface'].strip(), body['kind']
        ko = body.get('ko', '').strip()
        key = game, surface.casefold(), kind
        allowed = {value for _, _, value in self.candidates} | {'TERM', 'CHARACTER', 'ITEM', 'LOCATION', 'ORGANIZATION'}
        if (game not in self.profiles or kind not in allowed or not 0 < len(surface) <= 160
                or not any(c.isalpha() for c in surface) or any(c in surface for c in '\r\n<>')):
            raise ValueError('게임, 유형, 검색할 영문 표기를 확인해 주세요.')
        if key in self.candidates or key in self.dictionary(db):
            raise ValueError('같은 게임과 유형에 이미 등록된 항목입니다. 기존 항목을 검색해 주세요.')
        db.execute('INSERT INTO manual_terms VALUES (?,?,?,?)', (*key, surface))
        db.execute('INSERT INTO dictionary(game,name,kind,ko,decision) VALUES (?,?,?,?,?)',
                   (*key, ko, 'draft' if ko else 'pending'))
        return {'game': game, 'name': key[1], 'kind': kind,
                'matches': len(self.manual_matches(game, surface, kind))}

    def with_spellings(self, task, dictionary):
        task = self.scoped_tasks.get(task['task_id'], task)
        updated = {**task}
        by_span = {(h['start'], h['end']): h for h in task['spelling_hints']}
        names = list(task['name_candidates'])
        for rule in dictionary.values():
            if (rule['game'] == task['game'] and rule.get('manual_surface') and rule['applied_ko']
                    and task['task_id'] in (rule['applied_scope'] or ())):
                for span in self.manual_matches(rule['game'], rule['manual_surface'], rule['kind']).get(task['task_id'], ()):
                    if span not in names:
                        names.append(span)
        for name in task['name_candidates']:
            key = (name['start'], name['end'])
            rule = dictionary.get((task['game'], name['surface'].casefold(), name['type']))
            if not rule or not rule['applied_ko'] or by_span.get(key, {}).get('kind') == 'APPROVED_SPELLING':
                continue
            if rule['applied_scope'] is not None and task['task_id'] not in rule['applied_scope']:
                continue
            by_span[key] = {**name, 'kind': rule['applied_kind'], 'ko': rule['applied_ko'],
                            'rule_id': f"workspace:{rule['game']}:{rule['name']}:{rule['kind']}"}
        for name in names[len(task['name_candidates']):]:
            rule = dictionary[task['game'], name['surface'].casefold(), name['type']]
            key = name['start'], name['end']
            if by_span.get(key, {}).get('kind') != 'APPROVED_SPELLING':
                by_span[key] = {**name, 'kind': rule['applied_kind'], 'ko': rule['applied_ko'],
                                'rule_id': f"workspace:{rule['game']}:{rule['name']}:{rule['kind']}"}
        hints = sorted(by_span.values(), key=lambda h: (h['start'], h['end']))
        if any(a['end'] > b['start'] for a, b in zip(hints, hints[1:])):
            raise ValueError('Overlapping dictionary spellings in a selected task.')
        updated['spelling_hints'] = hints
        updated['name_candidates'] = names
        return updated

    def dictionary_decision(self, db, body):
        game, name = body['game'], body['name'].strip().casefold()
        kind = body['kind']
        key = game, name, kind
        manual_surface = self.manual_terms(db).get(key)
        ids = set(self.manual_matches(game, manual_surface, kind)) if manual_surface else self.candidates.get(key, set())
        action, ko = body['decision'], body.get('ko', '').strip()
        if key not in self.candidates and not manual_surface:
            raise ValueError('존재하는 사전 후보를 선택해 주세요.')
        previous = self.dictionary(db)
        rule = {**previous.get(key, {'game': game, 'name': name, 'kind': kind, 'ko': '',
                                     'decision': 'pending', 'applied_ko': None, 'applied_scope': None,
                                     'applied_kind': 'APPROVED_SPELLING'})}
        if action in ('draft', 'approved', 'discarded', 'pending'):
            if action in ('draft', 'approved') and not ko:
                raise ValueError('한국어 표기를 입력해 주세요.')
            rule.update(ko='' if action == 'pending' else ko, decision=action)
        elif action in ('apply', 'apply_provisional'):
            provisional = action == 'apply_provisional'
            if not rule['ko'] or rule['decision'] not in (('draft', 'approved') if provisional else ('approved',)):
                raise ValueError('저장된 한국어 표기를 먼저 승인해 주세요.')
            scope = body.get('tasks')
            if not (scope is None and body.get('all') is True and not (manual_surface or provisional)) and (
                not isinstance(scope, list) or not scope or not set(scope) <= ids
            ):
                raise ValueError('적용할 출현 작업 범위를 선택해 주세요.')
            rule.update(applied_ko=rule['ko'], applied_scope=sorted(set(scope)) if scope else None,
                        applied_kind='PROVISIONAL_SPELLING' if provisional else 'APPROVED_SPELLING')
        elif action == 'unapply':
            rule.update(applied_ko=None, applied_scope=None)
        else:
            raise ValueError('지원하지 않는 사전 작업입니다.')
        changed = {**previous, key: rule}
        affected = sorted(uid for uid in ids if self.with_spellings(self.tasks[uid], previous)['spelling_hints']
                          != self.with_spellings(self.tasks[uid], changed)['spelling_hints'])
        db.execute('INSERT OR REPLACE INTO dictionary VALUES (?,?,?,?,?,?,?,?)',
                   (*key, rule['ko'], rule['decision'], rule['applied_ko'],
                    json.dumps(rule['applied_scope']) if rule['applied_scope'] is not None else None,
                    rule['applied_kind']))
        db.execute('INSERT INTO dictionary_history(game,name,kind,before_rule,after_rule,affected_tasks) '
                   'VALUES (?,?,?,?,?,?)', (*key, json.dumps(previous.get(key), ensure_ascii=False),
                                          json.dumps(changed.get(key), ensure_ascii=False), len(affected)))
        return {'tasks': affected, 'occurrences': sum(len(self.sources[i]) for i in affected)}

    def match_tasks(self, game, query):
        needle = query.strip().casefold()
        return [t for t in self.tasks.values() if (not game or t['game'] == game) and (
            not needle or needle in t['english'].casefold() or
            any(needle in r['source_id'].casefold() for r in self.sources[t['task_id']])
        )]

    @lru_cache(maxsize=24)
    def same_spelling_occurrences(self, game, name):
        if game not in self.profiles or not 0 < len(name) <= 160:
            return []
        return collect_context(self.rows, game, name, self.profiles[game])

    def start_context(self, db, body):
        if not os.environ.get('OPENAI_API_KEY'):
            raise ValueError('문맥 판정을 실행하려면 API 키를 설정해 주세요.')
        game, name = body['game'], body['name'].strip().casefold()
        cases = self.same_spelling_occurrences(game, name)
        if not cases:
            raise ValueError('문맥을 판정할 원문 출현을 찾지 못했습니다.')
        with self.worker:
            if db.execute("SELECT 1 FROM context_runs WHERE state IN ('running','queued')").fetchone():
                raise ValueError('이미 문맥 판정이 실행 중입니다.')
            uid = db.execute("INSERT INTO context_runs(game,name,state,total) VALUES (?,?,'running',?)",
                             (game, name, len(cases))).lastrowid
            db.commit()
            Thread(target=self.run_context, args=(uid, cases), daemon=True).start()
        return {'run': uid}

    def start_context_batch(self, db, body):
        if not os.environ.get('OPENAI_API_KEY'):
            raise ValueError('문맥 판정을 실행하려면 API 키를 설정해 주세요.')
        rows = self.context_scan()
        available = {(r['game'], r['name']) for r in rows}
        requested = list(dict.fromkeys((r['game'], r['name']) for r in body['groups']))
        if not requested or not set(requested) <= available:
            raise ValueError('검토할 문맥 비교 묶음을 선택해 주세요.')
        queue = []
        with self.worker:
            if db.execute("SELECT 1 FROM context_runs WHERE state IN ('running','queued')").fetchone():
                raise ValueError('이미 문맥 판정이 실행 중입니다.')
            for game, name in requested:
                if db.execute("SELECT 1 FROM context_runs WHERE game=? AND name=? AND state='complete'",
                              (game, name)).fetchone():
                    continue
                cases = self.same_spelling_occurrences(game, name)
                uid = db.execute("INSERT INTO context_runs(game,name,state,total) VALUES (?,?,'queued',?)",
                                 (game, name, len(cases))).lastrowid
                queue.append((uid, cases))
            db.commit()
            if queue:
                Thread(target=self.run_context_queue, args=(queue,), daemon=True).start()
        return {'groups': len(queue), 'occurrences': sum(len(cases) for _, cases in queue),
                'skipped': len(requested) - len(queue)}

    def context_scan(self):
        path = HERE.parent / 'work_entity_handoff' / 'related_context_scan.json'
        if self.data.resolve() != DEFAULT_INPUT.resolve() or not path.is_file():
            return []
        return json.loads(path.read_text(encoding='utf-8'))

    def context_fixes(self, db):
        path = HERE.parent / 'work_entity_handoff' / 'context_retranslation_review.json'
        if self.data.resolve() != DEFAULT_INPUT.resolve() or not path.is_file():
            return []
        plan = json.loads(path.read_text(encoding='utf-8'))
        applied = dict(db.execute('SELECT a.task_id,v.korean FROM applied a JOIN versions v ON v.id=a.version_id'))
        return [row for row in plan['tasks'] if applied.get(row['task_id']) == row['before_ko']
                and self.tasks[row['task_id']]['english'] == row['english']]

    def with_context_fix(self, task, fix):
        if not fix:
            return task
        return {**add_scoped_hints(task, fix['hints']), 'context_fix': fix}

    def retranslation_task(self, task, dictionary, decisions, fix, current):
        effective = self.with_context_fix(self.with_spellings(task, dictionary), fix)
        effective = overlay(effective, decisions, self.character_readings, self.profiles[task['game']])
        previous_names = []
        if current and effective['spelling_hints']:
            _, _, _, checked = position_checks(effective, current, self.profiles[task['game']])
            previous_names = [{key: hint[key] for key in ('start', 'end', 'surface', 'ko')}
                              for hint, present, _ in checked if present is True]
        return {**effective, 'latest_context_linked': True, 'preserved_spellings': previous_names}

    def run_context_queue(self, queue):
        for uid, cases in queue:
            with closing(self.connect()) as db, db:
                db.execute("UPDATE context_runs SET state='running' WHERE id=?", (uid,))
            self.run_context(uid, cases)

    def run_context(self, uid, cases):
        with closing(self.connect()) as db:
            def save(batch):
                with db:
                    db.executemany('INSERT INTO context_results VALUES (?,?,?,?)',
                                   [(uid, r['id'], r['verdict'], json.dumps(r, ensure_ascii=False)) for r in batch])
            try:
                classify_context(cases, save)
            except Exception as error:
                with db:
                    db.execute("UPDATE context_runs SET state='failed',message=? WHERE id=?", (str(error), uid))
            else:
                with db:
                    db.execute("UPDATE context_runs SET state='complete' WHERE id=?", (uid,))

    def other_contexts(self, key):
        game, name, _ = key
        if not name:
            return []
        pattern = re.compile(r'(?<!\w)' + re.escape(name) + r'(?!\w)', re.IGNORECASE)
        ordinary, unchecked = [], []
        seen = set()
        for row in self.rows:
            if row['game'] != game:
                continue
            for match in pattern.finditer(row['english']):
                start, end = match.span()
                evidence = self.evidence.get((game, row['row_uid'], start, end))
                if evidence and evidence['verdict'] == 'NAME':
                    continue
                if any(n['start'] == start and n['end'] == end for n in
                       self.tasks.get(row['task_id'], {}).get('name_candidates', [])):
                    continue
                identity = row['english'], start, end
                if identity in seen:
                    continue
                seen.add(identity)
                entry = {'source_id': row['source_id'], 'english': row['english'],
                         'surface': match.group(), 'verdict': evidence['verdict'] if evidence else 'UNCLASSIFIED'}
                if entry['verdict'] == 'ORDINARY' and len(ordinary) < 8:
                    ordinary.append(entry)
                elif len(unchecked) < 8:
                    unchecked.append(entry)
        return ordinary + unchecked

    def apply(self, db, uid, version, action):
        current = db.execute('SELECT version_id FROM applied WHERE task_id=?', (uid,)).fetchone()
        old = current['version_id'] if current else None
        if old == version:
            return
        if version is None:
            db.execute('DELETE FROM applied WHERE task_id=?', (uid,))
        else:
            db.execute('INSERT OR REPLACE INTO applied VALUES (?,?)', (uid, version))
        db.execute('INSERT INTO history(task_id,before_id,after_id,action) VALUES (?,?,?,?)',
                   (uid, old, version, action))

    def record(self, db, tasks, results, origin, baselines=None):
        task_by_id = {task['task_id']: task for task in tasks}
        reports, _, _ = audit(tasks, [r for t in tasks for r in self.sources[t['task_id']]], results,
                              profiles=self.profiles)
        dictionary = self.dictionary(db)
        decisions = (latest_decisions(db, self.added_decisions)
                     if any(task.get('latest_context_linked') for task in tasks) else {})
        retried = {result['task_id']: result['quality_retry'] for result in results if result.get('quality_retry')}
        for report in reports:
            if report['status'] == 'PENDING_TRANSLATION':
                continue
            uid = report['task_id']
            if uid in retried:
                report['quality_retry'] = retried[uid]
            snapshot = task_by_id[uid]
            fix = snapshot.get('context_fix')
            if fix and report['status'] in ('CHECKS_PASSED', 'CONTENT_REVIEW'):
                ko = report['korean']
                old_spellings = fix.get('old_spellings') or [fix['old_spelling']]
                if any(old.casefold() in ko.casefold() for old in old_spellings) or any(
                    hint['ko'] not in ko for hint in fix['hints']
                ):
                    report['hard_errors'].append('context_retranslation_target_unresolved')
                    report['status'] = 'STRUCTURE_OR_APPROVAL_REVIEW'
            if snapshot.get('preserved_spellings') and report['status'] in ('CHECKS_PASSED', 'CONTENT_REVIEW'):
                _, _, _, checked = position_checks(snapshot, report['korean'], self.profiles[snapshot['game']])
                confirmed = {(hint['start'], hint['end'], hint['ko']) for hint, present, _ in checked if present is True}
                lost = [hint for hint in snapshot['preserved_spellings']
                        if (hint['start'], hint['end'], hint['ko']) not in confirmed]
                if lost:
                    report['hard_errors'].append('previous_name_spelling_lost')
                    report['preservation_findings'] = lost
                    report['status'] = 'STRUCTURE_OR_APPROVAL_REVIEW'
            if snapshot.get('untranslated_names') and report['status'] in ('CHECKS_PASSED', 'CONTENT_REVIEW'):
                remaining = untranslated_names(snapshot, report['korean'])
                if remaining:
                    report['hard_errors'].append('untranslated_name_remaining')
                    report['untranslated_names'] = remaining
                    report['status'] = 'STRUCTURE_OR_APPROVAL_REVIEW'
            saved = db.execute('INSERT OR IGNORE INTO versions(task_id,korean,status,report,origin) VALUES (?,?,?,?,?)',
                               (uid, report['korean'], report['status'], json.dumps(report, ensure_ascii=False), origin))
            if saved.rowcount and report['status'] in ('CHECKS_PASSED', 'CONTENT_REVIEW'):
                current = db.execute('SELECT version_id FROM applied WHERE task_id=?', (uid,)).fetchone()
                if origin == 'initial-import' and current:
                    continue
                if baselines is not None and (current[0] if current else None) != baselines[uid]:
                    continue
                effective = self.with_context_fix(self.with_spellings(self.tasks[uid], dictionary), fix)
                if snapshot.get('latest_context_linked'):
                    effective = overlay(effective, decisions, self.character_readings, self.profiles[snapshot['game']])
                    if effective['name_candidates'] != snapshot['name_candidates']:
                        continue
                if effective['spelling_hints'] != snapshot['spelling_hints']:
                    continue
                self.apply(db, uid, saved.lastrowid, origin)

    def import_results(self, db):
        source = self.data / 'translation_full_results.jsonl'
        if not source.is_file():
            raise ValueError('The current CLI translation has not written its final results yet.')
        results = load_jsonl(source)
        self.record(db, list(self.prepared_tasks.values()), results, 'initial-import')
        return {'imported': len(results)}

    def english_name_retry(self, db):
        dictionary = self.dictionary(db)
        decisions = latest_decisions(db, self.added_decisions)
        selected = []
        for uid, korean in db.execute('SELECT a.task_id,v.korean FROM applied a JOIN versions v '
                                     'ON v.id=a.version_id ORDER BY a.task_id'):
            task = self.tasks.get(uid)
            if not task or not korean:
                continue
            effective = self.retranslation_task(task, dictionary, decisions, None, None)
            surfaces = untranslated_names(effective, korean)
            if surfaces:
                selected.append({**self.retranslation_task(task, dictionary, decisions, None, korean),
                                 'context': {**effective['context'], 'localize_names': surfaces},
                                 'untranslated_names': surfaces})
        return selected

    def start_run(self, db, body):
        if not os.environ.get('OPENAI_API_KEY'):
            raise ValueError('번역을 시작하려면 API 키를 설정해 주세요.')
        with self.worker:
            if db.execute("SELECT 1 FROM runs WHERE state IN ('queued','running')").fetchone():
                raise ValueError('A workspace translation run is already active.')
            if 'resume' in body:
                run_id = int(body['resume'])
                row = db.execute('SELECT state FROM runs WHERE id=?', (run_id,)).fetchone()
                if not row or row['state'] not in ('failed', 'interrupted'):
                    raise ValueError('Select an interrupted run.')
                db.execute("UPDATE runs SET state='queued', message=NULL WHERE id=?", (run_id,))
            else:
                ids = body.get('tasks')
                fixes = {}
                replay_id = None
                if 'replay' in body:
                    replay_id = int(body['replay'])
                    if ids is not None or 'context_fix' in body:
                        raise ValueError('이전 실행을 다시 돌릴 때는 별도 범위를 지정할 수 없습니다.')
                    prior = db.execute("SELECT tasks FROM runs WHERE id=? AND state='complete'", (replay_id,)).fetchone()
                    if not prior:
                        raise ValueError('다시 실행할 완료 기록을 선택해 주세요.')
                    previous = json.loads(prior['tasks'])
                    ids = [task['task_id'] for task in previous]
                    fixes = {task['task_id']: task['context_fix'] for task in previous if task.get('context_fix')}
                if body.get('context_fix') == 'reviewed_names':
                    available = {row['task_id']: row for row in self.context_fixes(db)}
                    if not isinstance(ids, list) or not ids or any(uid not in available for uid in ids):
                        raise ValueError('현재 적용본에서 유효한 이름 교정 후보를 선택해 주세요.')
                    fixes = {uid: available[uid] for uid in ids}
                if body.get('english_name_retry') is True:
                    if ids is not None or 'context_fix' in body:
                        raise ValueError('English name retry uses the current applied translations as its scope.')
                    snapshot = self.english_name_retry(db)
                    ids = [task['task_id'] for task in snapshot]
                elif ids is None:
                    ids = [t['task_id'] for t in self.match_tasks(body.get('game', ''), body.get('query', ''))]
                ids = list(dict.fromkeys(ids))
                if not ids or any(uid not in self.tasks for uid in ids):
                    raise ValueError('Select a valid translation range.')
                if body.get('english_name_retry') is not True:
                    dictionary = self.dictionary(db)
                    decisions = latest_decisions(db, self.added_decisions)
                    applied_text = dict(db.execute('SELECT a.task_id,v.korean FROM applied a JOIN versions v '
                                                   'ON v.id=a.version_id'))
                    snapshot = [self.retranslation_task(self.tasks[uid], dictionary, decisions, fixes.get(uid),
                                                        applied_text.get(uid)) for uid in ids]
                if replay_id is not None:
                    snapshot = [{**task, 'replay_of': replay_id} for task in snapshot]
                run_id = db.execute("INSERT INTO runs(state,tasks) VALUES ('queued',?)",
                                    (json.dumps(snapshot, ensure_ascii=False),)).lastrowid
                applied = dict(db.execute('SELECT task_id,version_id FROM applied'))
                db.executemany('INSERT INTO run_baselines VALUES (?,?,?)',
                               ((run_id, uid, applied.get(uid)) for uid in ids))
            db.commit()
            Thread(target=self.run, args=(run_id,), daemon=True).start()
        return {'run': run_id, **({'tasks': len(snapshot)} if 'resume' not in body else {}),
                **({'replay_of': replay_id} if 'resume' not in body and replay_id is not None else {})}

    def retry_quality_failures(self, tasks, plans, results, receipts, model='gpt-6-luna', parallel=3, *, send=None):
        sources = [row for task in tasks for row in self.sources[task['task_id']]]
        reports, _, _ = audit(tasks, sources, results, profiles=self.profiles)
        from maintain_prepared_quality import UNTRANSLATED_NAME
        markup_warning = 'untranslated_markup_text_review'
        retry_warnings = {markup_warning, UNTRANSLATED_NAME}
        reasons = {}
        name_repairs = {}
        for report in reports:
            triggers = list(report['hard_errors'])
            triggers.extend(w for w in report['warnings'] if w in retry_warnings)
            if UNTRANSLATED_NAME in triggers and not report['hard_errors']:
                name_repairs[report['task_id']] = {
                    'previous_korean': report['korean'],
                    'surfaces': report['untranslated_name_candidates'],
                }
            if triggers:
                reasons[report['task_id']] = triggers
        if not reasons:
            return results
        retry_plans = [
            {**plan, 'parts': [part if 'literal' in part else
                               {**part, 'context': {**part['context'], 'quality_retry': reasons[plan['task_id']],
                                **({'name_repair': name_repairs[plan['task_id']]}
                                   if plan['task_id'] in name_repairs else {})}}
                               for part in plan['parts']]}
            for plan in plans if plan['task_id'] in reasons
        ]
        retry_tasks = [task for task in tasks if task['task_id'] in reasons]
        retries = list(translate_plans(retry_plans, model, receipts, batch_size=1, parallel=parallel, send=send))
        checked, _, _ = audit(retry_tasks, [r for r in sources if r['task_id'] in reasons],
                              retries, profiles=self.profiles)
        retries_by_id = {r['task_id']: r for r in retries}
        accepted = {r['task_id'] for r in checked
                    if r['status'] in ('CHECKS_PASSED', 'CONTENT_REVIEW')
                    and not retry_warnings.intersection(r['warnings'])}
        for uid in accepted & name_repairs.keys():
            task = next(task for task in retry_tasks if task['task_id'] == uid)
            repair = name_repairs[uid]
            original = repair['previous_korean']
            protected = [span[:2] for span in protected_spans(original, self.profiles[task['game']])]
            pattern = '|'.join(map(re.escape, sorted(repair['surfaces'], key=lambda s: (-len(s), s))))
            hints = defaultdict(set)
            for hint in task['spelling_hints']:
                if hint['ko'] != hint['surface']:
                    hints[hint['surface']].add(hint['ko'])
            parts, start = [], 0
            for match in re.finditer(pattern, original):
                if any(match.start() < b and a < match.end() for a,b in protected):
                    continue
                parts.append(re.escape(original[start:match.start()]))
                allowed = hints[match.group()]
                parts.append('(?:' + '|'.join(map(re.escape, sorted(allowed))) + ')' if allowed
                             else r'[가-힣]+(?:[ ·-][가-힣]+)*')
                start = match.end()
            parts.append(re.escape(original[start:]))
            if not re.fullmatch(''.join(parts), retries_by_id[uid]['korean']):
                accepted.remove(uid)
        return [{**(retries_by_id[r['task_id']] if r['task_id'] in accepted else r),
                 'quality_retry': {'initial_errors': reasons[r['task_id']], 'accepted': r['task_id'] in accepted}}
                if r['task_id'] in reasons else r for r in results]

    def run(self, run_id):
        with closing(self.connect()) as db:
            db.execute("UPDATE runs SET state='running' WHERE id=?", (run_id,))
            db.commit()
            try:
                tasks = json.loads(db.execute('SELECT tasks FROM runs WHERE id=?', (run_id,)).fetchone()[0])
                plans = []
                for task in tasks:
                    try:
                        plans.append({**task, 'parts': plan_parts(task)})
                    except ValueError as error:
                        plans.append({**task, 'planning_issue': str(error)})
                receipts = self.state / f'run-{run_id}'
                receipts.mkdir(exist_ok=True)
                results = list(translate_plans(plans, 'gpt-6-luna', receipts, batch_size=4, parallel=3))
                results = self.retry_quality_failures(tasks, plans, results, receipts)
                with db:
                    baselines = dict(db.execute('SELECT task_id,version_id FROM run_baselines WHERE run_id=?',
                                                (run_id,)))
                    self.record(db, tasks, results, f'run-{run_id}', baselines)
                    db.execute("UPDATE runs SET state='complete' WHERE id=?", (run_id,))
            except Exception as error:
                with db:
                    db.execute("UPDATE runs SET state='failed', message=? WHERE id=?", (str(error), run_id))


def handler_for(work):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, content, mime):
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def send_json(self, value, status=200):
            self.reply(status, json.dumps(value, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8')

        def do_GET(self):
            if self.headers.get('Host') not in (f'127.0.0.1:{self.server.server_port}',
                                                f'localhost:{self.server.server_port}'):
                return self.send_json({'error': 'Open the local workspace URL.'}, 403)
            url = urlsplit(self.path)
            p = {key: values[0] for key, values in parse_qs(url.query, keep_blank_values=True).items()}
            game, query = p.get('game', ''), p.get('q', '')
            page = max(1, int(p.get('page', '1'))) if p.get('page', '1').isdigit() else 1
            with closing(work.connect()) as db:
                if url.path == '/':
                    return self.reply(200, (HERE / 'translation_workspace.html').read_bytes(), 'text/html; charset=utf-8')
                if url.path == '/api/stats':
                    return self.send_json({'tasks': len(work.tasks), 'names': len(work.candidates),
                        'paid_ready': bool(os.environ.get('OPENAI_API_KEY')),
                        'name_fix_selection': True,
                        'games': sorted(work.profiles),
                        'name_kinds': sorted({kind for _, _, kind in work.candidates}
                                             | {kind for _, _, kind in work.manual_terms(db)}),
                        'applied': db.execute('SELECT COUNT(*) FROM applied').fetchone()[0],
                        'receipts': sum(1 for f in (work.data / 'translation_full_results.receipts').glob('*.json')
                                        if f.name != 'run.json'),
                        'ready_to_import': (work.data / 'translation_full_results.jsonl').is_file(),
                        'source_routes': dict(Counter(row['route'] for row in work.rows)),
                        'review': dict(Counter(r['status'] for r in db.execute(
                            'SELECT v.status FROM versions v JOIN '
                            '(SELECT task_id,MAX(id) AS latest FROM versions GROUP BY task_id) x ON v.id=x.latest'))),
                        'runs': [dict(r) for r in db.execute(
                            'SELECT id,state,message,created FROM runs ORDER BY id DESC LIMIT 12')]})
                if url.path == '/export.jsonl':
                    applied = dict(db.execute('SELECT a.task_id,v.korean FROM applied a '
                                              'JOIN versions v ON v.id=a.version_id'))
                    content = ''.join(json.dumps({
                        'game': row['game'], 'dataset': row['dataset'], 'source_id': row['source_id'],
                        'row_uid': row['row_uid'], 'text': applied.get(row['task_id'], row['english']),
                        'state': 'translated' if row['task_id'] in applied else row['route'],
                    }, ensure_ascii=False) + '\n' for row in work.rows)
                    return self.reply(200, content.encode('utf-8'), 'application/x-ndjson; charset=utf-8')
                if url.path == '/api/dictionary':
                    saved = work.dictionary(db)
                    manual = work.manual_terms(db)
                    combined = {**work.candidates, **{
                        key: work.manual_matches(key[0], surface, key[2]) for key, surface in manual.items()
                    }}
                    decisions = latest_decisions(db, work.added_decisions)
                    titled = {(g, word.casefold()) for (g, _), spans in decisions.items()
                              for word, verdict in spans.values() if verdict == 'TITLE_OR_ROLE'}
                    for key, ids in combined.items():
                        if key[:2] not in titled or key in manual or key in saved:
                            continue
                        combined[key] = {uid for uid in ids if any(
                            (n['surface'].casefold(), n['type']) == key[1:] for n in
                            work.retranslation_task(work.tasks[uid], saved, decisions, None, None)['name_candidates'])}
                    candidates = [
                        {'game': g, 'name': n, 'kind': k, 'tasks': len(ids),
                         'surface': manual.get((g, n, k)) or work.surfaces[g, n, k],
                         'suggested_ko': work.suggestions.get((g, n, k)),
                         **saved.get((g, n, k), {})}
                        for (g, n, k), ids in sorted(combined.items(), key=lambda r: (-len(r[1]), r[0]))
                        if (ids or (g, n, k) in manual or (g, n, k) in saved)
                        and (not game or g == game) and (not p.get('kind') or k == p['kind'])
                        and (not p.get('saved') or (g, n, k) in saved) and any(
                            query.casefold() in (value or '').casefold() for value in (
                                n, work.suggestions.get((g, n, k)), saved.get((g, n, k), {}).get('ko'),
                                saved.get((g, n, k), {}).get('applied_ko')
                            ))]
                    return self.send_json({'total': len(candidates), 'items': candidates[(page-1)*30:page*30]})
                if url.path == '/api/dictionary-detail':
                    key = (game, p.get('name', '').casefold(), p.get('kind', ''))
                    dictionary = work.dictionary(db)
                    surface = work.manual_terms(db).get(key)
                    manually_matched = work.manual_matches(game, surface, key[2]) if surface else {}
                    ids = sorted(manually_matched if surface else work.candidates.get(key, ()))
                    items = []
                    for uid in ids[(page-1)*12:page*12]:
                        task = work.scoped_tasks.get(uid, work.tasks[uid])
                        names = manually_matched.get(uid) if surface else [
                            n for n in task['name_candidates'] if (n['surface'].casefold(), n['type']) == key[1:]
                        ]
                        evidence = []
                        for row in work.sources[uid]:
                            for name in names:
                                entry = work.evidence.get((game, row['row_uid'], name['start'], name['end']))
                                if entry and entry not in evidence:
                                    evidence.append(entry)
                        items.append({'task_id': uid, 'dataset': task['dataset'], 'english': task['english'],
                                      'names': names, 'source_ids': [r['source_id'] for r in work.sources[uid]],
                                      'evidence': evidence,
                                      'hints': [h for h in work.with_spellings(task, dictionary)['spelling_hints'] if any(
                                          h['start'] == n['start'] and h['end'] == n['end'] for n in names)]})
                    history = [dict(row) for row in db.execute(
                        'SELECT before_rule,after_rule,affected_tasks,created FROM dictionary_history '
                        'WHERE game=? AND name=? AND kind=? ORDER BY id DESC LIMIT 12', key
                    )]
                    linked_tasks, linked_mismatches = [], []
                    for uid in ids:
                        hints = [hint for hint in work.scoped_tasks.get(uid, {}).get('spelling_hints', [])
                                 if hint.get('rule_id', '').startswith('legacy-glossary:')
                                 and hint['surface'].casefold() == key[1] and hint['type'] == key[2]]
                        if not hints:
                            continue
                        linked_tasks.append(uid)
                        current = db.execute('SELECT v.korean FROM applied a JOIN versions v ON v.id=a.version_id '
                                             'WHERE a.task_id=?', (uid,)).fetchone()
                        if current and any(
                            not re.match(r'^[ \t]*' + re.escape(hint['ko']) + r'[ \t]*:', current[0])
                            if hint['scope'] == 'speaker_prefix' else current[0] != hint['ko'] for hint in hints
                        ):
                            linked_mismatches.append(uid)
                    return self.send_json({'total': len(ids), 'items': items, 'history': history,
                        'occurrences': sum(len(work.sources[uid]) for uid in ids),
                        'linked_tasks': linked_tasks, 'linked_mismatches': linked_mismatches,
                        'same_spelling_occurrences': len(work.same_spelling_occurrences(game, key[1])),
                        'other_contexts': work.other_contexts(key) if page == 1 and ids else []})
                if url.path == '/api/context-results':
                    row = db.execute('SELECT * FROM context_runs WHERE game=? AND name=? ORDER BY id DESC LIMIT 1',
                                     (game, p.get('name', '').casefold())).fetchone()
                    if not row:
                        return self.send_json({'run': None, 'counts': {}, 'items': []})
                    counts = dict(db.execute('SELECT verdict,count(*) FROM context_results WHERE run_id=? GROUP BY verdict',
                                             (row['id'],)))
                    items = [json.loads(record[0]) for record in db.execute(
                        'SELECT payload FROM context_results WHERE run_id=? ORDER BY occurrence LIMIT 12 OFFSET ?',
                        (row['id'], (page - 1) * 12),
                    )]
                    return self.send_json({'run': dict(row), 'counts': counts, 'items': items})
                if url.path == '/api/context-scan':
                    states = {(r['game'], r['name']): r['state'] for r in db.execute(
                        'SELECT game,name,state FROM context_runs ORDER BY id')}
                    rows = [{**r, 'state': states.get((r['game'], r['name']), 'pending')}
                            for r in work.context_scan()
                            if (not game or r['game'] == game)
                            and (not p.get('category') or r['category'] == p['category'])
                            and query.casefold() in r['name']]
                    return self.send_json({'total': len(rows), 'items': rows})
                if url.path == '/api/context-fixes':
                    rows = work.context_fixes(db)
                    return self.send_json({'tasks': len(rows), 'occurrences': sum(
                        len(work.sources[r['task_id']]) for r in rows
                    ), 'by_game': dict(Counter(work.tasks[r['task_id']]['game'] for r in rows))})
                if url.path == '/api/tasks':
                    tasks = work.match_tasks(game, query)
                    return self.send_json({'total': len(tasks), 'items': tasks[(page-1)*30:page*30]})
                if url.path == '/api/review':
                    return self.send_json(work.review_items(
                        db, game, query, p.get('status', 'attention'), p.get('reason', ''), page,
                        search_in=p.get('search_in', 'source'),
                    ))
                if url.path == '/api/history':
                    return self.send_json([dict(r) for r in db.execute('''
                        SELECT h.*, old.korean previous, new.korean current FROM history h
                        LEFT JOIN versions old ON h.before_id=old.id LEFT JOIN versions new ON h.after_id=new.id
                        ORDER BY h.id DESC LIMIT 50
                    ''')])
            self.send_json({'error': 'Unknown route'}, 404)

        def do_POST(self):
            try:
                origin = self.headers.get('Origin')
                host = self.headers.get('Host')
                if host not in (f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'):
                    return self.send_json({'error': 'Open the local workspace URL.'}, 403)
                if origin and origin != f'http://{host}':
                    return self.send_json({'error': 'Invalid origin'}, 403)
                if self.path == '/api/api-key' and (
                    origin != f'http://{host}' or self.headers.get_content_type() != 'application/json'
                ):
                    return self.send_json({'error': '로컬 웹앱에서 키를 입력해 주세요.'}, 403)
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 4_000_000:
                    raise ValueError('Invalid request size.')
                body = json.loads(self.rfile.read(size))
                if self.path == '/api/api-key':
                    key = body['key'].strip()
                    if not key or len(key) > 1024 or any(c.isspace() for c in key):
                        raise ValueError('API 키를 다시 확인해 주세요.')
                    os.environ['OPENAI_API_KEY'] = key
                    return self.send_json({'paid_ready': True})
                with closing(work.connect()) as db, db:
                    if self.path == '/api/dictionary':
                        result = work.dictionary_decision(db, body)
                    elif self.path == '/api/context-run':
                        result = work.start_context(db, body)
                    elif self.path == '/api/context-batch':
                        result = work.start_context_batch(db, body)
                    elif self.path == '/api/dictionary-register':
                        result = work.register_term(db, body)
                    elif self.path == '/api/quality-check':
                        task = work.with_spellings(work.tasks[body['task_id']], work.dictionary(db))
                        ko = body['korean'].strip()
                        reports, _, _ = audit([task], work.sources[task['task_id']],
                                              [{**task, 'status': 'restored', 'korean': ko}],
                                              profiles=work.profiles)
                        result = reports[0]
                    elif self.path == '/api/import':
                        result = work.import_results(db)
                    elif self.path == '/api/run':
                        result = work.start_run(db, body)
                    elif self.path == '/api/rollback':
                        row = db.execute('SELECT * FROM history WHERE id=?', (body['id'],)).fetchone()
                        if not row:
                            raise ValueError('History entry does not exist.')
                        current = db.execute('SELECT version_id FROM applied WHERE task_id=?', (row['task_id'],)).fetchone()
                        if (current[0] if current else None) != row['after_id']:
                            raise ValueError('A newer change exists for this task.')
                        work.apply(db, row['task_id'], row['before_id'], 'rollback')
                        result = {'ok': True}
                    elif self.path == '/api/rollback-run':
                        entries = db.execute('SELECT * FROM history WHERE action=?',
                                             (f"run-{int(body['id'])}",)).fetchall()
                        rolled_back = 0
                        for row in entries:
                            current = db.execute('SELECT version_id FROM applied WHERE task_id=?',
                                                 (row['task_id'],)).fetchone()
                            if current and current[0] == row['after_id']:
                                work.apply(db, row['task_id'], row['before_id'], 'rollback')
                                rolled_back += 1
                        result = {'rolled_back': rolled_back, 'skipped': len(entries) - rolled_back}
                    elif self.path == '/api/edit':
                        task = work.with_spellings(work.tasks[body['task_id']], work.dictionary(db))
                        ko = body['korean'].strip()
                        if not ko:
                            raise ValueError('Enter the corrected translation.')
                        origin = 'manual-' + os.urandom(12).hex()
                        work.record(db, [task], [{**task, 'status': 'restored', 'korean': ko}], origin)
                        result = {'status': db.execute('SELECT status FROM versions WHERE origin=?', (origin,)).fetchone()[0]}
                    else:
                        return self.send_json({'error': 'Unknown route'}, 404)
                self.send_json(result)
            except (ValueError, KeyError, TypeError) as error:
                self.send_json({'error': str(error)}, 400)

    return Handler


def prepare_new_project(raw, destination, english_column, id_column, nlp_mode):
    from classifier_v2 import load_nlp, run
    from entity_handoff import PASSING_STATES
    from run_classifier_v2 import csv_input

    if destination.exists():
        raise ValueError('New projects require a new --data directory.')
    rows = csv_input(raw, english_column, id_column)
    if not rows:
        raise ValueError('The source CSV is empty.')
    game = rows[0]['game']
    nlp, description = load_nlp(mode=nlp_mode)
    result = run(rows, nlp=nlp)
    grouping = defaultdict(list)
    decisions = []
    for mention in result['mentions']:
        grouping[mention['row_uid']].append(mention)
        handoff = mention['entity_handoff']
        if handoff['state'] in PASSING_STATES:
            decisions.append({**mention, 'candidate': mention['mention'], 'verdict': 'NAME',
                              'entity_type': handoff['type'], 'validation_issue': ''})
    for row in rows:
        row['mentions'] = grouping[row['row_uid']]
    sources, tasks = prepare({game: rows}, decisions, {}, {})
    destination.mkdir(parents=True)
    write_jsonl(destination / 'classifier_occurrences.jsonl', rows)
    write_jsonl(destination / 'source_rows.jsonl', sources)
    write_jsonl(destination / 'translation_tasks.jsonl', tasks)
    print(f'Classified and prepared {len(rows)} rows using {description}.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--state', type=Path)
    parser.add_argument('--raw-csv', type=Path, help='classify and prepare a new project before opening it')
    parser.add_argument('--english-column', default='')
    parser.add_argument('--id-column', default='')
    parser.add_argument('--nlp', choices=['off', 'auto', 'required'], default='auto')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--prompt-key', action='store_true')
    args = parser.parse_args()
    if args.raw_csv:
        prepare_new_project(args.raw_csv, args.data, args.english_column, args.id_column, args.nlp)
    state = args.state or (HERE.parent / 'work_translation_workspace' if args.data == DEFAULT_INPUT
                           else args.data / 'workspace_state')
    if args.prompt_key and not os.environ.get('OPENAI_API_KEY'):
        os.environ['OPENAI_API_KEY'] = getpass('OpenAI API key (hidden): ')
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(Workspace(args.data, state)))
    print(f'http://127.0.0.1:{args.port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
