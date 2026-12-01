"""Collect Google NMT with only protected game syntax supplied as preprocessing."""
import argparse
import csv
from contextlib import ExitStack
import html
from pathlib import Path
import re
from urllib.error import HTTPError, URLError

from auto_syntax import MARKER
from benchmark_providers import api_key
from poster_baselines import google_batch, pending_batches
from prepare_classifier_input import load_jsonl
from translate_prepared_pilot import restore


def protected_html(masked):
    return MARKER.sub(lambda m: f'<span translate="no">{m.group()}</span>', html.escape(masked))


def recover(task, rendered):
    rendered = html.unescape(re.sub(r'</?span\b[^>]*>', '', rendered, flags=re.I))
    masked = task['masked_english']
    mark_ids = MARKER.findall(masked)
    if len(mark_ids) != len(set(mark_ids)) or len(mark_ids) != len(task['restoration_tokens']):
        raise ValueError('Invalid frozen marker mapping')
    markers = dict(zip(mark_ids, task['restoration_tokens'], strict=True))
    if MARKER.sub(lambda m: markers[m.group()], masked) != task['english']:
        raise ValueError('Frozen marker mapping does not match the English input')
    return restore({'markers': markers, 'prefix': '', 'suffix': ''}, rendered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--failure-log', type=Path)
    args = parser.parse_args()
    tasks = {t['task_id']: t for t in load_jsonl(args.tasks)}
    expected = {uid: protected_html(t['masked_english']) for uid, t in tasks.items()}
    completed = set()
    if args.output.exists():
        with args.output.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                uid = row['occurrence_id']
                if (uid in completed or uid not in tasks or row['english'] != tasks[uid]['english']
                        or row['provider'] != 'google-protected' or row['model'] != 'nmt'):
                    parser.error('Saved rows do not match this Google protected run')
                completed.add(uid)
    if len(completed) == len(tasks):
        return
    key = api_key('google')
    rejected = 0
    with ExitStack() as stack:
        stream = stack.enter_context(args.output.open('a', encoding='utf-8-sig', newline=''))
        failure = None
        if args.failure_log:
            failure_stream = stack.enter_context(args.failure_log.open('a', encoding='utf-8-sig', newline=''))
            failure = csv.writer(failure_stream)
            if failure_stream.tell() == 0:
                failure.writerow(['task_id', 'reason'])
        writer = csv.writer(stream)
        if stream.tell() == 0:
            writer.writerow(['occurrence_id', 'english', 'provider', 'model', 'korean', 'restore_status'])
        saved = len(completed)
        for batch in pending_batches(expected, completed, 'google'):
            try:
                output = google_batch(key, [text for _, text in batch], format='html')
            except HTTPError as error:
                if failure:
                    failure.writerows((uid, f'http_{error.code}') for uid, _ in batch)
                parser.exit(1, f'Google protected: HTTP {error.code}. Saved results can be resumed.\n')
            except (URLError, TimeoutError, ValueError, KeyError) as error:
                if failure:
                    failure.writerows((uid, type(error).__name__) for uid, _ in batch)
                parser.exit(1, 'Google protected request failed. Saved results can be resumed.\n')
            for (uid, _), rendered in zip(batch, output, strict=True):
                try:
                    korean = recover(tasks[uid], rendered)
                    if not korean.strip():
                        raise ValueError('Empty translation')
                    status = 'restored'
                except ValueError as error:
                    korean, status = '', 'marker_review'
                    rejected += 1
                    if failure:
                        failure.writerow([uid, str(error)])
                writer.writerow([uid, tasks[uid]['english'], 'google-protected', 'nmt', korean, status])
            stream.flush()
            before, saved = saved, saved + len(batch)
            if before // 100 != saved // 100 or saved == len(tasks):
                print(f'Google protected: {saved}/{len(tasks)} saved; {rejected} new marker reviews', flush=True)


if __name__ == '__main__':
    main()
