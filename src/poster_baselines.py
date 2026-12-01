"""Collect raw English-to-Korean baselines on a fixed CSV; resume by occurrence ID."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import html
from itertools import islice
import time
from pathlib import Path
from urllib.error import HTTPError, URLError

from benchmark_providers import LLM_PROVIDERS, api_key, llm_request, post


def translate(provider, model, key, english, request_llm=None):
    instruction = 'Translate the English game text below into Korean. Return only the translation.\n\n'
    if request_llm:
        return request_llm(instruction + english, model, 120, None)[0]
    return google_batch(key, [english])[0]


def google_batch(key, strings, *, format='text'):
    reply = post('https://translation.googleapis.com/language/translate/v2',
                 {'X-Goog-Api-Key': key},
                 {'q': strings, 'source': 'en', 'target': 'ko', 'format': format, 'model': 'nmt'})
    rows = reply['data']['translations']
    if len(rows) != len(strings):
        raise ValueError('Google response count differs from request')
    return [row['translatedText'] if format == 'html' else html.unescape(row['translatedText']) for row in rows]


def pending_batches(expected, completed, provider):
    batch, size = [], 0
    for uid, english in expected.items():
        if uid in completed:
            continue
        length = len(english.encode('utf-8'))
        if batch and (provider != 'google' or len(batch) >= 32 or size + length > 5000):
            yield batch
            batch, size = [], 0
        batch.append((uid, english))
        size += length
    if batch:
        yield batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--provider', choices=(*LLM_PROVIDERS, 'google'), required=True)
    parser.add_argument('--model')
    parser.add_argument('--parallel', type=int, choices=range(1, 9), default=1)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if args.provider != 'google' and not args.model:
        parser.error('--model is required for LLM baselines')
    model = 'nmt' if args.provider == 'google' else args.model
    with args.input.open(encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    expected = {row['occurrence_id']: row['english'] for row in rows}
    if len(expected) != len(rows):
        parser.error('Duplicate occurrence IDs')
    completed = set()
    if args.output.exists():
        with args.output.open(encoding='utf-8-sig', newline='') as source:
            for row in csv.DictReader(source):
                uid = row['occurrence_id']
                if (uid in completed or expected.get(uid) != row['english']
                        or row['provider'] != args.provider or row['model'] != model):
                    parser.error('Existing output does not match the requested run')
                completed.add(uid)
    print(f'{args.provider}/{model}: {len(completed)}/{len(rows)} saved.', flush=True)
    if not args.run:
        return
    try:
        key = api_key(args.provider)
    except ValueError as error:
        parser.error(str(error))
    request_llm = llm_request(args.provider, key) if args.provider in LLM_PROVIDERS else None
    def request(batch):
        uid, english = batch[0]
        for attempt in range(3):
            delay = 2 ** (attempt + 1)
            try:
                translations = (google_batch(key, [text for _, text in batch]) if args.provider == 'google'
                                else [translate(args.provider, model, key, english, request_llm)])
                if all(korean.strip() for korean in translations):
                    return batch, translations, None, False
                reason = 'Empty translation'
            except HTTPError as error:
                reason = f'HTTP {error.code}'
                if error.code not in (408, 429, 500, 502, 503, 504):
                    return batch, None, reason, True
                retry_after = error.headers.get('Retry-After', '') if error.headers else ''
                if retry_after.isdigit():
                    delay = min(120, max(delay, int(retry_after)))
            except (URLError, TimeoutError):
                reason = 'Temporary network failure'
            except (ValueError, KeyError, TypeError):
                reason = 'Invalid translation response'
            if attempt < 2:
                time.sleep(delay)
        return batch, None, reason, False

    with args.output.open('a', encoding='utf-8-sig', newline='') as stream, ThreadPoolExecutor(args.parallel) as pool:
        writer = csv.DictWriter(stream, fieldnames=['occurrence_id', 'english', 'provider', 'model', 'korean'])
        if stream.tell() == 0:
            writer.writeheader()
        pending = pending_batches(expected, completed, args.provider)
        saved = len(completed)
        failed = 0
        stalled = 0
        while chunk := list(islice(pending, args.parallel)):
            fatal = False
            chunk_start = saved
            for batch, translations, error, permanent in pool.map(request, chunk):
                if error:
                    print(f'{batch[0][0]}: {error} ({len(batch)} unsaved rows)', flush=True)
                    failed += len(batch)
                    fatal |= permanent
                    continue
                writer.writerows(dict(occurrence_id=i, english=text, provider=args.provider, model=model, korean=ko)
                                 for (i, text), ko in zip(batch, translations, strict=True))
                stream.flush()
                previous, saved = saved, saved + len(batch)
                if saved // 100 != previous // 100 or saved == len(expected):
                    print(f'{saved}/{len(expected)} saved', flush=True)
            if fatal:
                parser.exit(1, 'Provider rejected the request. Saved rows can be resumed.\n')
            stalled = stalled + 1 if saved == chunk_start else 0
            if stalled >= 3:
                parser.exit(1, 'Repeated provider failures without progress. Saved rows can be resumed.\n')
        if failed:
            parser.exit(1, f'{failed} rows still pending. Saved rows can be resumed.\n')


if __name__ == '__main__':
    main()
