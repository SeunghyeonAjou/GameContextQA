"""Recount a classifier review export without emitting source text or identifiers."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--occurrences', type=Path, required=True)
    parser.add_argument('--review-queue', type=Path, required=True)
    parser.add_argument('--priority-queue', type=Path, required=True)
    args = parser.parse_args()
    mentions, queue, priority = map(rows, (args.occurrences,args.review_queue,args.priority_queue))
    decisions = Counter(r['decision'] for r in mentions)
    if sum(int(r['count']) for r in queue) != decisions['REVIEW']:
        parser.error('The queue and occurrences do not represent the same review state')
    if not {r['group_id'] for r in priority} <= {r['group_id'] for r in queue}:
        parser.error('The priority queue contains unknown review groups')
    print(json.dumps(dict(candidate_spans=len(mentions),
                          distinct_sources=len({r['occurrence_id'] for r in mentions}),
                          occurrence_decisions=decisions, review_groups=len(queue),
                          priority_groups=len(priority),
                          priority_occurrences=sum(int(r['count']) for r in priority)), indent=2))


if __name__=='__main__':
    main()
