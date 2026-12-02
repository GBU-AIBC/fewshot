"""Draw two disjoint MathQA development batches of 300 questions each."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from prepare_mathqa_mc_pilot import BUCKETS, load, normalize, screen

BATCHES = ('repeat1', 'repeat2')
SEED = 'mathqa-top10-repeat600-v1'


def rank(row, stage):
    return hashlib.sha256(f'{SEED}/{stage}/{row["id"]}'.encode()).hexdigest()


def sample(previous, dev):
    if len(previous['cases']) != 300:
        raise ValueError('Expected the original 300-question MathQA plan.')
    blocked = {normalize(row['question']) for row in previous['cases'] + previous['examples']}
    blocked.update(normalize(dev[int(pid.split(':')[1])]['Problem'])
                   for pid in previous['previous_candidate_ids'])
    rows, _ = screen(dev, 'dev', blocked)
    eligible = [row for row in rows if not any(re.match(r'^\s*[a-e]\s*\)', option, re.I)
                                              for option in row['options'].values())]
    batches = {name: [] for name in BATCHES}
    for bucket in BUCKETS:
        ordered = sorted((row for row in eligible if row['bucket'] == bucket),
                         key=lambda row: rank(row, 'draw'))
        if len(ordered) < 200:
            raise ValueError(f'Need 200 fresh questions in {bucket}, found {len(ordered)}')
        for i, name in enumerate(BATCHES):
            for row in ordered[100*i:100*(i+1)]:
                keys = ('id', 'question', 'options', 'answer', 'bucket', 'operation_count', 'category')
                batches[name].append(dict({key: row[key] for key in keys}, cohort=name))
    return [row for name in BATCHES for row in sorted(batches[name], key=lambda r: rank(r, 'order'))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dev', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    raw = args.previous.read_bytes()
    previous = json.loads(raw)
    dev, digest = load(args.dev)
    if digest != previous['source_sha256']['dev.json']:
        raise ValueError('Use the same MathQA dev.json as the previous experiment.')
    plan = dict(previous_plan_sha256=hashlib.sha256(raw).hexdigest(),
                source_sha256=previous['source_sha256'], examples=previous['examples'],
                cases=sample(previous, dev))
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(plan, stream, ensure_ascii=False)
    print('Saved repeat1 and repeat2, 300 questions each:', args.out.resolve())


if __name__ == '__main__':
    main()
