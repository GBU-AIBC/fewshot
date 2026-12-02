"""Build MathQA retrieval inputs on Windows from the original training split."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from prepare_mathqa_mc_pilot import load, normalize, screen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True, type=Path)
    parser.add_argument('--dev', required=True, type=Path)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    train, digest = load(args.train)
    plan = json.loads(args.plan.read_bytes())
    if digest != plan['source_sha256']['train.json']:
        raise ValueError('train.json does not match the dataset used for the previous plan.')
    dev, dev_digest = load(args.dev)
    if dev_digest != plan['source_sha256']['dev.json']:
        raise ValueError('dev.json does not match the dataset used for the previous plan.')
    blocked = {normalize(r['Problem']) for r in dev if isinstance(r.get('Problem'), str)}
    blocked.update(normalize(r['question']) for r in plan['cases'])
    rows, excluded = screen(train, 'train', blocked)
    eligible = [r for r in rows if not any(re.match(r'^\s*[a-e]\s*\)', value, re.I)
                                           for value in r['options'].values())]
    keys = ('id', 'question', 'options', 'answer', 'rationale', 'bucket')
    candidates = [{key: r[key] for key in keys} for r in eligible]
    by_id = {r['id']:r for r in candidates}
    for demo in plan['examples']:
        if by_id.get(demo['id']) != {key: demo[key] for key in keys}:
            raise ValueError(f'Cannot verify fixed example {demo["id"]} in the training split.')
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(dict(train_sha256=digest, dev_sha256=dev_digest, candidates=candidates), stream, ensure_ascii=False)
    print('Eligible train:', dict(Counter(r['bucket'] for r in candidates)))
    print('Screening exclusions:', dict(excluded), 'nested option labels:', len(rows) - len(eligible))


if __name__ == '__main__':
    main()
