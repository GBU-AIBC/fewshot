#!/usr/bin/env python3
"""Prepare a read-only MathQA candidate audit before the 30-question pilot."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata


OPTION = re.compile(r'(?:^|,)\s*([a-e])\s*\)\s*', re.I)
OPERATION = re.compile(r'[a-z][a-z0-9_]*\([^()]*\)', re.I)
SEED = 'mathqa-choice-pilot-v1'
BUCKETS = ('1', '2–3', '4+')
KNOWN_DEFECT = (
    'a multiple choice test consists of 4 questions , and each question has 5 answer choices . '
    'in how many r ways can the test be completed if every question is unanswered ?'
)


def normalize(value):
    text = unicodedata.normalize('NFKC', value).casefold()
    return re.sub(r'\s+', '', text)


def parse_options(value):
    hits = list(OPTION.finditer(value.strip()))
    if not hits or hits[0].start() != 0 or [m[1].upper() for m in hits] != list('ABCDE'):
        return None
    text = value.strip()
    options = {
        match[1].upper(): text[match.end():hits[i + 1].start() if i < 4 else len(text)].strip()
        for i, match in enumerate(hits)
    }
    if any(not choice for choice in options.values()):
        return None
    if len({normalize(choice) for choice in options.values()}) != 5:
        return None
    return options


def load(path):
    raw = path.read_bytes()
    data = json.loads(raw.decode('utf-8-sig'))
    if not isinstance(data, list) or not data or not all(isinstance(row, dict) for row in data):
        raise ValueError(f'{path}: expected a nonempty JSON array of objects')
    return data, hashlib.sha256(raw).hexdigest()


def screen(rows, split, excluded):
    result, reasons, seen = [], Counter(), set()
    for i, row in enumerate(rows):
        required = ['Problem', 'Rationale', 'options', 'correct', 'linear_formula']
        if any(not isinstance(row.get(k), str) or not row[k].strip() for k in required):
            reasons['missing_fields'] += 1
            continue
        question = row['Problem'].strip()
        key = normalize(question)
        if key == normalize(KNOWN_DEFECT):
            reasons['known_question_rationale_mismatch'] += 1
            continue
        if key in excluded or key in seen:
            reasons['duplicate_question'] += 1
            continue
        options = parse_options(row['options'])
        answer = row['correct'].strip().upper()
        if not options or answer not in options:
            reasons['invalid_options_or_label'] += 1
            continue
        formula = row['linear_formula'].strip()
        operations = [part.strip() for part in formula.rstrip('|').split('|')]
        if not all(OPERATION.fullmatch(part) for part in operations):
            reasons['unrecognized_linear_formula'] += 1
            continue
        steps = len(operations)
        bucket = '1' if steps == 1 else '2–3' if steps <= 3 else '4+'
        result.append(dict(
            id=f'{split}:{i}', question=question, options=options, answer=answer,
            answer_text=options[answer], rationale=row['Rationale'].strip(),
            annotated_formula=row.get('annotated_formula'), linear_formula=formula,
            operation_count=steps, bucket=bucket, category=row.get('category'),
        ))
        seen.add(key)
    return result, reasons


def sample(rows, per_bucket):
    ordered = sorted(rows, key=lambda r: hashlib.sha256(
        f'{SEED}/{r["id"]}'.encode()).hexdigest())
    chosen = []
    for bucket in BUCKETS:
        group = [r for r in ordered if r['bucket'] == bucket]
        if len(group) < per_bucket:
            raise ValueError(f'Operation bucket {bucket}: need {per_bucket}, have {len(group)}')
        chosen.extend(group[:per_bucket])
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    train, train_sha = load(args.root / 'train.json')
    dev, dev_sha = load(args.root / 'dev.json')
    dev_keys = {normalize(r['Problem']) for r in dev if isinstance(r.get('Problem'), str)}
    train_rows, train_reasons = screen(train, 'train', dev_keys)
    dev_rows, dev_reasons = screen(dev, 'dev', set())
    report = dict(
        purpose='Review training demonstration candidates and development question/answer candidates.',
        protocol='Choose 3 training demonstrations and 30 development questions after review. '
                 'Operation-count bins are approximate, not official difficulty. '
                 'Indices in IDs are zero-based source rows. Test splits were not read.',
        source_sha256={'train.json': train_sha, 'dev.json': dev_sha},
        raw_counts={'train': len(train), 'dev': len(dev)},
        eligible_by_operations={split: dict(Counter(r['bucket'] for r in rows))
                                for split, rows in [('train', train_rows), ('dev', dev_rows)]},
        excluded={'train': dict(train_reasons), 'dev': dict(dev_reasons)},
        training_candidates=sample(train_rows, 4), development_candidates=sample(dev_rows, 12),
    )
    with args.out.open('x', encoding='utf-8') as file:
        json.dump(report, file, ensure_ascii=True, indent=2)
        file.write('\n')
    print('Eligible by operation count:', report['eligible_by_operations'])
    print('Excluded:', report['excluded'])
    print('Wrote 12 training candidates and 36 development candidates to', args.out)


if __name__ == '__main__':
    main()
