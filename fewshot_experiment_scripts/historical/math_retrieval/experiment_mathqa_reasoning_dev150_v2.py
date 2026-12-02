#!/usr/bin/env python3
"""Test reasoning before the answer on the existing MathQA dev150 plan."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
from math import comb
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

MODEL = 'qwen3:4b-instruct'
OPTIONS = dict(temperature=0, seed=42, num_ctx=16384, num_predict=2048)
CONDITIONS = ('zero', 'fixed3_label', 'fixed3_process')
LETTERS = 'ABCDE'
SCHEMA = {
    'type': 'array',
    'prefixItems': [
        {'type': 'string', 'minLength': 1},
        {'type': 'string', 'enum': list(LETTERS)},
    ],
    'minItems': 2,
    'maxItems': 2,
}
PREFLIGHT_REQUESTS = len(CONDITIONS)


def score(raw, gold, done_reason):
    if done_reason == 'length':
        return dict(prediction=None, correct=False, status='output_limit')
    try:
        obj = json.loads(raw)
    except (ValueError, RecursionError):
        return dict(prediction=None, correct=False, status='invalid_json')
    if (
        not isinstance(obj, list) or len(obj) != 2
        or not isinstance(obj[0], str) or not obj[0].strip()
        or obj[1] not in list(LETTERS)
    ):
        return dict(prediction=None, correct=False, status='invalid_schema')
    prediction = obj[1]
    return dict(prediction=prediction, correct=prediction == gold, status='valid')


def question(row):
    choices = '\n'.join(f"{label}) {row['options'][label]}" for label in LETTERS)
    return f"{row['question']}\n\n{choices}"


def messages(case, examples, condition):
    out = [dict(role='system', content='Solve the multiple-choice math problem. '
                'For the current question, write a brief calculation or explanation first, '
                'then select the answer. Return only a two-element JSON array. '
                'The first element is your brief calculation. Save the option letter for the second element. '
                'The second element must be one of "A", "B", "C", "D", or "E". '
                'Example format: ["Brief calculation goes here.","A"].')]
    if condition != 'zero':
        for example in examples:
            answer = json.dumps({'answer': example['answer']}, separators=(',', ':'))
            if condition == 'fixed3_process':
                answer = example['rationale'] + '\n\n' + answer
            out.extend([dict(role='user', content=question(example)),
                        dict(role='assistant', content=answer)])
    return out + [dict(role='user', content=question(case))]


def api(endpoint, route, data=None):
    body = None if data is None else json.dumps(data).encode()
    request = Request(f'{endpoint.rstrip("/")}/api/{route}', data=body,
                      headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=900) as response:
        return json.load(response)


def atomic_write(path, content):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + '\n'


def counts(rows):
    correct = sum(r['correct'] for r in rows)
    statuses = Counter(r['status'] for r in rows)
    valid = statuses['valid']
    return dict(n=len(rows), correct=correct, accuracy=correct / len(rows) if rows else None,
                valid_answers=valid, accuracy_on_valid=correct / valid if valid else None,
                invalid_json=statuses['invalid_json'], invalid_schema=statuses['invalid_schema'],
                output_limit=statuses['output_limit'])


def paired(rows, left, right):
    first = {r['id']: r['correct'] for r in rows if r['condition'] == left}
    second = {r['id']: r['correct'] for r in rows if r['condition'] == right}
    common = first.keys() & second.keys()
    return dict(n=len(common), improved=sum(not first[k] and second[k] for k in common),
                harmed=sum(first[k] and not second[k] for k in common))


def read_baseline(directory, protocol, jobs):
    original = json.loads((directory / 'protocol.json').read_bytes())
    keys = ('model', 'digest', 'ollama_version', 'generation', 'plan_sha256')
    changed = [key for key in keys if original.get(key) != protocol[key]]
    if changed:
        raise ValueError(f'Answer-only baseline mismatch: {", ".join(changed)}')
    if original.get('schema') != {
        'type': 'object',
        'properties': {'answer': {'type': 'string', 'enum': list(LETTERS)}},
        'required': ['answer'],
        'additionalProperties': False,
    }:
        raise ValueError('Baseline did not use the expected answer-only schema')
    rows = {}
    with (directory / 'results.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            key = row['id'], row['condition']
            if key in rows:
                raise ValueError(f'Duplicate baseline result: {key}')
            rows[key] = row
    if len(rows) != len(jobs):
        raise ValueError('Baseline must contain all 450 results')
    for case, condition in jobs:
        row = rows[case['id'], condition]
        if (row['gold'], row['cohort'], row['bucket']) != (
            case['answer'], case['cohort'], case['bucket']
        ):
            raise ValueError(f'Baseline metadata mismatch for {case["id"]}/{condition}')
    return rows


def compare_output_modes(rows, baseline):
    old = [baseline[row['id'], row['condition']] for row in rows]
    improved = sum(not a['correct'] and b['correct'] for a, b in zip(old, rows))
    harmed = sum(a['correct'] and not b['correct'] for a, b in zip(old, rows))
    discordant = improved + harmed
    p = min(1.0, 2 * sum(comb(discordant, i) / (2 ** discordant)
                         for i in range(min(improved, harmed) + 1)))
    before, after = counts(old), counts(rows)
    return dict(answer_only=before, reasoning_then_answer=after, paired_n=len(rows),
                improved=improved, harmed=harmed, delta_pp=100 * (improved - harmed) / len(rows),
                mcnemar_exact_p_unadjusted=p)


def run(args, raw, plan, jobs):
    version = api(args.api, 'version')['version']
    tags = {m['name']: m['digest'] for m in api(args.api, 'tags')['models']}
    protocol = dict(model=MODEL, digest=tags[MODEL], ollama_version=version,
                    generation=OPTIONS, schema=SCHEMA, plan_sha256=hashlib.sha256(raw).hexdigest(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    baseline = read_baseline(args.baseline, protocol, jobs)
    protocol['baseline_results_sha256'] = hashlib.sha256(
        (args.baseline / 'results.jsonl').read_bytes()).hexdigest()
    protocol_path = args.out / 'protocol.json'
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding='utf-8')) != protocol:
            raise ValueError('Protocol changed. Restore the original setup or use a new output folder.')
    else:
        atomic_write(protocol_path, json_text(protocol))

    records = args.out / 'records'
    records.mkdir(exist_ok=True)
    rows = {}
    for i, (case, condition) in enumerate(jobs, start=1):
        path = records / f'{i:03}.json'
        if path.exists():
            row = json.loads(path.read_text(encoding='utf-8'))
            if (row['id'], row['condition'], row['cohort']) != (case['id'], condition, case['cohort']):
                raise ValueError(f'Checkpoint mismatch: {path}')
            rows[i] = row
    print(f'Resuming [{len(rows)}/{len(jobs)}]', flush=True)
    for i in range(1, PREFLIGHT_REQUESTS + 1):
        if i in rows and rows[i]['status'] != 'valid':
            raise SystemExit(f'Preflight previously failed. Inspect {records / f"{i:03}.json"}.')
    finished = Counter(r['condition'] for r in rows.values())
    for i, (case, condition) in enumerate(jobs, start=1):
        if i in rows:
            continue
        start = time.monotonic()
        reply = api(args.api, 'chat', dict(model=MODEL, stream=False, keep_alive='5m',
                    options=OPTIONS, format=SCHEMA, messages=messages(case, plan['examples'], condition)))
        content = reply['message']['content']
        if not reply.get('done') or not isinstance(content, str):
            raise ValueError(f'Incomplete response for {case["id"]}/{condition}')
        row = dict(id=case['id'], bucket=case['bucket'], cohort=case['cohort'], condition=condition,
                   gold=case['answer'], raw=content, done_reason=reply.get('done_reason'),
                   eval_count=reply.get('eval_count'), elapsed_seconds=round(time.monotonic()-start, 3),
                   **score(content, case['answer'], reply.get('done_reason')))
        atomic_write(records / f'{i:03}.json', json_text(row))
        rows[i] = row
        finished[condition] += 1
        print(f'[{len(rows)}/{len(jobs)}] {condition} [{finished[condition]}/{len(plan["cases"])}] '
              f'{case["id"]} prediction={row["prediction"]} correct={row["correct"]} status={row["status"]} '
              f'time={row["elapsed_seconds"]}s', flush=True)
        if i <= PREFLIGHT_REQUESTS and row['status'] != 'valid':
            raise SystemExit(f'Preflight failed ({row["status"]}). Inspect {records / f"{i:03}.json"}.')
        if i == PREFLIGHT_REQUESTS:
            print('Live format preflight passed for all three conditions.', flush=True)
    finished_rows = [rows[i] for i in sorted(rows)]
    summary = dict(model=MODEL, planned=len(jobs), received=len(rows), cohorts={})
    for cohort in ('pilot30', 'new120', 'all150'):
        subset = [r for r in finished_rows if cohort == 'all150' or r['cohort'] == cohort]
        section = summary['cohorts'][cohort] = dict(conditions={}, paired={}, output_mode_comparison={})
        for condition in CONDITIONS:
            group = [r for r in subset if r['condition'] == condition]
            section['output_mode_comparison'][condition] = compare_output_modes(group, baseline)
            section['conditions'][condition] = dict(**counts(group), by_operation_count={
                b: counts([r for r in group if r['bucket'] == b]) for b in ('1', '2–3', '4+')
            })
        for left, right in [('zero', 'fixed3_label'), ('zero', 'fixed3_process'),
                            ('fixed3_label', 'fixed3_process')]:
            section['paired'][f'{left}->{right}'] = paired(subset, left, right)
    atomic_write(args.out / 'results.jsonl', ''.join(
        json.dumps(r, ensure_ascii=False) + '\n' for r in finished_rows))
    atomic_write(args.out / 'summary.json', json_text(summary))
    print('Summary:', json.dumps(summary, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('plan.json'))
    parser.add_argument('--baseline', type=Path, default=Path('results/mathqa_structured_4b_dev150_v1'))
    parser.add_argument('--out', type=Path, default=Path('results/mathqa_reasoning_4b_dev150_v2'))
    parser.add_argument('--api', default='http://127.0.0.1:11435')
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    plan = json.loads(raw)
    bins = Counter((r['cohort'], r['bucket']) for r in plan['cases'])
    expected = {(c, b): n for c, n in [('pilot30', 10), ('new120', 40)]
                for b in ('1', '2–3', '4+')}
    if bins != expected or len({r['id'] for r in plan['cases']}) != 150 or len(plan['examples']) != 3:
        raise ValueError('Expected 30 pilot cases, 120 new cases, and three examples')
    jobs = [(case, condition) for case in plan['cases'] for condition in CONDITIONS]
    print(f'{MODEL} | 150 questions × 3 conditions = {len(jobs)} requests')
    print('Fixed example IDs:', [r['id'] for r in plan['examples']])
    if args.preview:
        print('Offline preview passed.')
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('A runner is already using this output directory.')
        run(args, raw, plan, jobs)


if __name__ == '__main__':
    main()
