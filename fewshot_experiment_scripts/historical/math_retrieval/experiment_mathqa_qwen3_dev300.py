#!/usr/bin/env python3
"""Compare three Qwen3 sizes on 300 matched MathQA questions and six conditions."""
import argparse
from collections import Counter
import fcntl
import hashlib
from itertools import combinations
import json
from pathlib import Path
import time

import experiment_mathqa_structured_dev150 as direct
import experiment_mathqa_reasoning_dev150_v2 as reasoning

MODELS = tuple(f'qwen3:{size}-q4_K_M' for size in ('1.7b', '4b', '8b'))
MODES = {'answer_only': direct, 'reasoning_then_answer': reasoning}
CONDITIONS = reasoning.CONDITIONS
BUCKETS = ('1', '2–3', '4+')
COHORTS = ('pilot30', 'new120', 'new150', 'all300')


def make_jobs(cases):
    return [(model, case, mode, condition) for model in MODELS for case in cases
            for mode in MODES for condition in CONDITIONS]


def validate_plan(plan):
    expected = {(cohort, bucket): n for cohort, n in
                [('pilot30', 10), ('new120', 40), ('new150', 50)] for bucket in BUCKETS}
    cases = plan['cases']
    if Counter((r['cohort'], r['bucket']) for r in cases) != expected:
        raise ValueError('Expected the original 150 and 150 new cases, balanced by operation-count bucket.')
    if len({r['id'] for r in cases}) != 300 or len(plan['examples']) != 3:
        raise ValueError('Expected 300 unique questions and the original three examples.')


def run_job(endpoint, job, examples):
    model, case, mode, condition = job
    impl = MODES[mode]
    start = time.monotonic()
    reply = direct.api(endpoint, 'chat', dict(
        model=model, stream=False, think=False, keep_alive='5m', options=direct.OPTIONS,
        format=impl.SCHEMA, messages=impl.messages(case, examples, condition),
    ))
    message = reply['message']
    if not reply.get('done') or not isinstance(message.get('content'), str):
        raise ValueError(f'Incomplete response for {model}/{case["id"]}/{mode}/{condition}')
    if message.get('thinking'):
        raise ValueError(f'{model} returned a thinking field despite think=False.')
    content = message['content']
    done_reason = reply.get('done_reason')
    return dict(model=model, id=case['id'], mode=mode, condition=condition,
                cohort=case['cohort'], bucket=case['bucket'], gold=case['answer'],
                raw=content, done_reason=done_reason, eval_count=reply.get('eval_count'),
                elapsed_seconds=round(time.monotonic() - start, 3),
                **impl.score(content, case['answer'], done_reason))


def summarize(rows):
    result = dict(planned=5400, received=len(rows), models={})
    for model in MODELS:
        model_rows = [r for r in rows if r['model'] == model]
        report = result['models'][model] = {}
        for cohort in COHORTS:
            cohort_rows = [r for r in model_rows if cohort == 'all300' or r['cohort'] == cohort]
            section = report[cohort] = dict(modes={}, output_mode_comparison={})
            for mode in MODES:
                mode_rows = [r for r in cohort_rows if r['mode'] == mode]
                section['modes'][mode] = {
                    'conditions': {
                        c: dict(direct.counts([r for r in mode_rows if r['condition'] == c]),
                                by_operation_count={
                                    bucket: direct.counts([r for r in mode_rows
                                                            if r['condition'] == c and r['bucket'] == bucket])
                                    for bucket in BUCKETS})
                        for c in CONDITIONS
                    },
                    'paired': {f'{left}->{right}': direct.paired(mode_rows, left, right)
                               for left, right in combinations(CONDITIONS, 2)},
                }
            baseline = {(r['id'], r['condition']): r for r in cohort_rows if r['mode'] == 'answer_only'}
            for condition in CONDITIONS:
                match = [r for r in cohort_rows
                         if r['mode'] == 'reasoning_then_answer' and r['condition'] == condition]
                comparison = reasoning.compare_output_modes(match, baseline)
                section['output_mode_comparison'][condition] = {
                    key: comparison[key] for key in
                    ('paired_n', 'improved', 'harmed', 'delta_pp', 'mcnemar_exact_p_unadjusted')
                }
    return result


def run(args, raw, plan, jobs):
    tags = {m['name']: m['digest'] for m in direct.api(args.api, 'tags')['models']}
    missing = [m for m in MODELS if m not in tags]
    if missing:
        raise SystemExit('Missing Ollama tags: ' + ', '.join(missing))
    scripts = (Path(__file__), Path(direct.__file__), Path(reasoning.__file__))
    protocol = dict(
        models={m: tags[m] for m in MODELS}, api=args.api, think=False,
        ollama_version=direct.api(args.api, 'version')['version'], generation=direct.OPTIONS,
        plan_sha256=hashlib.sha256(raw).hexdigest(), schemas={key: impl.SCHEMA for key, impl in MODES.items()},
        scripts={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in scripts},
    )
    protocol_path = args.out / 'protocol.json'
    if protocol_path.exists():
        if json.loads(protocol_path.read_bytes()) != protocol:
            raise SystemExit('Protocol changed. Restore the previous setup or select a new output directory.')
    else:
        direct.atomic_write(protocol_path, direct.json_text(protocol))

    records = args.out / 'records'
    records.mkdir(exist_ok=True)
    rows = {}
    for path in records.glob('*.json'):
        index = int(path.stem)
        if not 1 <= index <= len(jobs):
            raise ValueError(f'Unexpected checkpoint: {path}')
        model, case, mode, condition = jobs[index - 1]
        row = json.loads(path.read_bytes())
        if (row['model'], row['id'], row['mode'], row['condition'], row['gold']) != (
            model, case['id'], mode, condition, case['answer']
        ):
            raise ValueError(f'Checkpoint mismatch: {path}')
        rows[index] = row
    print(f'Resuming [{len(rows)}/{len(jobs)}]', flush=True)
    preflight_size = len(MODES) * len(CONDITIONS)
    model_size = len(plan['cases']) * preflight_size
    completed = Counter(row['model'] for row in rows.values())
    for index, job in enumerate(jobs, 1):
        model, case, mode, condition = job
        path = records / f'{index:04}.json'
        if index not in rows:
            row = run_job(args.api, job, plan['examples'])
            direct.atomic_write(path, direct.json_text(row))
            rows[index] = row
            completed[model] += 1
            print(f'[{len(rows)}/{len(jobs)}] {model} [{completed[model]}/{model_size}] '
                  f'{mode} {condition} {case["id"]} prediction={row["prediction"]} '
                  f'correct={row["correct"]} status={row["status"]} time={row["elapsed_seconds"]}s',
                  flush=True)
        model_index = (index - 1) % model_size + 1
        if model_index <= preflight_size and rows[index]['status'] != 'valid':
            raise SystemExit(f'Format preflight failed for {model}. Inspect {path}.')
        if model_index == preflight_size:
            print(f'Format preflight passed for all six conditions on {model}.', flush=True)

    ordered = [rows[i] for i in range(1, len(jobs) + 1)]
    direct.atomic_write(args.out / 'results.jsonl', ''.join(
        json.dumps(row, ensure_ascii=False) + '\n' for row in ordered))
    direct.atomic_write(args.out / 'summary.json', direct.json_text(summarize(ordered)))
    print(f'Done: {len(ordered)}/{len(jobs)}. Summary: {args.out / "summary.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--api', default='http://127.0.0.1:11435')
    parser.add_argument('--out', type=Path, default=Path('results/mathqa_qwen3_dev300_v1'))
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    plan = json.loads(raw)
    validate_plan(plan)
    jobs = make_jobs(plan['cases'])
    print(f'{len(MODELS)} models × {len(plan["cases"])} questions × '
          f'{len(MODES) * len(CONDITIONS)} conditions = {len(jobs)} requests', flush=True)
    if args.preview:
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
