"""Repeat the MathQA retrieval experiment on two fresh 300-question batches."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import experiment_mathqa_retrieval_top10 as top
from prepare_mathqa_mc_pilot import BUCKETS, normalize
from prepare_mathqa_retrieval_repeat600 import BATCHES

direct = top.direct
CONDITIONS = top.CONDITIONS
MODELS = top.MODELS


def validate_plan(plan, previous, previous_hash):
    if plan['previous_plan_sha256'] != previous_hash or (
        plan['source_sha256'], plan['examples']
    ) != (previous['source_sha256'], previous['examples']):
        raise ValueError('New plan does not match the original plan and examples.')
    cases = plan['cases']
    expected = {(name, bucket): 100 for name in BATCHES for bucket in BUCKETS}
    if Counter((row['cohort'], row['bucket']) for row in cases) != expected:
        raise ValueError('Expected two balanced 300-question batches.')
    combined = previous['cases'] + cases
    if any(len({key(row) for row in combined}) != 900 for key in (
        lambda row: row['id'], lambda row: normalize(row['question'])
    )):
        raise ValueError('Question IDs or normalized texts overlap across evaluation batches.')


def restore_pool_vectors(prior, candidates, pools):
    wanted = {pid for ids in pools.values() for pid in ids}
    picked, vectors = [], []
    for i in range(0, len(candidates), 16):
        batch = candidates[i:i+16]
        if not any(r['id'] in wanted for r in batch):
            continue
        path = prior / 'embeddings' / f'{i:05}.json'
        data = json.loads(path.read_bytes())
        expected = [r['id'] for r in batch]
        if data['ids'][:len(batch)] != expected or len(data['ids']) != len(data['vectors']):
            raise ValueError(f'Original embedding cache mismatch: {path}')
        for row, raw in zip(batch, data['vectors']):
            if row['id'] in wanted:
                vector = np.asarray(raw, dtype=np.float32)
                norm = np.linalg.norm(vector.reshape(1, -1), axis=1, keepdims=True)[0, 0]
                if vector.ndim != 1 or not np.isfinite(norm) or norm == 0:
                    raise ValueError(f'Invalid original embedding: {path}')
                picked.append(row)
                vectors.append(vector / norm)
    if {r['id'] for r in picked} != wanted:
        raise ValueError('Unable to recover original pool embeddings.')
    return picked, np.stack(vectors)


def make_summary(rows, calls):
    result = dict(models={}, answer_calls=calls, planned_condition_rows=19800,
                  completed_condition_rows=len(rows))
    for model in MODELS:
        result['models'][model] = {}
        for batch in (*BATCHES, 'all600'):
            portion = [row for row in rows if row['model'] == model and
                       (batch == 'all600' or row['cohort'] == batch)]
            groups = {c: [row for row in portion if row['condition'] == c] for c in CONDITIONS}
            result['models'][model][batch] = {
                'conditions': {c: dict(direct.counts(group), rerank_fallback=sum(
                    row['rerank_fallback'] for row in group)) for c, group in groups.items()},
                'paired_vs_zero': {c: direct.paired(portion, 'zero', c) for c in top.TOP10},
                'paired_vs_fixed': {c: direct.paired(portion, top.FIXED, c)
                                    for c in top.TOP10 if c != top.FIXED},
            }
    return result


def answer(args, cases, records, selection):
    directory = args.out / 'records'
    directory.mkdir(exist_ok=True)
    rows = []
    for model in MODELS:
        for i, case in enumerate(cases, 1):
            selected = selection['selections'][case['id']]
            cache = {}
            for condition in CONDITIONS:
                ids = selected['examples'].get(condition, [])
                key = tuple(ids)
                if key not in cache:
                    digest = hashlib.sha256(json.dumps([model, case['id'], ids]).encode()).hexdigest()
                    path = directory / f'{digest}.json'
                    if path.exists():
                        row = json.loads(path.read_bytes())
                        if (row['model'], row['id'], row['example_ids'], row['gold']) != (
                            model, case['id'], ids, case['answer']
                        ):
                            raise ValueError(f'Checkpoint mismatch: {path}')
                    else:
                        mode = 'fixed3_process' if ids else 'zero'
                        job = model, case, 'reasoning_then_answer', mode
                        row = top.previous.run_job(args.api, job, [records[pid] for pid in ids])
                        row['example_ids'] = ids
                        direct.atomic_write(path, direct.json_text(row))
                    cache[key] = row
                rows.append(dict(cache[key], condition=condition,
                                 rerank_fallback=condition in selected['rerank_fallback']))
            if i % 10 == 0:
                print(f'[{model} {i}/{len(cases)}] {case["cohort"]}', flush=True)
    direct.atomic_write(args.out / 'results.jsonl', ''.join(
        json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    summary = make_summary(rows, len(list(directory.glob('*.json'))))
    direct.atomic_write(args.out / 'summary.json', direct.json_text(summary))
    print(f'Done: {args.out / "summary.json"}', flush=True)


def run(args):
    previous = json.loads(args.previous_plan.read_bytes())
    top.previous.validate_plan(previous)
    plan = json.loads(args.plan.read_bytes())
    previous_hash = top.digest(args.previous_plan)
    validate_plan(plan, previous, previous_hash)
    prior_protocol = json.loads((args.prior / 'protocol.json').read_bytes())
    if (prior_protocol['plan_sha256'], prior_protocol['train_candidates_sha256'],
        prior_protocol['combinations']) != (
        previous_hash, top.digest(args.training), list(top.TOP10)
    ):
        raise ValueError('Original experiment directory does not match the data or methods.')
    models = {row['name']:row['digest'] for row in direct.api(args.api, 'tags')['models']}
    if any(models.get(m) != digest for m, digest in prior_protocol['models'].items()):
        raise ValueError('An Ollama model is missing or has a different digest.')
    version = direct.api(args.api, 'version')['version']
    if version != prior_protocol['ollama']:
        print(f'Ollama version changed: {prior_protocol["ollama"]} -> {version}', flush=True)
    prior_selections = args.prior / 'selections.json'
    pools = json.loads(prior_selections.read_bytes())['pools']
    if set(pools) != {'random_pool', 'stratified_pool', 'cluster_pool'} or any(
        len(set(ids)) != 300 for ids in pools.values()
    ):
        raise ValueError('Original candidate pools are incomplete.')
    top.freeze(args.out / 'protocol.json', dict(
        plan_sha256=top.digest(args.plan), prior_selections_sha256=top.digest(prior_selections),
        prior_protocol_sha256=top.digest(args.prior / 'protocol.json'), ollama=version, api=args.api,
        scripts={p.name:top.digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
    ))
    cases = plan['cases']
    candidates = json.loads(args.training.read_bytes())['candidates']
    blocked = {normalize(row['question']) for row in cases}
    candidate_ids = {pid for ids in pools.values() for pid in ids}
    records = {row['id']: row for row in candidates if row['id'] in candidate_ids}
    if any(normalize(row['question']) in blocked for row in records.values()):
        raise ValueError('New evaluation question overlaps an original candidate pool.')
    selection_path = args.out / 'selections.json'
    if selection_path.exists():
        selection = json.loads(selection_path.read_bytes())
    else:
        print('Reusing original pools and computing only new question embeddings.', flush=True)
        train_rows, train_vectors = restore_pool_vectors(args.prior, candidates, pools)
        query_vectors = top.embeddings(args.api, cases, args.out / 'embeddings')
        with threadpool_limits(limits=4):
            selection = top.select_examples(args, cases, train_rows, plan['examples'],
                                            pool_ids=pools, vectors=np.concatenate((train_vectors, query_vectors)))
    answer(args, cases, records, selection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--previous-plan', type=Path, default=Path('mathqa_qwen3_dev300_plan.json'))
    parser.add_argument('--training', type=Path, default=Path('mathqa_retrieval_training.json'))
    parser.add_argument('--prior', type=Path, default=top.OUTPUT)
    parser.add_argument('--out', type=Path, default=Path('results/mathqa_retrieval_repeat600_v1'))
    parser.add_argument('--api', default='http://127.0.0.1:11435')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another runner owns this experiment directory.')
        run(args)


if __name__ == '__main__':
    main()
