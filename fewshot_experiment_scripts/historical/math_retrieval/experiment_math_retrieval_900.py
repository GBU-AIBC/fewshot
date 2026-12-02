#!/usr/bin/env python3
"""Run the 43-condition retrieval matrix on the three existing MATH batches."""
import argparse
from collections import Counter
import csv
import fcntl
from pathlib import Path

import numpy as np

import experiment_math_retrieval_matrix as matrix

EXPECTED_MATRIX_SHA = '96c34bf692c2da39e7b362a98e15f92deae9efcfe09faf330dd6b8050b812ed9'
base = matrix.base
EXPECTED_LEVELS = {level: 60 for level in range(1, 6)}
COUNT_FIELDS = ('n', 'correct', 'unresolved', 'truncated', 'rerank_fallback', 'improved',
                'harmed', 'recall_improved', 'recall_harmed',
                'both_model_improved', 'both_model_harmed')


def load_inputs(args):
    pilot_protocol, pilot, data, reserved, vectors, index, fingerprint = base.pilot_files(args)
    paths = [args.reference, args.repeats / 'batch_1', args.repeats / 'batch_2']
    plans = [matrix.read(path / 'plan.json') for path in paths]
    first = plans[0]
    first_protocol = matrix.read(args.reference / 'protocol.json')
    if first['protocol_sha256'] != base.sha(base.js(first_protocol)):
        raise ValueError('Original 300-question plan/protocol mismatch')
    if first['cases'] != reserved:
        raise ValueError('The first batch differs from the original reserved questions')
    qpath = args.reference / 'vectors.npy'
    query_digest = base.filehash(qpath)
    if first['vectors_sha256'] != query_digest:
        raise ValueError('Original 300-question query vectors differ from the saved plan')
    spec = matrix.read(args.reference / 'vectors_spec.json')
    items = [[q['id'], q['question']] for q in first['cases']]
    if (spec['texts_sha256'] != base.sha(base.js(items))
            or spec['model_digest'] != pilot_protocol['models']['digests'][base.EMBED]):
        raise ValueError('Original query vector ordering or embedding model differs')
    query_vectors = np.load(qpath, allow_pickle=False)
    if (query_vectors.shape != (len(reserved), vectors.shape[1])
            or not np.isfinite(query_vectors).all()
            or not np.allclose(np.linalg.norm(query_vectors, axis=1), 1)):
        raise ValueError('Invalid original 300-question vector cache')

    records = pilot['records']
    candidates = {r['id']: r for r in data['candidates']}
    pools = {p: matrix.Pool(pilot['pools'][p], records, vectors, index) for p in matrix.POOLS}
    seen_ids = {i for p in pools.values() for i in p.ids}
    seen_hashes = {records[i]['question_hash'] for i in seen_ids}
    batch_inputs = []
    for number, plan in enumerate(plans, 1):
        if plan['pools'] != pilot['pools'] or plan['records'] != records:
            raise ValueError(f'Batch {number} differs from the original candidate pools')
        cases = plan['cases']
        if Counter(q['level'] for q in cases) != EXPECTED_LEVELS:
            raise ValueError(f'Unexpected difficulty distribution in batch {number}')
        query_matrix, query_index = (query_vectors, {q['id']: i for i, q in enumerate(cases)}) if number == 1 else (vectors, index)
        for q in cases:
            qid, question_hash = q['id'], q['question_hash']
            if qid in seen_ids or question_hash in seen_hashes:
                raise ValueError(f'Question appears in the example pools or another batch: {qid}')
            seen_ids.add(qid)
            seen_hashes.add(question_hash)
            if number > 1 and candidates.get(qid) != q:
                raise ValueError(f'Query differs from the embedding cache: {qid}')
            for name, pool in pools.items():
                similarity = pool.vectors @ query_matrix[query_index[qid]]
                top = sorted(range(len(pool.ids)), key=lambda i: (-similarity[i], pool.ids[i]))[:3]
                if sorted(pool.ids[i] for i in top) != plan['selections'][qid][name]:
                    raise ValueError(f'Historical vector Top-3 mismatch: {qid} {name}')
        batch_inputs.append((cases, query_matrix, query_index))
        print(f'Batch {number}/3 verified: {len(cases)} questions, 60 per level', flush=True)
    sources = dict(pilot=fingerprint, reference_protocol=base.filehash(args.reference / 'protocol.json'),
                   plans=[base.filehash(p / 'plan.json') for p in paths], query_vectors=query_digest)
    return pilot_protocol, records, pools, batch_inputs, sources


def run_batch(args, folder, cases, query_vectors, query_index, pools, records):
    folder.mkdir(exist_ok=True)
    plan_path = folder / 'plan.json'
    if plan_path.exists():
        plan = matrix.read(plan_path)
    else:
        try:
            plan = matrix.prepare(args, folder, cases, pools, records, query_vectors, query_index)
            base.freeze(plan_path, plan)
        finally:
            matrix.unload(args.api, matrix.RERANKER)
    results = {model: matrix.answer(args, folder, plan, model) for model in matrix.MODELS}
    matrix.summarize(folder, plan, results)
    base.save(folder / 'complete.json', {'comparison_sha256': base.filehash(folder / 'comparison.csv')})


def combine(out, folders):
    totals = {}
    for folder in folders:
        with (folder / 'comparison.csv').open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames
            for row in reader:
                key = tuple(row[k] for k in ('model', 'condition', 'difficulty'))
                if key not in totals:
                    totals[key] = dict(row)
                else:
                    for k in COUNT_FIELDS:
                        if row[k] != '':
                            totals[key][k] = str(int(totals[key][k]) + int(row[k]))
    expected = len(matrix.MODELS) * len(matrix.CONDITIONS) * 6
    if len(totals) != expected:
        raise ValueError('Combined report has missing conditions')
    for (_, _, difficulty), row in totals.items():
        if int(row['n']) != (900 if difficulty == 'overall' else 180):
            raise ValueError('Combined report has an unexpected number of questions')
        row['accuracy_percent'] = round(100 * int(row['correct']) / int(row['n']), 2)
    temp = out / 'comparison.csv.tmp'
    with temp.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(totals.values())
    temp.replace(out / 'comparison.csv')


def main():
    root = Path.home() / 'ai_fewshot'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=root / 'datasets/MATH_split')
    parser.add_argument('--pilot', type=Path, default=root / 'results/math_poolbuild_dev30_v1')
    parser.add_argument('--reference', type=Path, default=root / 'results/math_poolbuild_dev300_v1')
    parser.add_argument('--repeats', type=Path, default=root / 'results/math_poolbuild_repeats_v1')
    parser.add_argument('--out', type=Path, default=root / 'results/math_retrieval_matrix_900_v1')
    parser.add_argument('--api', default='http://127.0.0.1:11435')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preview', action='store_true')
    mode.add_argument('--run', action='store_true')
    args = parser.parse_args()
    for name in ('source', 'pilot', 'reference', 'repeats', 'out'):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    for p in (args.source, args.pilot, args.reference, args.repeats):
        if p == args.out or p in args.out.parents or args.out in p.parents:
            parser.error('Output must be separate from previous experiment directories')
    matrix_hash = base.filehash(matrix.__file__)
    if matrix_hash != EXPECTED_MATRIX_SHA:
        raise ValueError('Install the tested v2 of experiment_math_retrieval_matrix.py alongside this script')
    base.self_check()
    pilot, records, pools, batches, sources = load_inputs(args)
    print('900 questions x 43 conditions x 2 models = 77400 scored outcomes', flush=True)
    if args.preview:
        return
    available = {m['name']: m['digest'] for m in base.api(args.api, 'tags')['models']}
    if not set(matrix.MODELS) <= available.keys():
        raise ValueError(f'Missing answer models: {set(matrix.MODELS) - available.keys()}')
    if available[base.MODEL] != pilot['models']['digests'][base.MODEL]:
        raise ValueError('4B digest differs from the previous run')
    protocol = dict(script=base.filehash(__file__), matrix=matrix_hash, runner=base.filehash(base.__file__),
                    api=args.api, ollama=base.api(args.api, 'version'), runtime=base.runtime(),
                    models={m: available[m] for m in matrix.MODELS}, sources=sources,
                    generation=base.OPTIONS, conditions=list(matrix.CONDITIONS),
                    scoring_policy=base.POLICY)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit('Another run already owns this output directory') from error
        base.freeze(args.out / 'protocol.json', protocol)
        folders = []
        for number, (cases, vectors, index) in enumerate(batches, 1):
            folder = args.out / f'batch_{number}'
            marker = folder / 'complete.json'
            if marker.exists():
                if matrix.read(marker)['comparison_sha256'] != base.filehash(folder / 'comparison.csv'):
                    raise ValueError(f'Completed report changed for batch {number}')
                print(f'Batch {number}/3 already complete', flush=True)
            else:
                print(f'Batch {number}/3: rerank, then 4B and 1.5B', flush=True)
                run_batch(args, folder, cases, vectors, index, pools, records)
                print(f'Batch {number}/3 complete', flush=True)
            folders.append(folder)
        combine(args.out, folders)
    print(f'All 3 batches complete: {args.out / "comparison.csv"}', flush=True)


if __name__ == '__main__':
    main()
