"""Run the ten previously selected MATH combinations on MathQA dev300."""
import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

import experiment_math_retrieval_matrix as methods
import experiment_mathqa_qwen3_dev300 as previous
from prepare_mathqa_mc_pilot import normalize

base, direct, reasoning = methods.base, previous.direct, previous.reasoning
MODELS = previous.MODELS
FIXED = 'stratified_pool/fixed'
TOP10 = (
    'cluster_pool/bm25_mmr', 'cluster_pool/bm25_top3',
    'cluster_pool/vector_rerank', 'cluster_pool/vector_rerank_mmr',
    'random_pool/bm25_mmr', 'cluster_pool/bm25_rerank',
    FIXED, 'cluster_pool/bm25_rerank_mmr',
    'cluster_pool/rrf_rerank', 'cluster_pool/rrf_top3',
)
CONDITIONS = ('zero',) + TOP10
COHORTS = previous.COHORTS
POOL_SIZE = 300
OUTPUT = Path('results/mathqa_retrieval_top10_dev300_v1')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path, value):
    if path.exists():
        if json.loads(path.read_bytes()) != value:
            raise ValueError(f'Protocol mismatch: {path}')
    else:
        direct.atomic_write(path, direct.json_text(value))


def load_baseline(folder, plan_path, model_digests, version, cases):
    protocol = json.loads((folder / 'protocol.json').read_bytes())
    expected = dict(models={m: model_digests[m] for m in MODELS}, ollama_version=version,
                    generation=direct.OPTIONS, think=False, plan_sha256=digest(plan_path))
    if any(protocol.get(k) != v for k, v in expected.items()):
        raise ValueError('Previous run differs in model digests, Ollama version, options, or plan.')
    if protocol['schemas']['reasoning_then_answer'] != reasoning.SCHEMA:
        raise ValueError('Previous run did not use the matching answer schema.')
    for module in (direct, reasoning):
        path = Path(module.__file__)
        if protocol['scripts'].get(path.name) != digest(path):
            raise ValueError(f'Previous prompt/scorer script mismatch: {path.name}')
    baseline = {}
    with (folder / 'results.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['mode'] == 'reasoning_then_answer' and row['condition'] in ('zero', 'fixed3_process'):
                key = row['model'], row['id'], row['condition']
                if key in baseline:
                    raise ValueError(f'Duplicate baseline result: {key}')
                baseline[key] = row
    expected_keys = {(m, r['id'], c) for m in MODELS for r in cases for c in ('zero', 'fixed3_process')}
    if baseline.keys() != expected_keys:
        raise ValueError('Previous run lacks complete zero/fixed baselines.')
    for m in MODELS:
        for case in cases:
            for condition in ('zero', 'fixed3_process'):
                row = baseline[m, case['id'], condition]
                if (row['gold'], row['bucket'], row['cohort']) != (
                    case['answer'], case['bucket'], case['cohort']
                ):
                    raise ValueError(f'Baseline metadata differs for {case["id"]}.')
    return baseline


def embeddings(endpoint, rows, directory):
    directory.mkdir(exist_ok=True)
    batches = []
    for i in range(0, len(rows), 16):
        batch = rows[i:i + 16]
        path = directory / f'{i:05}.json'
        if path.exists():
            payload = json.loads(path.read_bytes())
        else:
            response = direct.api(endpoint, 'embed', dict(
                model=base.EMBED, input=[r['question'] for r in batch],
                truncate=False, options={'num_gpu': 0}, keep_alive='10m'))
            payload = {'ids': [r['id'] for r in batch], 'vectors': response['embeddings']}
            direct.atomic_write(path, json.dumps(payload, separators=(',', ':')))
        if payload['ids'] != [r['id'] for r in batch]:
            raise ValueError(f'Embedding batch IDs differ: {path}')
        matrix = np.asarray(payload['vectors'], dtype=np.float32)
        if matrix.ndim != 2 or len(matrix) != len(batch) or not np.isfinite(matrix).all():
            raise ValueError(f'Invalid embeddings: {path}')
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if (norms == 0).any():
            raise ValueError(f'Zero embedding: {path}')
        batches.append(matrix / norms)
        if i % 512 == 0 or i + len(batch) == len(rows):
            print(f'[embedding {i + len(batch)}/{len(rows)}]', flush=True)
    return np.concatenate(batches)


def build_pools(candidates, matrix, examples):
    random_rows = sorted(candidates, key=lambda r: base.rank(r, 'random-pool'))[:POOL_SIZE]
    fixed_ids = {r['id'] for r in examples}
    stratified = examples + base.balanced([r for r in candidates if r['id'] not in fixed_ids],
                                        POOL_SIZE - len(examples), lambda r: r['bucket'], 'stratified-pool')
    with threadpool_limits(limits=4):
        estimator = MiniBatchKMeans(n_clusters=POOL_SIZE, batch_size=1024, n_init=3,
                                     max_iter=100, random_state=base.SEED, reassignment_ratio=0.0)
        estimator.fit(matrix)
    picked = set()
    for center in estimator.cluster_centers_:
        distances = np.sum((matrix - center) ** 2, axis=1)
        selected = next(int(i) for i in np.argsort(distances, kind='stable') if int(i) not in picked)
        picked.add(selected)
    return dict(random_pool=[r['id'] for r in random_rows],
                stratified_pool=[r['id'] for r in stratified],
                cluster_pool=[candidates[i]['id'] for i in sorted(picked)])


def select_examples(args, cases, candidates, examples, pool_ids=None, vectors=None):
    path = args.out / 'selections.json'
    if path.exists():
        return json.loads(path.read_bytes())
    records = {r['id']: r for r in candidates}
    if vectors is None:
        vectors = embeddings(args.api, candidates + cases, args.out / 'embeddings')
    if pool_ids is None:
        pool_ids = build_pools(candidates, vectors[:len(candidates)], examples)
    index = {r['id']: i for i, r in enumerate(candidates)}
    pools = {name: methods.Pool(ids, records, vectors, index) for name, ids in pool_ids.items()}
    fixed = [r['id'] for r in examples]
    cache_dir = args.out / 'rerank'
    cache_dir.mkdir(exist_ok=True)
    selections = {}
    for i, (case, vector) in enumerate(zip(cases, vectors[len(candidates):]), 1):
        chosen = {FIXED: fixed}
        fallbacks = []
        for name in ('cluster_pool', 'random_pool'):
            pool = pools[name]
            ranked = pool.rankings(case['question'], vector)
            chosen[f'{name}/bm25_mmr'] = sorted(pool.mmr(ranked['bm25']))
            if name == 'random_pool':
                continue
            chosen['cluster_pool/bm25_top3'] = sorted(ranked['bm25'][:3])
            chosen['cluster_pool/rrf_top3'] = sorted(ranked['rrf'][:3])
            for recall in ('bm25', 'vector', 'rrf'):
                ranking = ranked[recall]
                shortlist = sorted(ranking)
                cache_path = cache_dir / (hashlib.sha256(json.dumps(
                    [case['id'], shortlist], separators=(',', ':')).encode()).hexdigest() + '.json')
                if cache_path.exists():
                    entry = json.loads(cache_path.read_bytes())
                else:
                    try:
                        head = methods.rerank(args.api, case['question'], shortlist, records)
                        entry = dict(head=head)
                    except methods.InvalidRanking as error:
                        entry = dict(head=None, error=str(error))
                    direct.atomic_write(cache_path, direct.json_text(entry))
                head = entry['head']
                method = f'cluster_pool/{recall}_rerank'
                extras = [method] + ([method + '_mmr'] if recall != 'rrf' else [])
                if head is None:
                    head = ranking[:methods.RERANK_HEAD]
                    fallbacks.extend(extras)
                chosen[method] = sorted(head[:3])
                if recall != 'rrf':
                    reordered = head + [pid for pid in ranking if pid not in head]
                    chosen[method + '_mmr'] = sorted(pool.mmr(reordered))
        if set(chosen) != set(TOP10) or any(len(set(ids)) != 3 for ids in chosen.values()):
            raise ValueError(f'Invalid selection for {case["id"]}')
        selections[case['id']] = dict(examples=chosen, rerank_fallback=fallbacks)
        if i % 10 == 0 or i == len(cases):
            print(f'[example selection {i}/{len(cases)}]', flush=True)
    frozen = dict(pools=pool_ids, selections=selections)
    direct.atomic_write(path, direct.json_text(frozen))
    return frozen


def score_models(args, plan, selection, records, baseline):
    case_rows = plan['cases']
    cache_dir = args.out / 'records'
    cache_dir.mkdir(exist_ok=True)
    rows = []
    new_calls = 0
    for model in MODELS:
        for i, case in enumerate(case_rows, 1):
            case_id = case['id']
            selected = selection['selections'][case_id]
            fixed_row = baseline[model, case_id, 'fixed3_process']
            fixed_ids = selected['examples'][FIXED]
            per_question = {tuple(fixed_ids): fixed_row}
            rows.append(dict(baseline[model, case_id, 'zero'], condition='zero',
                             example_ids=[], rerank_fallback=False))
            for condition in TOP10:
                ids = selected['examples'][condition]
                key = tuple(ids)
                if key not in per_question:
                    name = hashlib.sha256(json.dumps([model, case_id, ids]).encode()).hexdigest() + '.json'
                    path = cache_dir / name
                    if path.exists():
                        result = json.loads(path.read_bytes())
                        if (result['id'], result['model'], result['example_ids']) != (case_id, model, ids):
                            raise ValueError(f'Checkpoint mismatch: {path}')
                    else:
                        job = model, case, 'reasoning_then_answer', 'fixed3_process'
                        result = previous.run_job(args.api, job, [records[pid] for pid in ids])
                        result['example_ids'] = ids
                        direct.atomic_write(path, direct.json_text(result))
                        new_calls += 1
                    per_question[key] = result
                rows.append(dict(per_question[key], condition=condition, example_ids=ids,
                                 rerank_fallback=condition in selected['rerank_fallback']))
            if i % 10 == 0 or i == len(case_rows):
                print(f'[{model} {i}/{len(case_rows)}] new answer calls this run: {new_calls}', flush=True)
    direct.atomic_write(args.out / 'results.jsonl', ''.join(
        json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    summary = dict(models={}, reused_baseline_rows=1800, answer_calls=len(list(cache_dir.glob('*.json'))),
                   planned_condition_rows=len(MODELS) * len(case_rows) * len(CONDITIONS))
    for model in MODELS:
        summary['models'][model] = {}
        for cohort in COHORTS:
            subset = [r for r in rows if r['model'] == model and
                      (cohort == 'all300' or r['cohort'] == cohort)]
            conditions = {c: [r for r in subset if r['condition'] == c] for c in CONDITIONS}
            summary['models'][model][cohort] = {
                'conditions': {
                    c: dict(direct.counts(group), rerank_fallback=sum(r['rerank_fallback'] for r in group))
                    for c, group in conditions.items()
                },
                'paired_vs_zero': {c: direct.paired(subset, 'zero', c) for c in TOP10},
                'paired_vs_fixed': {c: direct.paired(subset, FIXED, c) for c in TOP10 if c != FIXED},
            }
    direct.atomic_write(args.out / 'summary.json', direct.json_text(summary))
    print(f'Done: {args.out / "summary.json"}', flush=True)


def run(args):
    plan = json.loads(args.plan.read_bytes())
    previous.validate_plan(plan)
    training = json.loads(args.training.read_bytes())
    if (training['train_sha256'], training['dev_sha256']) != (
        plan['source_sha256']['train.json'], plan['source_sha256']['dev.json']
    ):
        raise ValueError('Training candidate file differs from source plan.')
    candidates = training['candidates']
    records = {r['id']:r for r in candidates}
    examples = plan['examples']
    blocked = {normalize(r['question']) for r in plan['cases']}
    if any(not r['id'].startswith('train:') or normalize(r['question']) in blocked for r in candidates):
        raise ValueError('Training examples overlap with evaluation questions.')
    if len(records) != len(candidates) or any(
            records.get(r['id']) != {k:r[k] for k in ('id','question','options','answer','rationale','bucket')}
            for r in examples):
        raise ValueError('Training candidate IDs or original fixed examples do not match.')
    if Counter(r['bucket'] for r in examples) != dict.fromkeys(previous.BUCKETS, 1):
        raise ValueError('Fixed examples must cover all three operation-count buckets.')
    tags = {r['name']:r['digest'] for r in direct.api(args.api, 'tags')['models']}
    needed = (*MODELS, base.EMBED, methods.RERANKER)
    if missing := [name for name in needed if name not in tags]:
        raise SystemExit('Missing Ollama models: ' + ', '.join(missing))
    version = direct.api(args.api, 'version')['version']
    baselines = load_baseline(args.baseline, args.plan, tags, version, plan['cases'])
    scripts = [Path(__file__), *(Path(m.__file__) for m in (direct, reasoning, previous, methods, base))]
    freeze(args.out / 'protocol.json', dict(
        plan_sha256=digest(args.plan), train_candidates_sha256=digest(args.training),
        baseline_sha256=digest(args.baseline / 'results.jsonl'), api=args.api, ollama=version,
        models={m:tags[m] for m in needed}, combinations=list(TOP10),
        script_sha256={p.name:digest(p) for p in scripts},
        numpy=np.__version__, sklearn=__import__('sklearn').__version__,
    ))
    with threadpool_limits(limits=4):
        selection = select_examples(args, plan['cases'], candidates, examples)
    score_models(args, plan, selection, records, baselines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--training', required=True, type=Path)
    parser.add_argument('--baseline', type=Path, default=Path('results/mathqa_qwen3_dev300_v1'))
    parser.add_argument('--out', type=Path, default=OUTPUT)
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
