#!/usr/bin/env python3
"""MATH expanded experiment: random/stratified/cluster pools,300 each;vector3-shot +zero,300 reserved train-held-out questions.
Modes: --preview (offline/read-only), --prepare (embeddings only), --run (1200 answer calls).
Original files, official test targets and SQLite are never modified/used as demonstrations.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import platform
import random
import re
import statistics
import sys
import time
import urllib.request

SEED = 2026111901
MODEL = 'qwen3:4b-instruct'
EMBED = 'bge-m3:latest'
CONDITIONS = ['zero', 'random_pool', 'stratified_pool', 'cluster_pool']
OPTIONS = dict(temperature=0, seed=42, num_ctx=16384, num_predict=2048)
SUBJECTS = ['algebra', 'counting_and_probability', 'geometry', 'intermediate_algebra',
            'number_theory', 'prealgebra', 'precalculus']
INSTRUCTION = ('Solve the math problem. Give a brief calculation or justification. '
    'End with exactly one final line in this format: #### \\boxed{answer}. '
    'Put the complete mathematical answer inside the box. Do not generate another problem. '
    'Demonstrations contain reference solutions. Solve only the last user problem.')
POLICY = ('Frozen prospective scoring v1 for reserved300, applied identically to every condition: accept only a complete final '
          'boxed expression, optionally introduced by #### and wrapped in $$, $ or display brackets. '
          'No answer inferred from prose. Ignore explicit Markdown headings Final Answer, Case N, '
          'Step N and ordinal entry headings. Other #### payloads must parse and agree with the final '
          'answer. Truncated responses unresolved. Original strict compliance retained separately. '
          'Original pilot unchanged; this scoring policy frozen before new calls.')


def js(x):
    return json.dumps(x, ensure_ascii=True, sort_keys=True, separators=(',', ':'))


def sha(x):
    return hashlib.sha256(x.encode()).hexdigest()


def filehash(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def norm(x):
    return re.sub(r'\s+', '', x)


def save(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=True, indent=2, sort_keys=True))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def freeze(path, obj):
    if path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError('Frozen file differs; keep original run: ' + str(path))
    else:
        save(path, obj)


def boxes(text):
    out = []
    for m in re.finditer(r'\\boxed\s*\{', text):
        depth = 1
        for i in range(m.end(), len(text)):
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
                if depth == 0:
                    out.append((m.start(), i + 1, text[m.end():i].strip()))
                    break
    return out


def rank(r, salt):
    return sha(str(SEED) + '|' + salt + '|' + r['id'])


def balanced(records, n, key, salt):
    groups = defaultdict(list)
    for r in records:
        groups[key(r)].append(r)
    for g in groups:
        groups[g].sort(key=lambda r: (rank(r, salt), r['id']))
    order = sorted(groups)
    rng = random.Random(SEED)
    rng.shuffle(order)
    picked = []
    for i in itertools.count():
        progress = False
        for g in order:
            if i < len(groups[g]):
                picked.append(groups[g][i])
                progress = True
                if len(picked) == n:
                    return picked
        if not progress:
            raise ValueError('Insufficient records for balanced sample')


def sources(root):
    files = []
    for subject in SUBJECTS:
        for split in ('train', 'test'):
            found = sorted((root / subject).glob(split + '-*.parquet'))
            if len(found) != 1:
                raise ValueError('Expected one Parquet: ' + subject + '/' + split)
            p = found[0]
            files.append(dict(path=str(p.relative_to(root)), sha256=filehash(p)))
    return files


def dataset(root):
    import pyarrow.parquet as pq
    test_hashes = set()
    total = Counter()
    raw_train = []
    for subject in SUBJECTS:
        for split in ('test', 'train'):
            path = next((root / subject).glob(split + '-*.parquet'))
            # Test is read only for exact question overlap, never solution/answer.
            columns = ['problem'] if split == 'test' else ['problem', 'solution', 'level', 'type']
            rows = pq.read_table(path, columns=columns).to_pylist()
            total[split] += len(rows)
            for i, r in enumerate(rows):
                if split == 'test':
                    test_hashes.add(sha(norm(r['problem'])))
                else:
                    raw_train.append(dict(r, id='train/' + subject + '/' + str(i), subject=subject, source_row=i))
    if dict(total) != {'test': 5000, 'train': 7500}:
        raise ValueError('Unexpected MATH totals: ' + js(total))
    excluded = Counter()
    eligible = []
    seen = set()
    for r in raw_train:
        q = r['problem'].strip()
        sol = r['solution'].strip()
        h = sha(norm(q))
        if r['level'] not in ['Level ' + str(i) for i in range(1, 6)]:
            excluded['unknown_level'] += 1
            continue
        if h in test_hashes or h in seen:
            excluded['test_overlap_or_train_duplicate'] += 1
            continue
        if re.search(r'\[asy\]|\\includegraphics|\b(diagram|figure|pictured|shown below)\b', q, re.I):
            excluded['possible_visual_input'] += 1
            continue
        bs = boxes(sol)
        if not bs or not bs[-1][2]:
            excluded['missing_final_box'] += 1
            continue
        # The same limits apply to all pools and dev. No target-type restriction.
        if len(q.encode()) > 2000 or len((q + sol).encode()) > 3500:
            excluded['length'] += 1
            continue
        if not expression(bs[-1][2]):
            excluded['unsupported_reference_expression'] += 1
            continue
        seen.add(h)
        eligible.append(dict(id=r['id'], subject=r['subject'], source_row=r['source_row'],
            question=q, solution=sol, answer=bs[-1][2], source_box_count=len(bs),
            level=int(r['level'][-1]), question_hash=h))
    eligible.sort(key=lambda r: r['id'])
    # Reserve pilot and future300 before any pool building, and never use their targets for selection.
    heldout = balanced(eligible, 330, lambda r: r['level'], 'dev330')
    pilot = []
    for level in range(1, 6):
        at_level = [r for r in heldout if r['level'] == level]
        pilot += balanced(at_level, 6, lambda r: r['subject'], 'pilot30')
    pilot.sort(key=lambda r: rank(r, 'pilot-order'))
    held_ids = {r['id'] for r in heldout}
    candidates = [r for r in eligible if r['id'] not in held_ids]
    if len(candidates) < 300:
        raise ValueError('Fewer than300 eligible training candidates')
    return dict(source_counts=dict(total), exclusions=dict(excluded), eligible=len(eligible),
        candidates=candidates, cases=pilot,
        future_dev300_ids=[r['id'] for r in heldout if r['id'] not in {x['id'] for x in pilot}],
        scope='Filtered English MATH train-held-out pilot30,6 per Level1-5,not full MATH;official test reserved. Future300 IDs reserved,not run. Pools automatic UNREVIEWED. No numeric-only restriction.')


def api(base, endpoint, data=None):
    request = urllib.request.Request(base.rstrip('/') + '/api/' + endpoint,
        data=None if data is None else js(data).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=900) as f:
        return json.load(f)


def runtime():
    packages = ['numpy', 'scikit-learn', 'pyarrow', 'math-verify', 'sympy', 'latex2sympy2-extended', 'antlr4-python3-runtime']
    return dict(python=platform.python_version(), packages={k: importlib.metadata.version(k) for k in packages})


def model_info(base):
    tags = {m['name']: m['digest'] for m in api(base, 'tags')['models']}
    if MODEL not in tags or EMBED not in tags:
        raise ValueError('Need installed models: ' + MODEL + ', ' + EMBED)
    return dict(ollama=api(base, 'version'), digests={m: tags[m] for m in (MODEL, EMBED)})


def embeddings(base, records, out, meta):
    import numpy as np
    path = out / 'vectors.npy'
    spec = dict(model=EMBED, texts_sha256=sha(js([[r['id'], r['question']] for r in records])),
        model_digest=meta['models']['digests'][EMBED], field='question only', truncate=False,
        options={'num_gpu': 0}, dtype='float32', l2_normalized=True)
    freeze(out / 'vectors_spec.json', spec)
    if path.exists():
        arrays = np.load(path, allow_pickle=False)
    else:
        progress_path = out / 'embedding_progress.jsonl'
        cache = {}
        expected = {r['id']: r['question'] for r in records}
        if progress_path.exists():
            for lineno, line in enumerate(progress_path.read_text().split('\n'), 1):
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError('Incomplete embedding cache line%d; preserve file' % lineno) from exc
                if row['id'] not in expected or row['text_sha256'] != sha(expected[row['id']]) or row['id'] in cache:
                    raise ValueError('Embedding cache mismatch')
                cache[row['id']] = row['vector']
        missing = [r for r in records if r['id'] not in cache]
        for start in range(0, len(missing), 16):
            batch = missing[start:start + 16]
            response = api(base, 'embed', dict(model=EMBED, input=[r['question'] for r in batch],
                truncate=False, options={'num_gpu': 0}, keep_alive='10m'))
            vecs = response.get('embeddings', [])
            if len(vecs) != len(batch):
                raise ValueError('Embedding response count mismatch')
            for r, vector in zip(batch, vecs):
                a = np.asarray(vector, dtype=np.float32)
                if a.ndim != 1 or not np.isfinite(a).all() or np.linalg.norm(a) <= 0:
                    raise ValueError('Invalid vector')
                append(progress_path, dict(id=r['id'], text_sha256=sha(r['question']), vector=vector))
                cache[r['id']] = vector
            print('[embedding %d/%d]' % (len(cache), len(records)), flush=True)
        arrays = np.asarray([cache[r['id']] for r in records], dtype=np.float32)
        arrays /= np.linalg.norm(arrays, axis=1, keepdims=True)
        tmp = out / 'vectors.tmp'
        with tmp.open('wb') as f:
            np.save(f, arrays, allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    if arrays.ndim != 2 or len(arrays) != len(records) or not np.isfinite(arrays).all():
        raise ValueError('Embedding matrix invalid')
    if not np.allclose(np.linalg.norm(arrays, axis=1), 1, atol=1e-4):
        raise ValueError('Embedding normalization mismatch')
    return arrays


@lru_cache(maxsize=4096)
def expression(answer):
    from math_verify import parse
    return parse(r'\boxed{' + answer + '}', fallback_mode='no_fallback')


def equivalent(gold, pred):
    from math_verify import verify
    return bool(expression(gold) and expression(pred) and verify(expression(gold), expression(pred)))


def unwrap(text):
    b = boxes(text)
    return b[0][2] if len(b) == 1 and b[0][:2] == (0, len(text)) else text

def diagnostic_score(text, gold, done_reason='stop'):
    def bad(reason):
        return dict(correct=False, prediction=None, unresolved_reason=reason)
    if done_reason == 'length':
        return bad('output limit reached')
    text = text.strip()
    # The final expression must occupy a complete terminal block. A box within prose is rejected.
    last = boxes(text)
    if not last:
        return bad('no complete terminal box')
    start, end, answer = last[-1]
    line_start = text.rfind('\n', 0, start) + 1
    prefix, suffix = text[line_start:start].strip(), text[end:].strip()
    if prefix == '####':
        prefix = ''
    elif prefix.startswith('#### '):
        prefix = prefix[5:].strip()
    pairs = {'': '', '$': '$', '$$': '$$', r'\[': r'\]'}
    # Display wrappers may sit on their own preceding line.
    if not prefix and suffix in ('$$', r'\]'):
        before = text[:line_start].rstrip().splitlines()
        if before and before[-1].strip() in ('$$', r'\['):
            prefix = before[-1].strip()
    if prefix not in pairs or pairs[prefix] != suffix:
        return bad('no standalone terminal box')
    if not expression(answer):
        return bad('unparseable final expression')
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith('#### '):
            continue
        payload = line[5:].strip()
        if re.fullmatch(r'(?:Final Answer\s*:|(?:Case|Step)\s+\d+\s*:.*|(?:First|Second|Third|Fourth) entry\s*\([^\n]*\)\s*:)', payload, re.I):
            continue
        # Terminal multiline boxes are checked as one block above.
        if payload.startswith(r'\boxed{') and not boxes(payload):
            continue
        value = unwrap(payload)
        if not expression(value):
            return bad('unparseable answer marker')
        if not equivalent(answer, value):
            return bad('conflicting answer markers')
    return dict(correct=equivalent(gold, answer), prediction=answer, unresolved_reason=None)

def self_check():
    assert diagnostic_score('#### Case 1: First digit is 3\n#### Final Answer:\n#### \\boxed{60}', '60')['correct']
    assert diagnostic_score('Work\n$$\n\\boxed{2\\sqrt{17}}\n$$', r'2\sqrt{17}')['correct']
    assert not diagnostic_score('We get \\boxed{2}.', '2')['correct']
    assert not diagnostic_score('#### \\boxed{1}\n#### \\boxed{2}', '2')['correct']
    assert not diagnostic_score('#### \\boxed{2}', '2', 'length')['correct']
    assert not diagnostic_score('No final answer.', '2')['correct']

def score(output, gold, done_reason='stop'):
    result = diagnostic_score(output, gold, done_reason)
    lines = [x.strip() for x in output.splitlines() if x.strip()]
    markers = [x[5:].strip() for x in lines if x.startswith('#### ')]
    strict = False
    if lines and len(markers) == 1 and lines[-1].startswith('#### '):
        payload = lines[-1][5:].strip()
        bs = boxes(payload)
        strict = len(bs) == 1 and bs[0][:2] == (0, len(payload))
    return dict(result, strict_format=strict)


def distribution(pool):
    return dict(n=len(pool), levels=dict(Counter(str(r['level']) for r in pool)),
        subjects=dict(Counter(r['subject'] for r in pool)),
        subject_level=dict(Counter(r['subject'] + '/L' + str(r['level']) for r in pool)))


def build_plan(data, matrix):
    import numpy as np
    from sklearn.cluster import MiniBatchKMeans
    from threadpoolctl import threadpool_limits
    candidates = data['candidates']
    n = len(candidates)
    random_pool = sorted(candidates, key=lambda r: rank(r, 'random-pool'))[:300]
    stratified_pool = balanced(candidates, 300, lambda r: (r['subject'], r['level']), 'stratified-pool')
    print('Building300 cluster representatives from%d candidates...' % n, flush=True)
    with threadpool_limits(limits=4):
        estimator = MiniBatchKMeans(n_clusters=300, batch_size=1024, n_init=3,
            max_iter=100, random_state=SEED, reassignment_ratio=0.0)
        estimator.fit(matrix[:n])
    used = set()
    # Nearest unused point to each center, deterministic center order and ID tie break.
    x = matrix[:n]
    for center in estimator.cluster_centers_:
        distance = np.sum((x - center) ** 2, axis=1)
        for j in np.argsort(distance, kind='stable'):
            if int(j) not in used:
                used.add(int(j))
                break
    cluster_pool = [candidates[j] for j in sorted(used)]
    pools = dict(random_pool=random_pool, stratified_pool=stratified_pool, cluster_pool=cluster_pool)
    index = {r['id']: i for i, r in enumerate(candidates)}
    selections = {}
    for qi, q in enumerate(data['cases']):
        selections[q['id']] = {}
        for name, pool in pools.items():
            ids = sorted(r['id'] for r in pool)
            similarity = matrix[[index[i] for i in ids]] @ matrix[n + qi]
            top = sorted(range(len(ids)), key=lambda j: (-float(similarity[j]), ids[j]))[:3]
            selections[q['id']][name] = sorted(ids[j] for j in top)
    union = {r['id']: r for pool in pools.values() for r in pool}
    for i, r in enumerate(list(union.values()) + data['cases'], 1):
        if not expression(r['answer']):
            raise ValueError('Reference answer unparseable; inspect before changing experiment: ' + r['id'])
        if i % 100 == 0:
            print('[reference parse %d/%d]' % (i, len(union) + 30), flush=True)
    pairs = {}
    for a, b in itertools.combinations(pools, 2):
        pairs[a + '->' + b] = len({r['id'] for r in pools[a]} & {r['id'] for r in pools[b]})
    return dict(scope=data['scope'], pools={k: sorted(r['id'] for r in v) for k, v in pools.items()},
        pool_stats={k: distribution(v) for k, v in pools.items()}, pool_overlap=pairs,
        cases=data['cases'], future_dev300_ids=data['future_dev300_ids'], records=union,
        selections=selections, cluster_method='MiniBatchKMeans normalized question vectors,300centers,nearest unused point per center',
        display_order='selected IDs ascending; no gold/solution/type/level in query retrieval', pool_size=300, shots=3)


def messages(plan, q, condition):
    ms = [dict(role='system', content=INSTRUCTION)]
    ids = [] if condition == 'zero' else plan['selections'][q['id']][condition]
    for pid in ids:
        r = plan['records'][pid]
        ms += [dict(role='user', content=r['question']),
               dict(role='assistant', content=r['solution'] + '\n#### \\boxed{' + r['answer'] + '}')]
    ms.append(dict(role='user', content=q['question']))
    if sum(len(m['content'].encode()) for m in ms) > 14000:
        raise ValueError('Conservative input length exceeded: ' + q['id'])
    return ms, ids


def append(path, row):
    with path.open('a', encoding='utf-8') as f:
        f.write(js(row) + '\n')
        f.flush()
        os.fsync(f.fileno())


def summary(rows, plan):
    result = dict(scope=plan['scope'], model=MODEL, conditions={}, paired={}, scoring_policy=POLICY,
        limitations=['One pool seed,reserved300,60 per level;development experiment,not final test.',
            'All pools unreviewed and share filters. Symbolic parser success does not establish gold completeness.',
            'All300perpool;shot3;question-only vector retrieval. Explanation/token lengths may differ.',
            'No hypothesis that hardest or most diverse pool must be best. Grade rules frozen before model calls.'])
    for c in CONDITIONS:
        good = [rows[(c, q['id'])] for q in plan['cases'] if rows.get((c, q['id']), {}).get('successful')]
        by_level = {}
        for level in range(1, 6):
            rr = [r for r in good if r['level'] == level]
            by_level[str(level)] = dict(successful=len(rr), correct=sum(r['correct'] for r in rr))
        result['conditions'][c] = dict(planned=len(plan['cases']), successful=len(good), pending_or_failed=len(plan['cases'])-len(good),
            correct=sum(r['correct'] for r in good), accuracy=sum(r['correct'] for r in good)/len(good) if good else None,
            unresolved_answers=sum(r['prediction'] is None for r in good),
            format_errors=sum(not r['strict_format'] for r in good),
            output_limit_reached=sum(r['response'].get('done_reason') == 'length' for r in good),
            elapsed_seconds=sum(r['elapsed_seconds'] for r in good), by_level=by_level,
            median_prompt_tokens=statistics.median(r['response'].get('prompt_eval_count', 0) for r in good) if good else None,
            median_output_tokens=statistics.median(r['response'].get('eval_count', 0) for r in good) if good else None,
            median_input_bytes=statistics.median(r['input_bytes'] for r in good) if good else None)
    for a, b in itertools.combinations(CONDITIONS, 2):
        diffs = []
        for q in plan['cases']:
            x, y = rows.get((a, q['id'])), rows.get((b, q['id']))
            if x and y and x['successful'] and y['successful']:
                diffs.append(int(y['correct'])-int(x['correct']))
        result['paired'][a + '->' + b] = dict(n=len(diffs), improved=diffs.count(1), harmed=diffs.count(-1))
    return result


def run(args, plan, protocol):
    plan_sha = sha(js(plan))
    path = args.out / 'results.jsonl'
    expected = {(c, q['id']): (q, *messages(plan, q, c)) for q in plan['cases'] for c in CONDITIONS}
    rows = {}
    if path.exists():
        for i, line in enumerate(path.read_text().split('\n'), 1):
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError('Malformed results line%d; preserve file, do not discard' % i) from exc
            key = (r['condition'], r['id'])
            if key not in expected or r['plan_sha256'] != plan_sha or r['protocol_sha256'] != sha(js(protocol)):
                raise ValueError('Result plan/protocol mismatch')
            q, ms, ids = expected[key]
            if r['messages'] != ms or r['selected_ids'] != ids or r['gold'] != q['answer']:
                raise ValueError('Result inputs changed')
            if rows.get(key, {}).get('successful'):
                raise ValueError('Duplicate success')
            if r['successful'] and any(r[k] != v for k, v in score(r['response']['message']['content'], q['answer'], r['response'].get('done_reason')).items()):
                raise ValueError('Stored scoring changed')
            rows[key] = r
    print('Resume: %d/1200 successful' % sum(r['successful'] for r in rows.values()), flush=True)
    api(args.api, 'generate', dict(model=EMBED, keep_alive=0))
    failures = 0
    try:
        for i, q in enumerate(plan['cases']):
            order = CONDITIONS[i % 4:] + CONDITIONS[:i % 4]
            for c in order:
                if rows.get((c, q['id']), {}).get('successful'):
                    continue
                _, ms, ids = expected[c, q['id']]
                r = dict(id=q['id'], condition=c, model=MODEL, model_digest=protocol['models']['digests'][MODEL],
                    level=q['level'], gold=q['answer'], messages=ms, selected_ids=ids,
                    plan_sha256=plan_sha, protocol_sha256=sha(js(protocol)),
                    input_bytes=sum(len(x['content'].encode()) for x in ms))
                start = time.monotonic()
                res = None
                try:
                    res = api(args.api, 'chat', dict(model=MODEL, messages=ms, options=OPTIONS,
                        stream=False, keep_alive='10m'))
                    if res.get('done') is not True or not isinstance(res.get('message', {}).get('content'), str):
                        raise ValueError('Incomplete chat response')
                    # Preserve response before scoring; scoring errors are not transport failures.
                    r.update(successful=True, response=res, **score(res['message']['content'], q['answer'], res.get('done_reason')))
                    failures = 0
                except Exception as exc:
                    r.update(successful=False, error=str(exc))
                    if res is not None:
                        r['response'] = res
                    failures += 1
                r['elapsed_seconds'] = round(time.monotonic() - start, 3)
                append(path, r)
                rows[c, q['id']] = r
                done = sum(x['successful'] for x in rows.values())
                cd = sum(x['successful'] for (cc, _), x in rows.items() if cc == c)
                print('[%d/1200] %s [%d/300] correct=%s time=%.3fs%s' %
                    (done, c, cd, r.get('correct'), r['elapsed_seconds'], ' ERROR=' + r['error'] if not r['successful'] else ''), flush=True)
                if failures >= 3:
                    raise RuntimeError('Three consecutive failures; saved. Resolve problem and rerun same command.')
                if r['successful'] and res.get('prompt_eval_count', 0) >= 14000:
                    raise RuntimeError('Context near limit. Saved response; inspect before continuing.')
    except KeyboardInterrupt:
        print('Interrupted; completed requests saved. Rerun same --run command.', flush=True)
    finally:
        report = summary(rows, plan)
        save(args.out / 'summary.json', report)
        print('Summary: ' + js(report), flush=True)
        try:
            api(args.api, 'generate', dict(model=MODEL, keep_alive=0))
        except Exception:
            pass


def pilot_files(args):
    import numpy as np
    if args.pilot == args.out:
        raise ValueError('New output directory must differ from pilot')
    old_protocol = json.loads((args.pilot/'protocol.json').read_text())
    old_plan = json.loads((args.pilot/'plan.json').read_text())
    data = json.loads((args.pilot/'prepared_source.json').read_text())
    if old_plan.get('protocol_sha256') != sha(js(old_protocol)):
        raise ValueError('Pilot plan/protocol mismatch')
    if sources(args.source) != old_protocol['sources']:
        raise ValueError('Dataset differs from frozen pilot')
    if filehash(args.pilot/'vectors.npy') != old_plan['vectors_sha256']:
        raise ValueError('Pilot vector cache differs')
    if old_protocol['options'] != OPTIONS or old_protocol['instruction'] != INSTRUCTION:
        raise ValueError('Pilot prompt/generation settings differ')
    candidates = data['candidates']
    spec = json.loads((args.pilot/'vectors_spec.json').read_text())
    if spec['texts_sha256'] != sha(js([[r['id'],r['question']] for r in candidates+data['cases']])) or spec['model_digest'] != old_protocol['models']['digests'][EMBED]:
        raise ValueError('Pilot vector texts/model differ')
    original_records = {r['id']:r for r in candidates}
    if any(original_records.get(pid) != r for pid,r in old_plan['records'].items()):
        raise ValueError('Pilot demonstration records differ from source cache')
    index = {r['id']:i for i,r in enumerate(candidates)}
    future = old_plan['future_dev300_ids']
    if len(set(future)) != 300 or future != data['future_dev300_ids']:
        raise ValueError('Expected original reserved300 IDs')
    if set(future) & (set(index) | {r['id'] for r in old_plan['cases']}):
        raise ValueError('Reserved questions overlap candidates/pilot')
    import pyarrow.parquet as pq
    cases = []
    tables = {}
    for pid in future:
        split, subject, row = pid.split('/')
        if split != 'train' or subject not in SUBJECTS:
            raise ValueError('Only original train-held-out IDs permitted')
        if subject not in tables:
            tables[subject] = pq.read_table(next((args.source/subject).glob('train-*.parquet'))).to_pylist()
        r = tables[subject][int(row)]
        bs = boxes(r['solution'])
        if not bs or not expression(bs[-1][2]):
            raise ValueError('Reserved target unavailable: '+pid)
        cases.append(dict(id=pid, subject=subject, source_row=int(row), question=r['problem'].strip(),
            solution=r['solution'].strip(), answer=bs[-1][2], source_box_count=len(bs),
            level=int(r['level'][-1]), question_hash=sha(norm(r['problem'].strip()))))
    if Counter(r['level'] for r in cases) != Counter({i:60 for i in range(1,6)}):
        raise ValueError('Reserved level distribution differs')
    if {r['question_hash'] for r in cases} & {r['question_hash'] for r in candidates+old_plan['cases']}:
        raise ValueError('Question overlap')
    for ids in old_plan['pools'].values():
        if len(set(ids)) != 300 or not set(ids) <= set(index):
            raise ValueError('Invalid original pool')
    matrix = np.load(args.pilot/'vectors.npy', allow_pickle=False)
    if len(matrix) != len(candidates)+30 or not np.isfinite(matrix).all():
        raise ValueError('Pilot matrix shape/values invalid')
    if not np.allclose(np.linalg.norm(matrix,axis=1),1):
        raise ValueError('Pilot vectors not normalized')
    fingerprint = {name:filehash(args.pilot/name) for name in
        ('protocol.json','plan.json','prepared_source.json','vectors.npy','vectors_spec.json')}
    return old_protocol,old_plan,data,cases,matrix,index,fingerprint


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=Path.home()/'ai_fewshot/datasets/MATH_split')
    ap.add_argument('--pilot',type=Path,default=Path.home()/'ai_fewshot/results/math_poolbuild_dev30_v1')
    ap.add_argument('--out',type=Path,default=Path.home()/'ai_fewshot/results/math_poolbuild_dev300_v1')
    ap.add_argument('--api',default='http://127.0.0.1:11435')
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preview',action='store_true')
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--run',action='store_true')
    args=ap.parse_args()
    for key in ('source','pilot','out'):
        setattr(args,key,getattr(args,key).expanduser().resolve())
    self_check()
    old_protocol,old_plan,data,cases,matrix,index,fingerprint=pilot_files(args)
    print('300 reserved new questions;60/level;4B x4 conditions=1200 requests.',flush=True)
    print('Same original three300 pools;vector retrieval3shots;original solutions in demonstrations.',flush=True)
    if args.preview:
        print('Offline preview passed. No API calls, writes or database changes.')
        return
    args.out.mkdir(parents=True,exist_ok=True)
    lock=args.out/'run.lock'
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError as exc:
        raise ValueError('Runner active or stale lock; verify old runner stopped first') from exc
    with os.fdopen(fd,'w') as f:
        f.write(js(dict(pid=os.getpid(),host=platform.node())))
    try:
        models=model_info(args.api)
        if models != old_protocol['models']:
            raise ValueError('Model digests/Ollama version differ from pilot')
        versions=runtime()
        if versions != old_protocol['runtime']:
            raise ValueError('Runtime differs from pilot; do not mix environments')
        protocol=dict(script_sha256=filehash(__file__),sources=old_protocol['sources'],runtime=versions,
            api=args.api,models=models,model=MODEL,embedding=EMBED,options=OPTIONS,instruction=INSTRUCTION,
            scoring_policy=POLICY,seed=SEED,pool_size=300,shots=3,pilot_files=fingerprint,
            embedding_device='CPU num_gpu0',scope='Reserved300 train-held-out development;test reserved')
        freeze(args.out/'protocol.json',protocol)
        plan_path=args.out/'plan.json'
        if args.run:
            plan=json.loads(plan_path.read_text())
            if plan.pop('protocol_sha256',None) != sha(js(protocol)):
                raise ValueError('Frozen plan/protocol differs')
            if plan['vectors_sha256'] != filehash(args.out/'vectors.npy'):
                raise ValueError('New query vectors changed')
            if plan['cases'] != cases or plan['pools'] != old_plan['pools']:
                raise ValueError('Cases/pools differ from frozen pilot reservation')
            run(args,plan,protocol)
            return
        if plan_path.exists():
            p=json.loads(plan_path.read_text())
            if p.get('protocol_sha256') != sha(js(protocol)) or p['vectors_sha256'] != filehash(args.out/'vectors.npy'):
                raise ValueError('Prepared files changed')
            print('Already prepared. Use --run. No new model calls.')
            return
        queries=embeddings(args.api,cases,args.out,protocol)
        selections={}
        import numpy as np
        for qi,q in enumerate(cases):
            selections[q['id']]={}
            for name,ids in old_plan['pools'].items():
                ids=sorted(ids)
                similarity=matrix[[index[pid] for pid in ids]] @ queries[qi]
                top=sorted(range(len(ids)),key=lambda j:(-float(similarity[j]),ids[j]))[:3]
                selections[q['id']][name]=sorted(ids[j] for j in top)
        plan=dict(scope='Filtered MATH reserved300,60/Level1-5;pilot30 excluded;original test reserved;one pool seed;UNREVIEWED pools.',
            cases=cases,pools=old_plan['pools'],records=old_plan['records'],selections=selections,
            pool_stats=old_plan['pool_stats'],pool_overlap=old_plan['pool_overlap'],pool_size=300,shots=3,
            vectors_sha256=filehash(args.out/'vectors.npy'),pilot_files=fingerprint)
        for q in cases:
            for c in CONDITIONS:
                messages(plan,q,c)
        save(plan_path,dict(plan,protocol_sha256=sha(js(protocol))))
        print('Prepared300 query embeddings;old pool vectors reused;no clustering repeated.',flush=True)
        print('No answer calls or database writes. Next use --run.',flush=True)
    finally:
        lock.unlink(missing_ok=True)


if __name__=='__main__':
    main()
