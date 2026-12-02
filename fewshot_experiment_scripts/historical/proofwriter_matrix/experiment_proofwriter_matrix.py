"""Run the MathQA top-ten selection matrix on the frozen ProofWriter sample."""
import argparse
from contextlib import closing
import fcntl
import json
from pathlib import Path
import random
import sqlite3

import experiment_proofwriter_qwen_300 as base
import prepare_proofwriter_cwa_dev200 as prep

original = base.original
MODELS = tuple(f"qwen3:{size}-q4_K_M" for size in ("1.7b", "4b", "8b"))
RERANKER = "qwen2.5:1.5b-instruct"
SEED = 42
CONDITIONS = (
    "zero", "cluster_pool/bm25_mmr", "cluster_pool/bm25_top3",
    "cluster_pool/vector_rerank", "cluster_pool/vector_rerank_mmr",
    "random_pool/bm25_mmr", "cluster_pool/bm25_rerank",
    "stratified_pool/fixed", "cluster_pool/bm25_rerank_mmr",
    "cluster_pool/rrf_rerank", "cluster_pool/rrf_top3",
)


def collect(path, capacity, excluded, expected_hash):
    rng = random.Random(SEED)
    candidates = []
    seen = set(excluded)
    for row, structure, _ in prep.scan(path):
        if structure is None:
            if row != expected_hash:
                raise ValueError("Training data differs from the historical plan")
            break
        if structure in seen:
            continue
        questions = list(prep.questions(row))
        rng.shuffle(questions)
        for (depth, label), question_id, question in questions:
            proof = original.proof_text(row, question)
            if proof is None:
                continue
            candidates.append(dict(id=f"{row['id']}/{question_id}", context_hash=structure,
                                   theory=row["theory"], question=question["question"],
                                   depth=depth, label=label, reason=proof[0], strategy=proof[1]))
            seen.add(structure)
            break
    if len(candidates) < capacity * 3:
        raise ValueError("Too few eligible training contexts")
    sample = rng.sample(candidates, capacity * 3)
    return sample, rng.sample(sample, capacity)


def cluster_representatives(vectors, capacity):
    import numpy as np
    matrix = np.asarray(vectors, dtype=np.float32)
    centers = [0]
    best = matrix @ matrix[0]
    while len(centers) < capacity:
        best[centers] = np.inf
        index = int(np.argmin(best))
        centers.append(index)
        best = np.maximum(best, matrix @ matrix[index])
    centroids = matrix[centers].copy()
    for _ in range(8):
        groups = (matrix @ centroids.T).argmax(axis=1)
        groups[centers] = np.arange(capacity)
        for i in range(capacity):
            mean = matrix[groups == i].mean(axis=0)
            centroids[i] = mean / max(float(np.linalg.norm(mean)), 1e-12)
    return [int(indices[(matrix[indices] @ centroids[i]).argmax()])
            for i in range(capacity) if len(indices := np.flatnonzero(groups == i))]


def mmr(ranking, vectors):
    remaining = list(ranking)
    relevance = {key: 1 - i / max(1, len(ranking) - 1) for i, key in enumerate(ranking)}
    selected = []
    while len(selected) < 3:
        def score(key):
            similarity = max((original.dot(vectors[key], vectors[j]) for j in selected), default=0)
            return 0.7 * relevance[key] - 0.3 * similarity
        key = max(remaining, key=score)
        selected.append(key)
        remaining.remove(key)
    return selected


def rerank(api, query, ranking, records):
    candidates = ranking[:12]
    messages = [
        {"role": "system", "content": "Rank demonstrations by usefulness for solving the target logic problem. Compare facts, rule structure and the statement. Return a JSON object with key order containing every candidate number exactly once, best first."},
        {"role": "user", "content": json.dumps(dict(target=query, candidates=[
            dict(number=i, text=original.query_text(records[key]))
            for i, key in enumerate(candidates, 1)]))},
    ]
    schema = {"type": "object", "required": ["order"], "additionalProperties": False,
              "properties": {"order": {"type": "array", "minItems": len(candidates),
                                       "maxItems": len(candidates), "uniqueItems": True,
                                       "items": {"type": "integer",
                                                 "enum": list(range(1, len(candidates) + 1))}}}}
    raw = []
    for _ in range(2):
        reply = original.api(api, "chat", dict(model=RERANKER, messages=messages,
                             format=schema, stream=False, options=original.OPTIONS))
        if reply.get("done") is not True:
            raise ValueError("Incomplete reranker response")
        content = reply["message"]["content"]
        raw.append(content)
        try:
            order = json.loads(content)["order"]
        except (ValueError, KeyError, TypeError):
            continue
        if (isinstance(order, list) and all(type(i) is int for i in order)
                and sorted(order) == list(range(1, len(candidates) + 1))):
            return [candidates[i - 1] for i in order], False, raw
    return candidates, True, raw


def ranks(case, pool, records, vectors, vector):
    query = original.query_text(case)
    scores = dict(zip(pool, original.lexical(query, [original.query_text(records[k]) for k in pool])))
    bm = sorted(pool, key=lambda k: (-scores[k], k))
    dense = sorted(pool, key=lambda k: (-original.dot(vectors[k], vector), k))
    br = {k: i for i, k in enumerate(bm, 1)}
    dr = {k: i for i, k in enumerate(dense, 1)}
    rrf = sorted(pool, key=lambda k: (-1 / (60 + br[k]) - 1 / (60 + dr[k]), k))
    return bm, dense, rrf


def audit(out, cases, count):
    path = out / "checkpoint.sqlite"
    with closing(sqlite3.connect(path)) as db:
        rows = [(i, c, json.loads(raw)) for i, c, raw in db.execute(
            "SELECT idx, condition, row FROM responses WHERE idx < ? ORDER BY idx, condition", (count,))]
    if len(rows) != count * len(CONDITIONS):
        raise ValueError(f"Incomplete checkpoint: {out}")
    issues = []
    for i, condition, row in rows:
        case = cases[i]
        if (row["context_id"], row["question_id"], row["label"]) != (
                case["context_id"], case["question_id"], case["label"]):
            raise ValueError(f"Checkpoint row does not match the frozen evaluation question: {out}/{i}")
        predicted = base.score(row["content"])
        expected = ("truncated_unresolved" if row["done_reason"] == "length" else "unresolved") if predicted is None else (
            "correct" if predicted == row["label"] else "wrong_label")
        if predicted is not row["prediction"] or expected != row["status"]:
            raise ValueError(f"Scoring mismatch: {out}/{i}/{condition}")
        if predicted is None or row["done_reason"] == "length":
            issues.append(dict(index=i, condition=condition, **row))
    return issues


def reuse_pilot(previous, current, jobs, pilot_n):
    source = previous / "checkpoint.sqlite"
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = list(db.execute("SELECT idx, condition, row FROM responses WHERE idx < ?", (pilot_n,)))
    if len(rows) != pilot_n * len(CONDITIONS):
        raise ValueError(f"Incomplete original pilot: {source}")
    reusable = []
    for i, condition, raw in rows:
        row = json.loads(raw)
        case, methods = jobs[i]
        if (row["context_id"], row["question_id"], row["label"]) != (
                case["context_id"], case["question_id"], case["label"]):
            raise ValueError(f"Original checkpoint does not match the frozen question: {i}")
        if row["example_ids"] != [r["id"] for r in methods[condition]]:
            continue
        prediction = base.score(row["content"])
        row["prediction"] = prediction
        if prediction is None:
            row["status"] = "truncated_unresolved" if row["done_reason"] == "length" else "unresolved"
        else:
            row["status"] = "correct" if prediction == case["label"] else "wrong_label"
        reusable.append((i, condition, json.dumps(row)))
    with closing(sqlite3.connect(current / "checkpoint.sqlite")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS responses (idx INTEGER, condition TEXT, row TEXT, PRIMARY KEY(idx, condition))")
        db.executemany("INSERT OR IGNORE INTO responses VALUES (?, ?, ?)", reusable)
    return len(reusable)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:11435")
    parser.add_argument("--out", type=Path, default=Path("results/proofwriter_matrix_qwen300_v2"))
    parser.add_argument("--train", type=Path, default=Path(
        "datasets/ProofWriter/proofwriter-dataset-V2020.12.3/CWA/depth-3/meta-train.jsonl"))
    parser.add_argument("--previous", type=Path, default=Path("results/proofwriter_matrix_qwen300_v1"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    base.CONDITIONS = CONDITIONS
    plan_path = Path("results/proofwriter_cwa_replication_v1/plan.json")
    config_path = Path("results/proofwriter_cwa_dev200_v1/config.json")
    plan, config = base.read(plan_path), base.read(config_path)
    prior, pilot_n = base.prepare(plan, config)
    cases = [case for case, _ in prior]
    total = len(cases) * len(CONDITIONS) * len(MODELS)
    print(f"{len(cases)} questions × {len(CONDITIONS)} conditions × {len(MODELS)} models = {total}", flush=True)
    if args.preview:
        return
    tags = {row["name"]: row["digest"] for row in original.api(args.api, "tags")["models"]}
    needed = (*MODELS, RERANKER, original.EMBED)
    missing = set(needed) - tags.keys()
    if missing:
        raise ValueError(f"Missing Ollama models: {sorted(missing)}")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, cases, pilot_n, plan_path, config_path, config, tags, needed)


def execute(args, cases, pilot_n, plan_path, config_path, config, tags, needed):
    root = args.out
    protocol = dict(
        plan=base.sha(plan_path), config=base.sha(config_path),
        models={name: tags[name] for name in needed}, options=original.OPTIONS,
        conditions=list(CONDITIONS), instruction=original.INSTRUCTION,
        ollama=original.api(args.api, "version")["version"])
    if root.resolve() == args.previous.resolve():
        raise ValueError("The new output must differ from the original pilot")
    if any(base.read(args.previous / "protocol.json").get(k) != v for k, v in protocol.items()):
        raise ValueError("The original pilot protocol differs")
    original.freeze(root / "protocol.json", dict(
        **protocol, scripts={p.name: base.sha(p) for p in Path(__file__).parent.glob("*.py")}))
    if not args.pilot:
        for model in MODELS:
            pilot = root / model.replace(":", "_") / "pilot_summary.json"
            if not pilot.is_file():
                raise ValueError("Finish all three pilots before using --run")
    data = base.read(args.previous / "pools.json")
    records = {r["id"]: r for r in data["samples"] + config["pool"]}
    size = len(data["samples"])
    vectors = dict(zip([r["id"] for r in data["samples"]], data["vectors"][:size]))
    count = pilot_n if args.pilot else len(cases)
    jobs, fallbacks = [], []
    selection_folder = root / "selections"
    selection_folder.mkdir(exist_ok=True)
    for i, case in enumerate(cases[:count]):
        path = selection_folder / f"{i:03}.json"
        if path.exists():
            selection = base.read(path)
        else:
            vector = data["vectors"][size + i]
            bm, dense, rrf = ranks(case, data["cluster"], records, vectors, vector)
            random_bm, _, _ = ranks(case, data["random"], records, vectors, vector)
            ranked = {name: rerank(args.api, original.query_text(case), ranking, records)
                      for name, ranking in (("bm25", bm), ("vector", dense), ("rrf", rrf))}
            rb, rv, rr = (ranked[name][0] for name in ("bm25", "vector", "rrf"))
            ids = [[], mmr(bm[:30], vectors), bm[:3], rv[:3], mmr(rv, vectors),
                   mmr(random_bm[:30], vectors), rb[:3], config["fixed"],
                   mmr(rb, vectors), rr[:3], rrf[:3]]
            selection = dict(ids=dict(zip(CONDITIONS, ids)), rerank=ranked)
            original.write_json(path, selection)
            print(f"Selections [{i+1}/{count}]", flush=True)
        fallbacks.extend(dict(index=i, method=key) for key, result in selection["rerank"].items() if result[1])
        jobs.append((case, {key: [records[id_] for id_ in ids] for key, ids in selection["ids"].items()}))
    reports = {}
    for model in MODELS:
        args.model, args.out = model, root / model.replace(":", "_")
        args.out.mkdir(exist_ok=True)
        reused = reuse_pilot(args.previous / args.out.name, args.out, jobs, pilot_n)
        base.run(args, jobs, pilot_n, tags[model])
        reports[model] = dict(reusable_v1_rows=reused, report=base.read(args.out / ("pilot_summary.json" if args.pilot else "summary.json")),
                              output_audit=audit(args.out, cases, count))
    name = "pilot_audit.json" if args.pilot else "summary.json"
    original.write_json(root / name, dict(models=reports, rerank_fallbacks=fallbacks))
    print(f"Saved: {root / name}", flush=True)


if __name__ == "__main__":
    main()
