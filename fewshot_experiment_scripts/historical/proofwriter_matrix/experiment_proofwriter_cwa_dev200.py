"""Run four paired ProofWriter conditions against a frozen development sample."""
import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
from urllib.request import Request, urlopen

from prepare_proofwriter_cwa_dev200 import CELLS, balanced_sample, questions, scan

MODEL = "qwen3:4b-q4_K_M"
EMBED = "bge-m3:latest"
CONDITIONS = ("zero", "fixed3", "bm25_mmr3", "rrf3")
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 16384, "num_predict": 512}
INSTRUCTION = (
    "Use only the supplied facts and directional rules. A rule applies when all of its "
    "premises are established. Under the closed-world assumption, the statement is True "
    "if supported by the facts or rules and False otherwise. Give a brief justification. "
    "End with a standalone final line exactly #### True or #### False. Solve only the "
    "last problem."
)
REFERENCE = re.compile(r"\btriple\d+\b|\b(rule\d+)\s*%\s*(int\d+)\b")
FINAL = re.compile(r"#### (True|False)")


def proof_text(row, question):
    label = question["answer"]
    strategy = question.get("strategy")
    paths = question.get("proofsWithIntermediates") or []
    if not paths:
        if label is False and "CWA. Example of deepest failure" in (question.get("proofs") or ""):
            return "The statement is not derivable from these facts and rules, so it is False under CWA.", "failure"
        return None
    if (strategy, label) not in {("proof", True), ("inv-proof", False)}:
        return None
    for path in paths:
        representation = path["representation"]
        matches = list(REFERENCE.finditer(representation))
        leftovers = REFERENCE.sub("", representation)
        if not matches or not re.fullmatch(r"[()\s>\-]*", leftovers):
            continue
        facts, steps = {}, []
        try:
            for match in matches:
                rule, intermediate = match.groups()
                if rule:
                    rule_text = row["rules"][rule]["text"].rstrip(".")
                    conclusion = path["intermediates"][intermediate]["text"].rstrip(".")
                    steps.append(f'Apply {rule} ("{rule_text}") to derive "{conclusion}".')
                else:
                    fact = row["triples"][match[0]]["text"]
                    facts[match[0]] = fact
        except (KeyError, TypeError):
            continue
        reason = "Given facts: " + " ".join(facts.values()) + " " + " ".join(steps)
        if not label:
            reason += " The facts or rules establish the opposite of the queried statement."
        return reason.strip(), strategy
    return None


def make_pool(path):
    candidates = defaultdict(dict)
    for row, structure, _ in scan(path):
        if structure is None:
            source_hash = row
            break
        for cell, question_id, question in questions(row):
            proof = proof_text(row, question)
            if proof is None:
                continue
            candidates[cell].setdefault(structure, []).append({
                "id": f"{row['id']}/{question_id}", "context_hash": structure,
                "theory": row["theory"], "question": question["question"],
                "depth": cell[0], "label": cell[1], "reason": proof[0], "strategy": proof[1],
            })
    pool = balanced_sample(candidates)
    fixed = []
    for depth, strategy in [(0, "failure"), (2, "proof"), (3, "inv-proof")]:
        options = [p for p in pool if p["depth"] == depth and p["strategy"] == strategy]
        if not options:
            cell = (depth, strategy == "proof")
            used = {p["context_hash"] for p in pool}
            fallback = next((p for context in sorted(candidates[cell]) if context not in used
                             for p in candidates[cell][context] if p["strategy"] == strategy), None)
            if fallback is None:
                raise ValueError(f"No fixed demonstration available for {depth=}, {strategy=}")
            replace = next(i for i, p in enumerate(pool) if (p["depth"], p["label"]) == cell)
            pool[replace] = fallback
            options = [fallback]
        fixed.append(options[0]["id"])
    return source_hash, pool, fixed


def query_text(case):
    return case["theory"] + "\nStatement: " + case["question"]


def lexical(query, docs):
    tokens = lambda value: Counter(re.findall(r"[a-z0-9]+", value.lower()))
    bags = [tokens(doc) for doc in docs]
    lengths = [sum(bag.values()) for bag in bags]
    avg_length = sum(lengths) / len(lengths)
    document_frequency = Counter(term for bag in bags for term in bag)
    query_terms = tokens(query).keys()
    weights = {term: math.log1p((len(docs) - count + 0.5) / (count + 0.5))
               for term in query_terms if (count := document_frequency[term])}
    return [
        sum(weight * (2.2 * bag[term]) / (bag[term] + 1.2 * (0.25 + 0.75 * length / avg_length))
            for term, weight in weights.items() if bag[term])
        for bag, length in zip(bags, lengths)
    ]


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def choose(case, docs, vectors, query_vector):
    lex = lexical(query_text(case), docs)
    bm = sorted(range(len(docs)), key=lambda i: (-lex[i], i))
    dense = sorted(bm, key=lambda i: (-dot(vectors[i], query_vector), i))
    bm_rank = {i: n for n, i in enumerate(bm, 1)}
    dense_rank = {i: n for n, i in enumerate(dense, 1)}
    rrf = sorted(bm, key=lambda i: (-(1 / (60 + bm_rank[i]) + 1 / (60 + dense_rank[i])), i))
    shortlist, mmr = bm[:30], []
    lo, hi = lex[shortlist[-1]], lex[shortlist[0]]
    while len(mmr) < 3:
        def score(i):
            relevance = (lex[i] - lo) / (hi - lo) if hi > lo else 0
            redundancy = max((dot(vectors[i], vectors[j]) for j in mmr), default=0)
            return 0.7 * relevance - 0.3 * redundancy, -bm_rank[i]
        selected = max(shortlist, key=score)
        mmr.append(selected)
        shortlist.remove(selected)
    return {"bm25_mmr3": mmr, "rrf3": rrf[:3]}


def api(base, route, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(base.rstrip("/") + "/api/" + route, data=data,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=240) as response:
        return json.load(response)


def encode(base, texts):
    vectors = []
    for offset in range(0, len(texts), 16):
        batch = texts[offset:offset + 16]
        raw = api(base, "embed", {"model": EMBED, "input": batch, "truncate": False})["embeddings"]
        if len(raw) != len(batch):
            raise ValueError("Embedding count mismatch")
        for vector in raw:
            norm = math.sqrt(dot(vector, vector))
            if not vector or not math.isfinite(norm) or norm == 0:
                raise ValueError("Invalid embedding")
            vectors.append([value / norm for value in vector])
        print(f"Embedded {len(vectors)}/{len(texts)}", flush=True)
    if len({len(vector) for vector in vectors}) != 1:
        raise ValueError("Embedding dimension mismatch")
    return vectors


def freeze(path, obj):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != obj:
            raise ValueError(f"Existing run differs: {path}")
        return
    write_json(path, obj)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def messages(case, examples):
    result = [{"role": "system", "content": INSTRUCTION}]
    for example in examples:
        result.extend([
            {"role": "user", "content": query_text(example)},
            {"role": "assistant", "content": f"{example['reason']}\n#### {example['label']}"},
        ])
    result.append({"role": "user", "content": query_text(case)})
    return result


def score_reply(content, done_reason):
    lines = content.strip().splitlines()
    final = FINAL.fullmatch(lines[-1].strip()) if lines else None
    markers = [line.strip() for line in lines if line.strip().startswith("####")]
    if done_reason != "stop" or not final:
        return None
    if any(marker != final[0] for marker in markers):
        return None
    return final[1] == "True"


def answer(args, path, cases, pool, selections):
    by_id = {r["id"]: r for r in pool}
    db = sqlite3.connect(path / "checkpoint.sqlite")
    total = len(cases) * len(CONDITIONS)
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS responses (case_idx INTEGER, condition TEXT, result TEXT, PRIMARY KEY(case_idx, condition))")
    saved = {(idx, cond): json.loads(result)
             for idx, cond, result in db.execute("SELECT * FROM responses")}
    print(f"Resuming {len(saved)}/{total}", flush=True)
    for idx, case in enumerate(cases):
        for condition in CONDITIONS:
            if (idx, condition) in saved:
                continue
            ids = selections[idx][condition]
            reply = api(args.api, "chat", {
                "model": MODEL, "messages": messages(case, [by_id[k] for k in ids]),
                "options": OPTIONS, "stream": False, "think": False, "keep_alive": "5m",
            })
            content = reply["message"]["content"]
            if reply["message"].get("thinking"):
                raise ValueError("Unexpected separate thinking field")
            prediction = score_reply(content, reply.get("done_reason"))
            result = dict(context_id=case["context_id"], question_id=case["question_id"],
                          depth=case["depth"], label=case["label"], examples=ids,
                          prediction=prediction, correct=prediction == case["label"],
                          done_reason=reply.get("done_reason"), content=content)
            with db:
                db.execute("INSERT INTO responses VALUES (?, ?, ?)", (idx, condition, json.dumps(result)))
            saved[idx, condition] = result
            if len(saved) % 10 == 0 or len(saved) == total:
                print(f"[{len(saved)}/{total}]", flush=True)
    db.close()
    return saved


def summarize(saved, cases):
    groups = {"overall": list(range(len(cases)))}
    for depth in range(4):
        groups[f"depth_{depth}"] = [i for i, case in enumerate(cases) if case["depth"] == depth]
    for label in (False, True):
        groups[f"label_{label}"] = [i for i, case in enumerate(cases) if case["label"] == label]
    summary = {}
    for group, ids in groups.items():
        summary[group] = {}
        for cond in CONDITIONS:
            rows = [saved[i, cond] for i in ids]
            base = [saved[i, "zero"]["correct"] for i in ids]
            correct = [row["correct"] for row in rows]
            summary[group][cond] = {
                "n": len(ids), "correct": sum(correct), "accuracy": sum(correct) / len(ids),
                "unresolved": sum(row["prediction"] is None for row in rows),
                "improved_vs_zero": sum(new and not old for new, old in zip(correct, base)),
                "harmed_vs_zero": sum(old and not new for new, old in zip(correct, base)),
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project = Path.home() / "ai_fewshot"
    parser.add_argument("--plan", type=Path, default=project / "results/proofwriter_cwa_dev200_plan_v1/plan.json")
    parser.add_argument("--train", type=Path, default=project / ("datasets/ProofWriter/"
                        "proofwriter-dataset-V2020.12.3/CWA/depth-3/meta-train.jsonl"))
    parser.add_argument("--out", type=Path, default=project / "results/proofwriter_cwa_dev200_v1")
    parser.add_argument("--api", default="http://127.0.0.1:11435")
    parser.add_argument("--run", action="store_true", help="Generate embeddings and run inference")
    args = parser.parse_args()
    plan_bytes = args.plan.read_bytes()
    plan = json.loads(plan_bytes)
    cases = plan["cases"]
    expected = {cell: 25 for cell in CELLS}
    if Counter((r["depth"], r["label"]) for r in cases) != expected or len({r["context_hash"] for r in cases}) != 200:
        raise ValueError("Unexpected frozen development sample")
    source, pool, fixed = make_pool(args.train)
    if source != plan["source"]["train_sha256"] or {p["context_hash"] for p in pool} & {c["context_hash"] for c in cases}:
        raise ValueError("Training source mismatch or evaluation overlap")
    print("Training demonstration pool:", dict(Counter(p["strategy"] for p in pool)), flush=True)
    print(f"{len(cases)} cases × {len(CONDITIONS)} conditions = {len(cases) * len(CONDITIONS)} answer calls.", flush=True)
    if not args.run:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tags = {m["name"]: m["digest"] for m in api(args.api, "tags")["models"]}
        config = dict(plan_sha=hashlib.sha256(plan_bytes).hexdigest(), source=source,
                      script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      models={m: tags[m] for m in (MODEL, EMBED)}, fixed=fixed, pool=pool,
                      options=OPTIONS, instruction=INSTRUCTION)
        freeze(args.out / "config.json", config)
        path = args.out / "selections.json"
        if path.exists():
            selections = json.loads(path.read_text(encoding="utf-8"))
        else:
            docs = [query_text(p) for p in pool]
            input_texts = docs + [query_text(case) for case in cases]
            vectors = encode(args.api, input_texts)
            selections = []
            for case, vector in zip(cases, vectors[len(docs):]):
                ranked = choose(case, docs, vectors[:len(docs)], vector)
                selections.append({"zero": [], "fixed3": fixed, **{
                    cond: [pool[i]["id"] for i in indices] for cond, indices in ranked.items()
                }})
            freeze(path, selections)
        saved = answer(args, args.out, cases, pool, selections)
        summary = summarize(saved, cases)
        write_json(args.out / "summary.json", summary)
        print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
