"""Repeat the fixed-demonstration comparison on unused ProofWriter development contexts."""
import argparse
from collections import deque
from contextlib import closing
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3

import experiment_proofwriter_cwa_dev200 as original
import prepare_proofwriter_cwa_dev200 as prep

CONDITIONS = ("zero", "fixed3_label_only", "fixed3_proof")
SEED = 20261127
TARGET_PER_CELL = 50


def sample_balanced(candidates):
    """Find the largest balanced assignment up to the target, one question per context."""
    rng = random.Random(SEED)
    orders = {cell: sorted(candidates[cell]) for cell in prep.CELLS}
    for order in orders.values():
        rng.shuffle(order)
    cells = sorted(prep.CELLS, key=lambda cell: len(orders[cell]))
    owners, selected = {}, {}

    def assign(slot):
        pending = deque([slot])
        visited = {slot}
        parent = {}
        while pending:
            current = pending.popleft()
            for context in orders[current[0]]:
                if context in parent:
                    continue
                parent[context] = current
                owner = owners.get(context)
                if owner is None:
                    while context is not None:
                        destination = parent[context]
                        prior = selected.get(destination)
                        owners[context] = destination
                        selected[destination] = context
                        context = prior
                    return True
                if owner not in visited:
                    pending.append(owner)
                    visited.add(owner)
        return False

    complete = {}
    for index in range(TARGET_PER_CELL):
        if not all(assign((cell, index)) for cell in cells):
            break
        complete = selected.copy()
    if not complete:
        raise ValueError("No balanced sample can be formed from unused development contexts")
    cases = [rng.choice(candidates[cell][context]) for (cell, _), context in complete.items()]
    rng.shuffle(cases)
    return cases


def prepare(source, previous_plan, previous_run):
    old_bytes = previous_plan.read_bytes()
    old = json.loads(old_bytes)
    config = json.loads((previous_run / "config.json").read_text(encoding="utf-8"))
    prior_hash = hashlib.sha256(old_bytes).hexdigest()
    if config["plan_sha"] != prior_hash:
        raise ValueError("The previous result directory does not match the previous evaluation plan")
    if config["options"] != original.OPTIONS or config["instruction"] != original.INSTRUCTION:
        raise ValueError("The previous run used different model options or instructions")
    if len(old["cases"]) != 200 or config["source"] != old["source"]["train_sha256"]:
        raise ValueError("Unexpected previous experiment metadata")
    pool = {example["id"]: example for example in config["pool"]}
    fixed = [pool[key] for key in config["fixed"]]
    if len(fixed) != 3 or len({item["id"] for item in fixed}) != 3:
        raise ValueError("Expected three distinct fixed demonstrations")
    old_ids = {case["context_id"] for case in old["cases"]}
    old_structures = {case["context_hash"] for case in old["cases"]}
    old_texts = {prep.digest(prep.canonical(case["theory"])) for case in old["cases"]}
    train_hash, train_structures, train_texts, _ = prep.training(source / "meta-train.jsonl")
    dev_hash, candidates, _ = prep.development(source / "meta-dev.jsonl",
                                              train_structures | old_structures,
                                              train_texts | old_texts)
    if {"train_sha256": train_hash, "dev_sha256": dev_hash} != old["source"]:
        raise ValueError("The source files differ from the previous evaluation plan")
    for cell in prep.CELLS:
        for context, questions in list(candidates[cell].items()):
            if questions[0]["context_id"] in old_ids:
                del candidates[cell][context]
        print(f"Available contexts for depth={cell[0]} label={cell[1]}: {len(candidates[cell])}", flush=True)
    cases = sample_balanced(candidates)
    return {
        "previous_plan_sha256": prior_hash,
        "source": old["source"], "cases": cases, "fixed": fixed, "seed": SEED,
        "conditions": list(CONDITIONS), "options": original.OPTIONS,
        "instruction": original.INSTRUCTION, "model": original.MODEL,
        "model_digest": config["models"][original.MODEL],
        "per_cell": len(cases) // len(prep.CELLS),
        "target_per_cell": TARGET_PER_CELL,
        "script_digests": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), Path(original.__file__), Path(prep.__file__))
        },
    }


def prompt(case, fixed, condition):
    examples = [] if condition == "zero" else fixed
    messages = original.messages(case, examples)
    if condition == "fixed3_label_only":
        for index, example in enumerate(examples):
            messages[2 + index * 2]["content"] = f"#### {example['label']}"
    return messages


def run_answers(endpoint, out, plan):
    cases = plan["cases"]
    total = len(cases) * len(CONDITIONS)
    with closing(sqlite3.connect(out / "checkpoint.sqlite")) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS responses (case_idx INTEGER, condition TEXT, result TEXT, PRIMARY KEY(case_idx, condition))")
        saved = {(index, condition): json.loads(result) for index, condition, result in
                 db.execute("SELECT case_idx, condition, result FROM responses")}
        print(f"Resuming [{len(saved)}/{total}]", flush=True)
        for index, case in enumerate(cases):
            for condition in CONDITIONS:
                if (index, condition) in saved:
                    continue
                response = original.api(endpoint, "chat", {
                    "model": plan["model"], "messages": prompt(case, plan["fixed"], condition),
                    "options": plan["options"], "stream": False, "think": False, "keep_alive": "5m",
                })
                if response["message"].get("thinking"):
                    raise ValueError("Unexpected separate thinking field")
                content = response["message"]["content"]
                stop = response.get("done_reason")
                prediction = original.score_reply(content, stop)
                result = {"context_id": case["context_id"], "question_id": case["question_id"],
                          "depth": case["depth"], "label": case["label"], "prediction": prediction,
                          "correct": prediction == case["label"], "done_reason": stop, "content": content}
                with db:
                    db.execute("INSERT INTO responses VALUES (?, ?, ?)",
                               (index, condition, json.dumps(result)))
                saved[index, condition] = result
                if len(saved) % 10 == 0 or len(saved) == total:
                    print(f"[{len(saved)}/{total}]", flush=True)
    return saved


def compare(first, second):
    improved = sum(new and not old for old, new in zip(first, second))
    harmed = sum(old and not new for old, new in zip(first, second))
    discordant = improved + harmed
    p_value = min(1.0, 2 * sum(math.comb(discordant, i) for i in range(min(improved, harmed) + 1))
                  / (2 ** discordant))
    return {"paired_n": len(first), "improved": improved, "harmed": harmed,
            "delta_pp": 100 * (improved - harmed) / len(first), "mcnemar_exact_p": p_value}


def summarize(plan, saved):
    cases = plan["cases"]
    groups = {"overall": list(range(len(cases)))}
    groups.update({f"depth_{depth}": [i for i, case in enumerate(cases) if case["depth"] == depth]
                   for depth in range(4)})
    groups.update({f"label_{label}": [i for i, case in enumerate(cases) if case["label"] == label]
                   for label in (False, True)})
    summary = {"n_questions": len(cases), "per_cell": plan["per_cell"],
               "fixed_demo_ids": [example["id"] for example in plan["fixed"]],
               "model": plan["model"], "groups": {}}
    for group, indices in groups.items():
        counts, correct = {}, {}
        for condition in CONDITIONS:
            rows = [saved[i, condition] for i in indices]
            correct[condition] = [row["correct"] for row in rows]
            counts[condition] = {"n": len(rows), "correct": sum(correct[condition]),
                                 "accuracy": sum(correct[condition]) / len(rows),
                                 "unresolved": sum(row["prediction"] is None for row in rows)}
        pairs = {}
        for first, second in (("zero", "fixed3_label_only"), ("zero", "fixed3_proof"),
                              ("fixed3_label_only", "fixed3_proof")):
            pairs[f"{second}_vs_{first}"] = compare(correct[first], correct[second])
        summary["groups"][group] = {"conditions": counts, "paired": pairs}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project = Path.home() / "ai_fewshot"
    parser.add_argument("--source", type=Path, default=project / (
        "datasets/ProofWriter/proofwriter-dataset-V2020.12.3/CWA/depth-3"))
    parser.add_argument("--previous-plan", type=Path, default=project /
                        "results/proofwriter_cwa_dev200_plan_v1/plan.json")
    parser.add_argument("--previous-run", type=Path, default=project / "results/proofwriter_cwa_dev200_v1")
    parser.add_argument("--out", type=Path, default=project / "results/proofwriter_cwa_replication_v1")
    parser.add_argument("--api", default="http://127.0.0.1:11435")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    plan = prepare(args.source, args.previous_plan, args.previous_run)
    size = len(plan["cases"])
    print(f"Balanced sample: {size}/{len(prep.CELLS) * TARGET_PER_CELL} questions "
          f"({plan['per_cell']} per depth/label cell); {size * len(CONDITIONS)} answer calls.", flush=True)
    if not args.run:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tags = {row["name"]: row["digest"] for row in original.api(args.api, "tags")["models"]}
        if tags.get(plan["model"]) != plan["model_digest"]:
            raise ValueError("The installed model does not match the model digest of the previous run")
        original.freeze(args.out / "plan.json", plan)
        saved = run_answers(args.api, args.out, plan)
        summary = summarize(plan, saved)
        original.write_json(args.out / "summary.json", summary)
        print(json.dumps(summary["groups"]["overall"], indent=2))


if __name__ == "__main__":
    main()
