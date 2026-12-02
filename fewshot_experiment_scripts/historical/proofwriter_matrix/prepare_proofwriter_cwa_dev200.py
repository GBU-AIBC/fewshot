"""Freeze a balanced ProofWriter CWA development sample and export training proof examples."""
import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

CELLS = [(depth, answer) for depth in range(4) for answer in (False, True)]
SEED = 42
PER_CELL = 25


def canonical(value):
    return " ".join(value.split()).casefold()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def scan(path):
    with path.open("rb") as source:
        checksum = hashlib.sha256()
        for number, raw in enumerate(source, 1):
            checksum.update(raw)
            if not raw.strip():
                continue
            row = json.loads(raw.decode("utf-8-sig" if number == 1 else "utf-8"))
            structure = [
                sorted(canonical(entry["representation"] or entry["text"])
                       if "representation" in entry else canonical(entry["text"])
                       for entry in row[key].values())
                for key in ("triples", "rules")
            ]
            yield row, digest(structure), digest(canonical(row["theory"]))
        yield checksum.hexdigest(), None, None


def questions(row):
    for question_id, question in sorted(row["questions"].items()):
        if type(question["answer"]) is not bool or type(question.get("QDep")) is not int:
            continue
        cell = question["QDep"], question["answer"]
        if cell in CELLS and question["question"].strip():
            yield cell, question_id, question


def training(path):
    structures, texts = set(), set()
    samples = defaultdict(list)
    for row, structure, text in scan(path):
        if structure is None:
            return row, structures, texts, samples
        structures.add(structure)
        texts.add(text)
        for cell, question_id, question in questions(row):
            if len(samples[cell]) < 2 and all(
                sample["context_id"] != row["id"] for sample in samples[cell]
            ):
                samples[cell].append({
                    "context_id": row["id"], "question_id": question_id,
                    "theory": row["theory"], "triples": row["triples"], "rules": row["rules"],
                    "question": question,
                })


def development(path, train_structures, train_texts):
    candidates = defaultdict(dict)
    contexts, seen_ids, seen_texts = set(), set(), set()
    excluded = {"train_overlap": 0, "dev_duplicate": 0}
    for row, structure, text in scan(path):
        if structure is None:
            return row, candidates, excluded
        if structure in train_structures or text in train_texts:
            excluded["train_overlap"] += 1
            continue
        if structure in contexts or row["id"] in seen_ids or text in seen_texts:
            excluded["dev_duplicate"] += 1
            continue
        contexts.add(structure)
        seen_ids.add(row["id"])
        seen_texts.add(text)
        for cell, question_id, question in questions(row):
            candidates[cell].setdefault(structure, []).append({
                "context_id": row["id"], "question_id": question_id, "context_hash": structure,
                "theory": row["theory"], "question": question["question"],
                "depth": cell[0], "label": cell[1],
            })


def balanced_sample(candidates):
    rng = random.Random(SEED)
    orders = {cell: sorted(candidates[cell]) for cell in CELLS}
    for order in orders.values():
        rng.shuffle(order)
    owners = {}
    assignments = {}

    def assign(slot, visited):
        cell, _ = slot
        for context in orders[cell]:
            if context in visited:
                continue
            visited.add(context)
            previous = owners.get(context)
            if previous is None or assign(previous, visited):
                assignments[slot] = context
                owners[context] = slot
                return True
        return False

    for index in range(PER_CELL):
        for cell in sorted(CELLS, key=lambda cell: len(orders[cell])):
            if not assign((cell, index), set()):
                raise ValueError(f"Cannot assign {PER_CELL} distinct contexts per cell: {cell}")
    records = [rng.choice(candidates[cell][assignments[cell, index]])
               for cell in CELLS for index in range(PER_CELL)]
    rng.shuffle(records)
    return records


def write_frozen(out, outputs):
    encoded = {
        out / name: (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        for name, value in outputs.items()
    }
    for path, data in encoded.items():
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Frozen output differs: {path}. Choose a new --out directory.")
    out.mkdir(parents=True, exist_ok=True)
    for path, data in encoded.items():
        if not path.exists():
            with path.open("xb") as target:
                target.write(data)
        print(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project = Path.home() / "ai_fewshot"
    parser.add_argument("--data", type=Path, default=project / (
        "datasets/ProofWriter/proofwriter-dataset-V2020.12.3/CWA/depth-3"
    ))
    parser.add_argument("--out", type=Path, default=project / "results/proofwriter_cwa_dev200_plan_v1")
    args = parser.parse_args()
    train_hash, structures, texts, samples = training(args.data / "meta-train.jsonl")
    dev_hash, candidates, excluded = development(args.data / "meta-dev.jsonl", structures, texts)
    for cell in CELLS:
        print(f"depth={cell[0]} label={cell[1]} dev candidate contexts={len(candidates[cell])}")
    print(f"Excluded dev contexts: {excluded}")
    cases = balanced_sample(candidates)
    source = {"train_sha256": train_hash, "dev_sha256": dev_hash}
    write_frozen(args.out, {
        "plan.json": {
            "dataset": "ProofWriter V2020.12.3 CWA depth-3", "source": source,
            "seed": SEED, "per_depth_label": PER_CELL, "excluded_dev_contexts": excluded,
            "cases": cases,
        },
        "proof_audit.json": {
            "source": source, "split": "train",
            "groups": [
                {"depth": depth, "label": label, "samples": samples[depth, label]}
                for depth, label in CELLS
            ],
        },
    })
    print(f"Selected {len(cases)} questions from {len({case['context_id'] for case in cases})} distinct contexts.")
    print("No model calls. Only train and dev were read.")


if __name__ == "__main__":
    main()
