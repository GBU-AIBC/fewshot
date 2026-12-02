"""Compare closed-world ProofWriter baselines with lexical BM25 on saved dev cases."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import fcntl
import hashlib
import json
import re
from pathlib import Path
import sqlite3

import experiment_proofwriter_cwa_dev200 as original
from experiment_proofwriter_cwa_replication import compare

CONDITIONS = ("zero", "fixed3", "bm25_3")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(plan, config):
    if (config["plan_sha"] != plan["previous_plan_sha256"]
            or config["source"] != plan["source"]["train_sha256"]
            or plan["model"] != original.MODEL
            or config["models"][original.MODEL] != plan["model_digest"]):
        raise ValueError("Historical plan and pool metadata differ")
    pool, fixed = config["pool"], plan["fixed"]
    by_id = {r["id"]: r for r in pool}
    if (len(by_id) != len(pool) or len(fixed) != 3
            or [r["id"] for r in fixed] != config["fixed"]
            or any(by_id[r["id"]] != r for r in fixed)):
        raise ValueError("Invalid training pool or fixed demonstrations")
    cells = defaultdict(list)
    for case in plan["cases"]:
        cells[case["depth"], case["label"]].append(case)
    quotas = {(depth, label): 38 if depth < 2 else 37
              for depth in range(4) for label in (False, True)}
    if set(cells) != quotas.keys() or any(len(cells[k]) < n for k, n in quotas.items()):
        raise ValueError("Saved replication plan cannot supply the balanced 300-question sample")
    pilot = [case for key in sorted(cells) for case in cells[key][:2]]
    cases = pilot + [case for key in sorted(cells) for case in cells[key][2:quotas[key]]]
    contexts = {r["context_hash"] for r in cases}
    if (len(contexts) != len(cases) or len({r["context_id"] for r in cases}) != len(cases)
            or contexts & {r["context_hash"] for r in pool}):
        raise ValueError("Duplicate evaluation contexts or overlap with training")
    docs = [original.query_text(r) for r in pool]
    jobs = []
    for case in cases:
        scores = original.lexical(original.query_text(case), docs)
        ids = sorted(range(len(pool)), key=lambda i: (-scores[i], pool[i]["id"]))[:3]
        jobs.append((case, dict(zero=[], fixed3=fixed, bm25_3=[pool[i] for i in ids])))
    return jobs, len(pilot)


FINAL_LABEL = re.compile(r"#### (True|False)\.?")
FORMAT_EXAMPLE = re.compile(r"#### True or #### False\.?")


def score(content):
    lines = content.strip().splitlines()
    if not lines:
        return None
    final = FINAL_LABEL.fullmatch(lines[-1].strip())
    if final is None:
        return None
    for line in map(str.strip, lines[:-1]):
        if line.startswith("####") and not (
            FORMAT_EXAMPLE.fullmatch(line) or line == "#### Final Answer:"
            or (match := FINAL_LABEL.fullmatch(line)) and match[1] == final[1]
        ):
            return None
    return final[1] == "True"


def strict_score(content):
    lines = content.strip().splitlines()
    return bool(lines and original.FINAL.fullmatch(lines[-1].strip())
                and all(line.strip() == lines[-1].strip() for line in lines
                        if line.strip().startswith("####")))


def summarize(saved, jobs, indices):
    groups = {"overall": indices}
    for depth in range(4):
        groups[f"depth_{depth}"] = [i for i in indices if jobs[i][0]["depth"] == depth]
    report = {}
    for name, group in groups.items():
        stats = {}
        correct = {}
        for condition in CONDITIONS:
            rows = [saved[i, condition] for i in group]
            status = Counter(row["status"] for row in rows)
            strict = sum(strict_score(row["content"]) for row in rows)
            correct[condition] = [row["status"] == "correct" for row in rows]
            stats[condition] = dict(n=len(rows), accuracy=status["correct"] / len(rows), strict_format=strict,
                                    **{k: status[k] for k in ("correct", "wrong_label", "unresolved", "truncated_unresolved")})
        report[name] = dict(conditions=stats, paired={
            f"{b}_vs_{a}": compare(correct[a], correct[b])
            for a in ("zero", "stratified_pool/fixed") for b in CONDITIONS if b != a and b != "zero"
        })
    return report


def run(args, jobs, pilot_n, model_digest):
    limit = pilot_n if args.pilot else len(jobs)
    with closing(sqlite3.connect(args.out / "checkpoint.sqlite")) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS responses (idx INTEGER, condition TEXT, row TEXT, PRIMARY KEY(idx, condition))")
        saved = {(i, c): json.loads(row) for i, c, row in db.execute("SELECT idx, condition, row FROM responses")}
        done = sum(i < limit for i, _ in saved)
        print(f"{args.model} Resuming [{done}/{limit * len(CONDITIONS)}]", flush=True)
        for i in range(limit):
            case, methods = jobs[i]
            for condition in CONDITIONS:
                if (i, condition) in saved:
                    continue
                examples = methods[condition]
                reply = original.api(args.api, "chat", {
                    "model": args.model, "messages": original.messages(case, examples),
                    "options": original.OPTIONS, "stream": False, "think": False, "keep_alive": "5m",
                })
                if reply.get("done") is not True:
                    raise ValueError(f"Incomplete API response for case {i}, {condition}")
                content, stop = reply["message"]["content"], reply.get("done_reason")
                label = score(content)
                if label is None:
                    status = "truncated_unresolved" if stop == "length" else "unresolved"
                else:
                    status = "correct" if label == case["label"] else "wrong_label"
                row = dict(context_id=case["context_id"], question_id=case["question_id"],
                           depth=case["depth"], label=case["label"], prediction=label,
                           status=status, done_reason=stop, content=content,
                           example_ids=[r["id"] for r in examples])
                with db:
                    db.execute("INSERT INTO responses VALUES (?, ?, ?)", (i, condition, json.dumps(row)))
                saved[i, condition] = row
                done += 1
                if args.pilot or done % 10 == 0 or done == limit * len(CONDITIONS):
                    print(f"[{done}/{limit * len(CONDITIONS)}] {args.model} {condition} {status}", flush=True)
        report = dict(model=args.model, model_digest=model_digest,
                      pilot=summarize(saved, jobs, list(range(pilot_n))))
        if not args.pilot:
            report["overall300"] = summarize(saved, jobs, list(range(len(jobs))))
            report["remaining284"] = summarize(saved, jobs, list(range(pilot_n, len(jobs))))
        path = args.out / ("pilot_summary.json" if args.pilot else "summary.json")
        original.write_json(path, report)
        print(json.dumps(report.get("overall300", report["pilot"])["overall"], indent=2))
        print(f"Saved: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("results/proofwriter_cwa_replication_v1/plan.json"))
    parser.add_argument("--config", type=Path, default=Path("results/proofwriter_cwa_dev200_v1/config.json"))
    variants = ("qwen3:1.7b-q4_K_M", "qwen3:4b-q4_K_M", "qwen3:8b-q4_K_M")
    parser.add_argument("--model", required=True, choices=variants)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--api", default="http://127.0.0.1:11435")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.out is None:
        slug = args.model.replace(":", "_")
        args.out = Path("results") / f"proofwriter_bm25_300_{slug}_v1"
    if args.out.resolve() == Path("results/proofwriter_bm25_300_v1").resolve():
        parser.error("The historical run directory is reserved")
    plan = read(args.plan)
    jobs, pilot_n = prepare(plan, read(args.config))
    print(f"{len(jobs)} questions, {pilot_n} in pilot; {len(jobs) * len(CONDITIONS)} responses total.")
    if args.preview:
        return
    tags = {row["name"]: row["digest"] for row in original.api(args.api, "tags")["models"]}
    digest = tags.get(args.model)
    if not digest:
        raise ValueError(f"Model unavailable at {args.api}: {args.model}")
    if args.model == original.MODEL and digest != plan["model_digest"]:
        raise ValueError(f"Install the historical model digest for {args.model}")
    manifest = dict(plan=sha(args.plan), config=sha(args.config), model=digest, model_name=args.model,
                    ollama_version=original.api(args.api, "version")["version"],
                    options=original.OPTIONS, instruction=original.INSTRUCTION,
                    scripts={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")})
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = args.out / "config.json"
        if (args.out / "checkpoint.sqlite").exists() and not config_path.exists():
            raise ValueError("Checkpoint lacks its configuration")
        original.freeze(config_path, manifest)
        run(args, jobs, pilot_n, digest)


if __name__ == "__main__":
    main()
