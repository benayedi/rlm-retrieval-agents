"""Which questions the search description's query-length figures come from.

The figures ("queries of 6-12 words recover about 10% ... 13-20 words about 15%") were added by
agents/document_repl/original/FULLDOC/src/apply_design_e_patch.py, which names their source: "2,500 agent-issued
queries" of runs on 100 questions ("0/100 runs used embedded_span"). The original script that pooled those queries,
original/FULLDOC_2026-11-29/FULLDOC/src/eval_first_stage_agentq.py, reads the runs eval100_B_budget10 and
eval100_A_budget10. Every eval100 run used "the same seed-1337 sample" (original/FULLDOC_2026-11-29/FULLDOC/src/
eval100_e_run.sh, header), drawn by load_sample(100, 1337) in original/FULLDOC/src/run_experiment.py. The runs and
the cached sample file were not preserved; this script redraws the sample with the same code and compares it with
the development questions. Ids only; no question text is read or written.

    python3 results/first_stage/query_length_sample.py --dev-ids <replication package>/results/per_question/fd_dense_high150.csv
"""
from __future__ import annotations

import argparse, csv, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, os.pardir, "agents", "shared"))
from rlm_shared.paths import path  # noqa: E402


def load_sample(qids: list[str], n: int = 100, seed: int = 1337) -> list[str]:
    # identical to original/FULLDOC/src/run_experiment.py load_sample, without the cache file
    rng = random.Random(seed)
    return sorted(rng.sample(qids, n), key=int)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-ids", required=True, help="CSV with a query_id column: the 150 development questions")
    ap.add_argument("--out", default=os.path.join(HERE, "query_length_sample.json"))
    a = ap.parse_args()
    root = str(path("FULLDOC_ROOT"))
    qids = [json.loads(line)["query_id"] for line in open(f"{root}/data/prepared/queries.jsonl", encoding="utf-8")]
    sample = load_sample(qids)
    with open(a.dev_ids, newline="") as f:
        dev = {str(r["query_id"]).strip() for r in csv.DictReader(f)}
    s = {str(q) for q in sample}
    res = {"n_questions": len(qids), "sample_n": len(s), "seed": 1337,
           "in_development_150": len(s & dev), "held_out": len(s - dev), "sample_ids": [str(q) for q in sample]}
    json.dump(res, open(a.out, "w"), indent=1)
    print({k: v for k, v in res.items() if k != "sample_ids"})


if __name__ == "__main__":
    main()
