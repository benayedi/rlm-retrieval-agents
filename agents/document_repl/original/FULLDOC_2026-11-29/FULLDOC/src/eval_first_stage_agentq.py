"""First-stage comparison on AGENT-ISSUED queries, not raw questions.

The raw-question eval is the wrong distribution for BM25: BrowseComp questions
are long and obfuscated. Agents write short, entity- and date-specific queries —
the case lexical matching is built for (Meng et al.; Sail's hybrid row). Every
query the soft-budget agents actually issued is in the run files' search_log,
tied to a question with known evidence. Score each against its question's
evidence set: dense vs BM25 vs RRF hybrid, per query and pooled per question.
"""

import glob
import json
import sys
import time
import urllib.request

import bm25s
import Stemmer

sys.path.insert(0, "/home/extstu_00/suprlm/src")
from hybrid import rrf  # noqa: E402

ROOT = "/home/extstu_00/suprlm"
KS = [5, 10, 30]
DEPTH = 90


def post(payload):
    r = urllib.request.Request("http://127.0.0.1:8765/search", data=json.dumps(payload).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=120) as x:
        return json.load(x)["results"]


def main():
    ev = json.load(open(f"{ROOT}/data/prepared/qrel_evidence.json"))
    idx = bm25s.BM25.load(f"{ROOT}/data/indexes/bm25s", mmap=True)
    docids = json.load(open(f"{ROOT}/data/indexes/bm25s/docids.json"))
    st = Stemmer.Stemmer("english")

    # (question_id, agent query) pairs from both soft-budget runs, de-duplicated
    pairs, seen = [], set()
    for d in ("eval100_B_budget10", "eval100_A_budget10"):
        for f in glob.glob(f"{ROOT}/runs/{d}/*.json"):
            if f.endswith("_summary.json"):
                continue
            r = json.load(open(f))
            for s in r.get("search_log", []):
                key = (r["query_id"], s["query"].strip())
                if key not in seen and ev.get(r["query_id"]):
                    seen.add(key); pairs.append(key)
    print(f"{len(pairs)} unique agent-issued queries over {len({q for q, _ in pairs})} questions")

    systems = {"dense": [], "bm25": [], "hybrid": [], "hybrid_0.7d": []}
    per_q = {n: {} for n in systems}  # pooled docids per question, per system
    t0 = time.time()
    for i, (qid, q) in enumerate(pairs):
        rel = set(ev[qid])
        dense = [x["docid"] for x in post({"query": q, "k": DEPTH, "mode": "ids", "untagged_ok": True})]
        qt = bm25s.tokenize([q], stopwords="en", stemmer=st, show_progress=False)
        res, _ = idx.retrieve(qt, k=DEPTH, show_progress=False)
        bm = [docids[int(j)] for j in res[0]]
        ranks = {
            "dense": dense, "bm25": bm,
            "hybrid": [d for d, _ in rrf([dense, bm])],
            "hybrid_0.7d": [d for d, _ in rrf([dense, bm], weights=[0.7, 0.3])],
        }
        for n, rk in ranks.items():
            systems[n].append({k: len(set(rk[:k]) & rel) / len(rel) for k in KS} | {f"hit{k}": bool(set(rk[:k]) & rel) for k in KS})
            per_q[n].setdefault(qid, set()).update(rk[:30])
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(pairs)}  {time.time() - t0:.0f}s", flush=True)

    n = len(pairs)
    print(f"\nPER AGENT QUERY — evidence recall@k of a single search (n={n})")
    print(f"{'system':12s}" + "".join(f"{'R@%d' % k:>9s}" for k in KS) + "".join(f"{'hit@%d' % k:>9s}" for k in KS))
    for name, rows in systems.items():
        print(f"{name:12s}" + "".join(f"{100 * sum(r[k] for r in rows) / n:8.2f}%" for k in KS)
              + "".join(f"{100 * sum(r[f'hit{k}'] for r in rows) / n:8.1f}%" for k in KS))

    print(f"\nPER QUESTION — recall of the UNION of every agent query's top-30 (what the run actually gathered)")
    for name in systems:
        vals = [len(per_q[name][qid] & set(ev[qid])) / len(ev[qid]) for qid in per_q[name]]
        print(f"{name:12s}  pooled recall@30 = {100 * sum(vals) / len(vals):6.2f}%   over {len(vals)} questions")

    # complementarity on agent queries
    ob = od = both = 0
    for i, (qid, q) in enumerate(pairs):
        pass
    json.dump({n: {"per_query_mean": {k: sum(r[k] for r in rows) / len(rows) for k in KS}} for n, rows in systems.items()},
              open(f"{ROOT}/runs/first_stage_eval_agentq.json", "w"), indent=2)
    print(f"\nwrote runs/first_stage_eval_agentq.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
