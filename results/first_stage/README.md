# First-stage retrieval: where the search description's recall figures come from

The document REPL agent's search description (`agents/document_repl/src/tools.py`, carried into the paper's
replication package) tells the model: "the top-5 hold about 15% of the relevant documents (at least one of them 48%
of the time), the top-30 about 33% (74%), the top-50 about 39% (80%)". The patch that added them
(`agents/document_repl/original/FULLDOC/src/apply_design_g_patch.py`) names their source as `runs/first_stage_eval.json`
of the original research repository; that file was not preserved. This folder re-measures them.

Run on 2026-11-28 with [`agents/document_repl/src/eval_first_stage.py`](../../agents/document_repl/src/eval_first_stage.py)
(a port of the original script), against `retrieval_server.py` (Qwen3-Embedding-8B, exact cosine, index on CPU) on
one A100; 137 s; no model API calls. Each question, unchanged, is one query; scored against the BrowseComp-Plus
evidence labels (`qrel_evidence.json`, sha256 prefix db8c851d0888b3d2). Development questions: the 150 ids of the
replication package's `results/per_question/fd_dense_high150.csv`; the other 680 are the held-out questions.

| Dense, recall@k % (hit@k %) | top 5 | top 30 | top 50 |
|---|---|---|---|
| search description | 15 (48) | 33 (74) | 39 (80) |
| all 830 questions | 14.91 (48.2) | 32.74 (73.6) | 38.71 (79.9) |
| 150 development questions | 15.56 (49.3) | 33.84 (75.3) | 39.89 (80.7) |
| 680 held-out questions | 14.77 (47.9) | 32.49 (73.2) | 38.45 (79.7) |

Only the 830-question measurement rounds to all six figures, so they were measured on all 830 questions, held-out
questions included. On the development questions alone each figure differs by about one percentage point.
The query-length figures in the same description (6-12 versus 13-20 words) come from agent-issued queries and are
not re-measured here; the next section says which questions they come from.

Files: `first_stage_eval.json` (all systems, k = 5, 10, 20, 30, 50, three subsets; BM25 and reciprocal-rank-fusion rows
as in the original script), `first_stage_eval.log` (console output). No question or document text.

## Query-length figures: which questions (2026-11-29)

The search description also says that "queries of 6-12 words recover about 10% of the relevant documents in their
top-5; queries of 13-20 words about 15%". The patch that added this sentence
(`agents/document_repl/original/FULLDOC/src/apply_design_e_patch.py`, docstring item 1) gives its source: "2,500
agent-issued queries" (R@5 10% for queries of up to 12 words, 15% for 13-20 words and for the full question) from
runs on 100 questions. The original script that pooled these queries,
`agents/document_repl/original/FULLDOC_2026-11-29/FULLDOC/src/eval_first_stage_agentq.py`, reads the runs
`eval100_B_budget10` and `eval100_A_budget10`. Every eval100 run used "the same seed-1337 sample"
(`original/FULLDOC_2026-11-29/FULLDOC/src/eval100_e_run.sh`, header), drawn by `load_sample(100, 1337)` in
`original/FULLDOC/src/run_experiment.py`. Neither the runs nor the cached sample file were preserved.

[`query_length_sample.py`](query_length_sample.py) redraws the sample with the same code (ids only) and compares it
with the 150 development questions (`results/per_question/fd_dense_high150.csv` of the replication package):

| 100-question sample (seed 1337) | questions |
|---|---|
| in the 150 development questions | 19 |
| held out (the other 680) | 81 |

So the query-length figures, like the width figures above, were measured on questions that include held-out ones.
Output: `query_length_sample.json` (the 100 ids and the two counts). The agent queries themselves are not preserved,
so the figures cannot be re-measured.

