# Text-to-SPARQL step ablation

Ollama context window for qwen2.5:14b-8k: 8192 · largest prompt ≈ 5215 tokens

38 Part A KG questions (test) with data in GraphDB · SPARQL model qwen2.5:14b-8k · hints from dev-split examples (k=8, 3 hints) · gold CQ among hints: 0.211

| configuration | exec rate | non-empty | result P | result R | result F1 | exact match | prompt tokens (mean / max) | share of window (max) | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| template_retrieval | 0.974 [0.921-1.000] | 0.974 [0.921-1.000] | 0.136 [0.049-0.245] | 0.147 [0.057-0.254] | 0.140 [0.052-0.248] | 0.105 [0.026-0.211] | 0 (no LLM) | - | 0.00 |
| template_planner | 0.947 [0.868-1.000] | 0.947 [0.868-1.000] | 0.713 [0.574-0.841] | 0.693 [0.546-0.826] | 0.700 [0.555-0.832] | 0.658 [0.500-0.816] | 2482 / 2518 | 31% | 1.19 |
| zero_shot | 0.947 [0.868-1.000] | 0.474 [0.316-0.632] | 0.068 [0.023-0.132] | 0.089 [0.053-0.132] | 0.053 [0.028-0.082] | 0.000 [0.000-0.000] | 3214 / 3317 | 40% | 0.99 |
| naive | 0.947 [0.868-1.000] | 0.553 [0.395-0.711] | 0.066 [0.016-0.133] | 0.062 [0.033-0.097] | 0.029 [0.015-0.045] | 0.000 [0.000-0.000] | 3988 / 4323 | 53% | 1.43 |
| plus | 0.974 [0.921-1.000] | 0.289 [0.158-0.447] | 0.195 [0.082-0.325] | 0.053 [0.026-0.083] | 0.068 [0.030-0.111] | 0.000 [0.000-0.000] | 4645 / 5215 | 64% | 4.24 |
| plus-no_bind | 0.974 [0.921-1.000] | 0.316 [0.158-0.474] | 0.115 [0.032-0.221] | 0.070 [0.033-0.111] | 0.054 [0.018-0.094] | 0.000 [0.000-0.000] | 4650 / 5215 | 64% | 4.06 |
| plus-no_schema | 0.921 [0.842-1.000] | 0.263 [0.132-0.421] | 0.215 [0.085-0.348] | 0.045 [0.019-0.074] | 0.069 [0.028-0.115] | 0.000 [0.000-0.000] | 4629 / 5214 | 64% | 4.15 |
| plus-no_template | 0.921 [0.816-1.000] | 0.526 [0.368-0.684] | 0.412 [0.263-0.561] | 0.077 [0.045-0.112] | 0.126 [0.075-0.181] | 0.000 [0.000-0.000] | 4346 / 4690 | 57% | 2.66 |
| plus-no_feedback | 0.974 [0.921-1.000] | 0.342 [0.184-0.500] | 0.248 [0.117-0.383] | 0.066 [0.036-0.098] | 0.088 [0.044-0.135] | 0.000 [0.000-0.000] | 4517 / 5112 | 62% | 2.26 |
| compact | 0.895 [0.789-0.974] | 0.263 [0.132-0.395] | 0.263 [0.132-0.395] | 0.070 [0.031-0.120] | 0.105 [0.048-0.170] | 0.000 [0.000-0.000] | 1213 / 1605 | 20% | 2.95 |
| compact-patch | 0.342 [0.184-0.500] | 0.026 [0.000-0.079] | 0.026 [0.000-0.079] | 0.005 [0.000-0.014] | 0.008 [0.000-0.024] | 0.000 [0.000-0.000] | 1482 / 2162 | 26% | 5.12 |

McNemar on exact match vs plus (the full method):

- template_retrieval: plus-only exact 0, template_retrieval-only exact 4, p = 0.1250
- template_planner: plus-only exact 0, template_planner-only exact 25, p = 0.0000
- zero_shot: plus-only exact 0, zero_shot-only exact 0, p = 1.0000
- naive: plus-only exact 0, naive-only exact 0, p = 1.0000
- plus-no_bind: plus-only exact 0, plus-no_bind-only exact 0, p = 1.0000
- plus-no_schema: plus-only exact 0, plus-no_schema-only exact 0, p = 1.0000
- plus-no_template: plus-only exact 0, plus-no_template-only exact 0, p = 1.0000
- plus-no_feedback: plus-only exact 0, plus-no_feedback-only exact 0, p = 1.0000
- compact: plus-only exact 0, compact-only exact 0, p = 1.0000
- compact-patch: plus-only exact 0, compact-patch-only exact 0, p = 1.0000

Token estimator check (compact runs): Ollama's real prompt count = 0.90 × the estimate (n = 76); below 1 means the estimate is on the safe side.

A step matters when switching it off lowers result F1 / exact match. zero_shot vs naive is the effect of retrieved examples (prompting with retrieval); naive vs plus is the effect of the four plus steps together; hint_hit is how often retrieval found the right CQ at all.
