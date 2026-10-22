# Text-to-SPARQL step ablation

Ollama context window for qwen2.5:14b-8k: 8192 · largest prompt ≈ 5293 tokens

38 Part A KG questions (test) with data in GraphDB · SPARQL model qwen2.5:14b-8k · hints from dev-split examples (k=8, 3 hints) · gold CQ among hints: 0.211

| configuration | gold CQ in hints | exec rate | non-empty | result P | result R | result F1 | exact match | prompt tokens (mean / max) | share of window (max) | p50 s |
|---|---|---|---|---|---|---|---|---|---|---|
| template_planner | - | 0.947 [0.868-1.000] | 0.947 [0.868-1.000] | 0.713 [0.574-0.841] | 0.693 [0.546-0.826] | 0.700 [0.555-0.832] | 0.658 [0.500-0.816] | 2482 / 2518 | 31% | 1.19 |
| plus | 0.21 | 0.974 [0.921-1.000] | 0.289 [0.158-0.447] | 0.195 [0.082-0.325] | 0.053 [0.026-0.083] | 0.068 [0.030-0.111] | 0.000 [0.000-0.000] | 4644 / 5215 | 64% | 4.22 |
| compact | 0.21 | 0.895 [0.789-0.974] | 0.263 [0.132-0.395] | 0.263 [0.132-0.395] | 0.070 [0.031-0.120] | 0.105 [0.048-0.170] | 0.000 [0.000-0.000] | 1213 / 1605 | 20% | 2.96 |
| plus-planner_hint | 0.66 | 0.974 [0.921-1.000] | 0.500 [0.342-0.658] | 0.420 [0.270-0.567] | 0.128 [0.078-0.178] | 0.186 [0.114-0.260] | 0.000 [0.000-0.000] | 4678 / 5293 | 65% | 3.27 |
| compact-planner_hint | 0.66 | 0.789 [0.658-0.921] | 0.395 [0.237-0.553] | 0.377 [0.228-0.535] | 0.096 [0.047-0.156] | 0.141 [0.077-0.218] | 0.000 [0.000-0.000] | 1223 / 1855 | 23% | 2.75 |
| plus-oracle_hint | 1.00 | 0.947 [0.868-1.000] | 0.526 [0.368-0.684] | 0.461 [0.316-0.618] | 0.144 [0.087-0.204] | 0.211 [0.131-0.292] | 0.000 [0.000-0.000] | 4661 / 5040 | 62% | 3.25 |
| compact-oracle_hint | 1.00 | 0.895 [0.789-0.974] | 0.500 [0.342-0.658] | 0.500 [0.342-0.658] | 0.120 [0.066-0.181] | 0.179 [0.107-0.256] | 0.000 [0.000-0.000] | 1222 / 1855 | 23% | 3.13 |

McNemar on exact match vs plus (the full method):

- template_planner: plus-only exact 0, template_planner-only exact 25, p = 0.0000
- compact: plus-only exact 0, compact-only exact 0, p = 1.0000
- plus-planner_hint: plus-only exact 0, plus-planner_hint-only exact 0, p = 1.0000
- compact-planner_hint: plus-only exact 0, compact-planner_hint-only exact 0, p = 1.0000
- plus-oracle_hint: plus-only exact 0, plus-oracle_hint-only exact 0, p = 1.0000
- compact-oracle_hint: plus-only exact 0, compact-oracle_hint-only exact 0, p = 1.0000

Token estimator check (compact runs): Ollama's real prompt count = 0.92 × the estimate (n = 114); below 1 means the estimate is on the safe side.

A step matters when switching it off lowers result F1 / exact match. zero_shot vs naive is the effect of retrieved examples (prompting with retrieval); naive vs plus is the effect of the four plus steps together; hint_hit is how often retrieval found the right CQ at all.
