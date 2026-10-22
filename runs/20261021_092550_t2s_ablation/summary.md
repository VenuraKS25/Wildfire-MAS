# Text-to-SPARQL step ablation

38 Part A KG questions (test) with data in GraphDB · SPARQL model qwen2.5:14b · hints from dev-split examples (k=8, 3 hints) · gold CQ among hints: 0.211

| configuration | exec rate | non-empty | result P | result R | result F1 | exact match | prompt tokens (mean / max) | share of window (max) | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| template_retrieval | 0.974 [0.921-1.000] | 0.974 [0.921-1.000] | 0.136 [0.050-0.240] | 0.147 [0.059-0.250] | 0.140 [0.053-0.243] | 0.105 [0.026-0.211] | 0 (no LLM) | - | 0.00 |
| template_planner | 0.974 [0.921-1.000] | 0.974 [0.921-1.000] | 0.739 [0.610-0.862] | 0.720 [0.584-0.847] | 0.726 [0.594-0.852] | 0.684 [0.526-0.816] | - | - | 1.20 |
| zero_shot | 0.947 [0.868-1.000] | 0.500 [0.342-0.658] | 0.055 [0.019-0.118] | 0.099 [0.057-0.144] | 0.059 [0.027-0.106] | 0.000 [0.000-0.000] | 3214 / 3381 | 41% | 1.02 |
| naive | 0.868 [0.763-0.974] | 0.474 [0.316-0.632] | 0.054 [0.010-0.120] | 0.051 [0.023-0.082] | 0.027 [0.012-0.044] | 0.000 [0.000-0.000] | 3998 / 4850 | 59% | 1.78 |
| plus | 0.737 [0.605-0.868] | 0.263 [0.132-0.421] | 0.214 [0.105-0.346] | 0.035 [0.015-0.059] | 0.055 [0.023-0.093] | 0.000 [0.000-0.000] | 4560 / 5678 | 69% | 3.96 |
| plus-no_bind | 0.737 [0.605-0.868] | 0.289 [0.158-0.447] | 0.084 [0.008-0.186] | 0.045 [0.019-0.076] | 0.034 [0.008-0.068] | 0.000 [0.000-0.000] | 4569 / 5678 | 69% | 3.93 |
| plus-no_schema | 0.789 [0.658-0.921] | 0.342 [0.211-0.500] | 0.265 [0.133-0.398] | 0.063 [0.031-0.104] | 0.084 [0.038-0.138] | 0.000 [0.000-0.000] | 4623 / 5665 | 69% | 3.52 |
| plus-no_template | 0.947 [0.868-1.000] | 0.553 [0.395-0.711] | 0.384 [0.245-0.538] | 0.104 [0.067-0.145] | 0.145 [0.090-0.206] | 0.000 [0.000-0.000] | 4348 / 5252 | 64% | 2.88 |
| plus-no_feedback | 0.737 [0.605-0.868] | 0.263 [0.132-0.421] | 0.188 [0.080-0.319] | 0.035 [0.015-0.059] | 0.052 [0.021-0.089] | 0.000 [0.000-0.000] | 4444 / 5678 | 69% | 2.75 |
| compact | 0.868 [0.737-0.974] | 0.237 [0.105-0.395] | 0.036 [0.000-0.098] | 0.010 [0.002-0.021] | 0.010 [0.000-0.025] | 0.000 [0.000-0.000] | 1127 / 1449 | 18% | 2.96 |
| compact-patch | 0.605 [0.447-0.763] | 0.263 [0.132-0.421] | 0.027 [0.000-0.081] | 0.010 [0.002-0.021] | 0.007 [0.000-0.019] | 0.000 [0.000-0.000] | 1262 / 1694 | 21% | 4.90 |

McNemar on exact match vs plus (the full method):

- template_retrieval: plus-only exact 0, template_retrieval-only exact 4, p = 0.1250
- template_planner: plus-only exact 0, template_planner-only exact 26, p = 0.0000
- zero_shot: plus-only exact 0, zero_shot-only exact 0, p = 1.0000
- naive: plus-only exact 0, naive-only exact 0, p = 1.0000
- plus-no_bind: plus-only exact 0, plus-no_bind-only exact 0, p = 1.0000
- plus-no_schema: plus-only exact 0, plus-no_schema-only exact 0, p = 1.0000
- plus-no_template: plus-only exact 0, plus-no_template-only exact 0, p = 1.0000
- plus-no_feedback: plus-only exact 0, plus-no_feedback-only exact 0, p = 1.0000
- compact: plus-only exact 0, compact-only exact 0, p = 1.0000
- compact-patch: plus-only exact 0, compact-patch-only exact 0, p = 1.0000

Token estimator check (compact runs): Ollama's real prompt count = 0.92 × the estimate (n = 76); below 1 means the estimate is on the safe side.

A step matters when switching it off lowers result F1 / exact match. zero_shot vs naive is the effect of retrieved examples (prompting with retrieval); naive vs plus is the effect of the four plus steps together; hint_hit is how often retrieval found the right CQ at all.
