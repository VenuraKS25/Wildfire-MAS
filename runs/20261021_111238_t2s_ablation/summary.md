# Text-to-SPARQL step ablation

Ollama context window for qwen2.5:14b: 4096 · largest prompt ≈ 5137 tokens  
**WARNING: prompts larger than the window were cut by Ollama; set OLLAMA_CONTEXT_LENGTH=8192 and rerun.**

38 Part A KG questions (test) with data in GraphDB · SPARQL model qwen2.5:14b · hints from dev-split examples (k=8, 3 hints) · gold CQ among hints: 0.211

| configuration | exec rate | non-empty | result P | result R | result F1 | exact match | prompt tokens (mean / max) | share of window (max) | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| template_retrieval | 0.974 [0.921-1.000] | 0.974 [0.921-1.000] | 0.136 [0.050-0.240] | 0.147 [0.059-0.250] | 0.140 [0.053-0.243] | 0.105 [0.026-0.211] | 0 (no LLM) | - | 0.00 |
| template_planner | 0.947 [0.868-1.000] | 0.947 [0.868-1.000] | 0.713 [0.585-0.846] | 0.693 [0.564-0.827] | 0.700 [0.572-0.834] | 0.658 [0.526-0.816] | 2482 / 2518 | 31% | 1.21 |
| zero_shot | 0.974 [0.921-1.000] | 0.500 [0.342-0.658] | 0.068 [0.024-0.135] | 0.092 [0.056-0.131] | 0.054 [0.029-0.085] | 0.000 [0.000-0.000] | 3220 / 3356 | 41% | 1.02 |
| naive | 0.947 [0.868-1.000] | 0.526 [0.368-0.684] | 0.066 [0.016-0.137] | 0.061 [0.032-0.095] | 0.029 [0.015-0.045] | 0.000 [0.000-0.000] | 3992 / 4323 | 53% | 1.45 |
| plus | 0.789 [0.658-0.921] | 0.342 [0.184-0.500] | 0.216 [0.106-0.349] | 0.062 [0.032-0.095] | 0.079 [0.038-0.127] | 0.000 [0.000-0.000] | 4577 / 4928 | 60% | 3.79 |
| plus-no_bind | 0.789 [0.658-0.921] | 0.342 [0.184-0.500] | 0.165 [0.061-0.293] | 0.071 [0.035-0.112] | 0.065 [0.029-0.108] | 0.000 [0.000-0.000] | 4584 / 4928 | 60% | 3.79 |
| plus-no_schema | 0.868 [0.763-0.974] | 0.316 [0.184-0.474] | 0.264 [0.132-0.397] | 0.056 [0.027-0.089] | 0.089 [0.042-0.141] | 0.000 [0.000-0.000] | 4597 / 5137 | 63% | 3.79 |
| plus-no_template | 0.947 [0.868-1.000] | 0.553 [0.395-0.711] | 0.367 [0.226-0.519] | 0.092 [0.059-0.129] | 0.130 [0.079-0.189] | 0.000 [0.000-0.000] | 4346 / 4711 | 58% | 3.28 |
| plus-no_feedback | 0.789 [0.658-0.921] | 0.342 [0.184-0.500] | 0.216 [0.106-0.349] | 0.062 [0.032-0.095] | 0.079 [0.038-0.127] | 0.000 [0.000-0.000] | 4459 / 4850 | 59% | 2.92 |
| compact | 0.947 [0.868-1.000] | 0.263 [0.132-0.395] | 0.263 [0.132-0.395] | 0.070 [0.029-0.125] | 0.105 [0.048-0.173] | 0.000 [0.000-0.000] | 1216 / 1605 | 20% | 2.94 |
| compact-patch | 0.211 [0.105-0.342] | 0.053 [0.000-0.132] | 0.053 [0.000-0.132] | 0.012 [0.000-0.029] | 0.019 [0.000-0.047] | 0.000 [0.000-0.000] | 1479 / 2139 | 26% | 5.57 |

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
