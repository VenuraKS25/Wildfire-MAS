# Slot: planner

| model | intent_correct | cq_correct | route_correct | valid_json | gold_cq_in_examples | correct | p50 s | tokens/item |
|---|---|---|---|---|---|---|---|---|
| qwen2.5:14b | 0.934 [0.916-0.951] | 0.747 [0.707-0.786] | 0.974 [0.961-0.986] | 1.000 [1.000-1.000] | 0.798 [0.762-0.832] | 0.803 [0.773-0.830] | 1.174 | 2535.575 |
| gemma4:12b (best) | 0.914 [0.893-0.934] | 0.768 [0.729-0.804] | 0.937 [0.919-0.954] | 0.957 [0.942-0.971] | 0.794 [0.758-0.828] | 0.819 [0.790-0.846] | 5.326 | 3599.111 |

McNemar (exact) vs best, repeat 0:

- qwen2.5:14b: best-only correct 55, other-only correct 44, p = 0.3149
