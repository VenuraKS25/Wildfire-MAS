# Slot: planner

| model | intent_correct | cq_correct | route_correct | valid_json | gold_cq_in_examples | correct | p50 s | tokens/item |
|---|---|---|---|---|---|---|---|---|
| qwen2.5:14b | 0.950 [0.933-0.966] | 0.730 [0.691-0.767] | 0.973 [0.960-0.984] | 1.000 [1.000-1.000] | 0.836 [0.804-0.867] | 0.790 [0.760-0.820] | 1.170 | 2534.451 |
| gemma4:12b (best) | 0.906 [0.883-0.927] | 0.763 [0.726-0.798] | 0.930 [0.910-0.948] | 0.950 [0.933-0.966] | 0.836 [0.804-0.867] | 0.808 [0.778-0.837] | 5.325 | 3664.365 |

McNemar (exact) vs best, repeat 0:

- qwen2.5:14b: best-only correct 55, other-only correct 42, p = 0.2229
