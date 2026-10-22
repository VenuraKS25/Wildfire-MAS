# Slot: planner

| model | intent_correct | cq_correct | route_correct | valid_json | gold_cq_in_examples | correct | p50 s | tokens/item |
|---|---|---|---|---|---|---|---|---|
| qwen2.5:14b | 0.936 [0.917-0.953] | 0.693 [0.653-0.737] | 0.974 [0.963-0.986] | 1.000 [1.000-1.000] | 0.838 [0.806-0.868] | 0.765 [0.733-0.795] | 1.170 | 2530.927 |
| gemma4:12b (best) | 0.902 [0.879-0.923] | 0.721 [0.683-0.762] | 0.936 [0.916-0.953] | 0.959 [0.943-0.973] | 0.838 [0.806-0.868] | 0.783 [0.752-0.813] | 5.376 | 3652.987 |

McNemar (exact) vs best, repeat 0:

- qwen2.5:14b: best-only correct 55, other-only correct 42, p = 0.2229
