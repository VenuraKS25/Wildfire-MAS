# Retrieval depth sweep · planner qwen2.5:14b

701 test questions · example pool: dev

| k examples | CQ accuracy [95% CI] | intent accuracy | gold CQ among examples | p50 s | tokens/question |
|---|---|---|---|---|---|
| 1 | 0.571 [0.526-0.617] | 0.866 | 0.497 | 0.52 | 2319 |
| 3 | 0.592 [0.547-0.634] | 0.900 | 0.685 | 0.67 | 2381 |
| 5 | 0.636 [0.594-0.677] | 0.913 | 0.766 | 0.84 | 2437 |
| 8 | 0.675 [0.634-0.716] | 0.923 | 0.826 | 1.17 | 2532 |
| 15 | 0.685 [0.644-0.725] | 0.930 | 0.884 | 1.26 | 2744 |

More examples help only while they add new, relevant labels; past that point they add prompt tokens and latency. Report the k you use and why.
