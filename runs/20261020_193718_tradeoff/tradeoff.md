# Accuracy vs latency (planner runs, metric `cq_correct`)

| model | n | cq_correct [95% CI] | p50 latency s | mean tokens | size GB |
|---|---|---|---|---|---|
| gpt-oss:20b | 483 | 0.714 [0.675-0.754] | 2.49 | 2807 | - |
| gemma4:12b | 483 | 0.710 [0.671-0.749] | 5.35 | 3749 | - |
| qwen3:8b | 483 | 0.683 [0.642-0.723] | 3.82 | 3040 | - |
| qwen2.5:14b | 483 | 0.679 [0.638-0.718] | 1.18 | 2532 | - |
| phi4:14b | 483 | 0.656 [0.615-0.698] | 1.19 | 2502 | - |
| deepseek-r1:14b | 483 | 0.640 [0.596-0.681] | 7.09 | 2897 | - |
| llama3.1:8b | 483 | 0.629 [0.584-0.673] | 0.69 | 2491 | - |
| qwen3:14b | 483 | 0.627 [0.584-0.671] | 6.78 | 3055 | - |

Upper-left is best (accurate and fast). Overlapping CI whiskers mean the difference may be noise; check the McNemar tests in the run summaries.
