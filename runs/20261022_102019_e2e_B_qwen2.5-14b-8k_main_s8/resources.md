# Resource use

GPU monitor: nvidia-smi · total wall time 3157.6 s

| system | questions | wall s | questions/hour | energy Wh | Wh/question | mean power W | peak GPU mem GB |
|---|---|---|---|---|---|---|---|
| mas | 240 | 1284.3 | 672.8 | 89.47 | 0.373 | 251.3 | 10.88 |
| plain_rag | 240 | 359.2 | 2405.6 | 23.45 | 0.098 | 237.0 | 10.88 |
| single_agent | 240 | 1145.8 | 754.1 | 86.29 | 0.36 | 271.2 | 10.88 |
| llm_only | 240 | 366.3 | 2359.0 | 26.95 | 0.112 | 266.3 | 10.0 |

| model loaded by Ollama | size in memory GB | of which on GPU GB |
|---|---|---|
| qwen2.5:14b-8k | 10.4 | 10.4 |
| bge-m3:latest | 0.66 | 0.66 |

If 'on GPU' is smaller than 'size in memory', part of the model ran on the CPU: its latency is not comparable with models that fit the GPU.

| model | download size GB |
|---|---|
| qwen2.5:14b-8k | 8.99 |
