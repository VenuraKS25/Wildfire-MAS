# Resource use

GPU monitor: nvidia-smi · total wall time 3304.5 s

| system | questions | wall s | questions/hour | energy Wh | Wh/question | mean power W | peak GPU mem GB |
|---|---|---|---|---|---|---|---|
| mas | 240 | 1361.4 | 634.7 | 95.16 | 0.397 | 251.7 | 10.88 |
| plain_rag | 240 | 364.9 | 2367.5 | 24.13 | 0.101 | 239.8 | 10.88 |
| single_agent | 240 | 1212.1 | 712.8 | 91.11 | 0.38 | 271.0 | 10.88 |
| llm_only | 240 | 364.4 | 2371.3 | 27.76 | 0.116 | 275.7 | 10.0 |

| model loaded by Ollama | size in memory GB | of which on GPU GB |
|---|---|---|
| qwen2.5:14b-8k | 10.4 | 10.4 |
| bge-m3:latest | 0.66 | 0.66 |

If 'on GPU' is smaller than 'size in memory', part of the model ran on the CPU: its latency is not comparable with models that fit the GPU.

| model | download size GB |
|---|---|
| qwen2.5:14b-8k | 8.99 |
