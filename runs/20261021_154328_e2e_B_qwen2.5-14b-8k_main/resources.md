# Resource use

GPU monitor: nvidia-smi · total wall time 3276.1 s

| system | questions | wall s | questions/hour | energy Wh | Wh/question | mean power W | peak GPU mem GB |
|---|---|---|---|---|---|---|---|
| mas | 240 | 1328.5 | 650.4 | 93.91 | 0.391 | 254.5 | 10.88 |
| plain_rag | 240 | 368.5 | 2344.4 | 24.46 | 0.102 | 240.5 | 10.88 |
| single_agent | 240 | 1203.7 | 717.8 | 90.11 | 0.375 | 269.9 | 10.88 |
| llm_only | 240 | 374.0 | 2310.3 | 28.02 | 0.117 | 272.4 | 10.0 |

| model loaded by Ollama | size in memory GB | of which on GPU GB |
|---|---|---|
| qwen2.5:14b-8k | 10.4 | 10.4 |
| bge-m3:latest | 0.66 | 0.66 |

If 'on GPU' is smaller than 'size in memory', part of the model ran on the CPU: its latency is not comparable with models that fit the GPU.

| model | download size GB |
|---|---|
| qwen2.5:14b-8k | 8.99 |
