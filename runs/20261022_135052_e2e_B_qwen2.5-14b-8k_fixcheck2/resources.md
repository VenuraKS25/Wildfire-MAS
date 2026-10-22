# Resource use

GPU monitor: nvidia-smi · total wall time 777.3 s

| system | questions | wall s | questions/hour | energy Wh | Wh/question | mean power W | peak GPU mem GB |
|---|---|---|---|---|---|---|---|
| mas | 112 | 776.7 | 519.1 | 55.19 | 0.493 | 256.4 | 10.88 |

| model loaded by Ollama | size in memory GB | of which on GPU GB |
|---|---|---|
| qwen2.5:14b-8k | 10.4 | 10.4 |
| bge-m3:latest | 0.66 | 0.66 |

If 'on GPU' is smaller than 'size in memory', part of the model ran on the CPU: its latency is not comparable with models that fit the GPU.

| model | download size GB |
|---|---|
| qwen2.5:14b-8k | 8.99 |
