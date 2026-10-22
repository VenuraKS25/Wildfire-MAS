# Resource use

GPU monitor: nvidia-smi · total wall time 4103.1 s

| system | questions | wall s | questions/hour | energy Wh | Wh/question | mean power W | peak GPU mem GB |
|---|---|---|---|---|---|---|---|
| mas | 120 | 618.0 | 699.0 | 43.02 | 0.359 | 250.6 | 10.88 |
| mas-no_iors | 120 | 581.8 | 742.5 | 39.83 | 0.332 | 247.8 | 10.88 |
| mas-no_crm | 120 | 598.5 | 721.8 | 41.68 | 0.347 | 251.3 | 10.88 |
| mas-no_ialt | 120 | 622.4 | 694.0 | 43.29 | 0.361 | 251.7 | 10.88 |
| mas-no_verifier | 120 | 487.6 | 886.0 | 32.4 | 0.27 | 240.1 | 10.88 |
| mas-no_filter | 120 | 639.7 | 675.3 | 44.26 | 0.369 | 249.9 | 10.88 |
| mas-no_rules | 120 | 553.5 | 780.5 | 38.24 | 0.319 | 249.1 | 10.88 |

| model loaded by Ollama | size in memory GB | of which on GPU GB |
|---|---|---|
| qwen2.5:14b-8k | 10.4 | 10.4 |
| bge-m3:latest | 0.66 | 0.66 |

If 'on GPU' is smaller than 'size in memory', part of the model ran on the CPU: its latency is not comparable with models that fit the GPU.

| model | download size GB |
|---|---|
| qwen2.5:14b-8k | 8.99 |
