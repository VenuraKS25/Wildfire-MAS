# End-to-end evaluation, Part B

Answer model (all systems): qwen2.5:14b-8k · judge: gpt-oss:20b-8k (graded after the run)

140 questions × 1 systems · 'correct' = LLM judge grade correct

| system | correct | rule_check | hazard_recall | cited_hazard_recall | grounded_rate | intent_correct | p50 s | tool calls | LLM calls | tokens | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mas | 0.771 [0.700-0.836] | 0.826 [0.761-0.884] | 0.858 [0.796-0.920] | 0.903 [0.841-0.956] | 1.000 [1.000-1.000] | 0.664 [0.586-0.736] | 5.42 | 10.3 | 3.0 | 7221 | 0 |

## Correct by question type

| qtype | n | mas |
|---|---|---|
| L5 | 23 | 1.00 |
| L6 | 23 | 0.78 |
| L7 | 23 | 0.91 |
| L8 | 22 | 0.55 |
| L9 | 23 | 0.39 |
| L10 | 4 | 1.00 |
| L11 | 22 | 0.95 |

## Error attribution (first agent that went wrong, wrong answers only)

- mas: synthesizer 21, rules 11

Judge grades: mas: correct 108, wrong 17, partial 15
