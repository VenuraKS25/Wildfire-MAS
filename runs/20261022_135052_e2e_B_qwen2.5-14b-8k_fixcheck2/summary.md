# End-to-end evaluation, Part B

Answer model (all systems): qwen2.5:14b-8k · judge: gpt-oss:20b-8k (graded after the run)

112 questions × 1 systems · 'correct' = LLM judge grade correct

| system | correct | rule_check | hazard_recall | cited_hazard_recall | grounded_rate | intent_correct | p50 s | tool calls | LLM calls | tokens | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mas | 0.982 [0.955-1.000] | 0.866 [0.804-0.929] | 0.983 [0.954-1.000] | 0.989 [0.966-1.000] | 1.000 [1.000-1.000] | 0.804 [0.723-0.875] | 6.44 | 10.8 | 3.2 | 7694 | 0 |

## Correct by question type

| qtype | n | mas |
|---|---|---|
| L6 | 23 | 0.96 |
| L7 | 22 | 1.00 |
| L8 | 22 | 1.00 |
| L9 | 23 | 0.96 |
| L11 | 22 | 1.00 |

## Error attribution (first agent that went wrong, wrong answers only)

- mas: synthesizer 1, rules 1

Judge grades: mas: correct 110, wrong 2
