# End-to-end evaluation, Part B

Answer model (all systems): qwen2.5:14b-8k · judge: gpt-oss:20b-8k (graded after the run)

240 questions × 4 systems · 'correct' = LLM judge grade correct

| system | correct | rule_check | hazard_recall | cited_hazard_recall | grounded_rate | intent_correct | p50 s | tool calls | LLM calls | tokens | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mas | 0.825 [0.775-0.871] | 0.870 [0.827-0.913] | 0.832 [0.780-0.883] | 0.918 [0.880-0.957] | 1.000 [1.000-1.000] | 0.804 [0.750-0.850] | 4.35 | 10.4 | 2.7 | 6621 | 0 |
| plain_rag | 0.567 [0.504-0.629] | 0.599 [0.529-0.661] | 0.486 [0.421-0.549] | - | - | - | 1.42 | 3.1 | 1.0 | 1764 | 0 |
| single_agent | 0.692 [0.633-0.750] | 0.719 [0.661-0.778] | 0.383 [0.326-0.440] | - | - | - | 3.84 | 4.1 | 5.2 | 7651 | 0 |
| llm_only | 0.004 [0.000-0.013] | 0.351 [0.288-0.414] | 0.367 [0.304-0.429] | - | - | - | 0.98 | 0.0 | 1.0 | 162 | 0 |

McNemar (exact) on 'correct' vs mas:

- plain_rag: mas-only correct 83, plain_rag-only correct 21, p = 0.0000
- single_agent: mas-only correct 43, single_agent-only correct 11, p = 0.0000
- llm_only: mas-only correct 197, llm_only-only correct 0, p = 0.0000

## Correct by question type

| qtype | n | mas | plain_rag | single_agent | llm_only |
|---|---|---|---|---|---|
| L1 | 23 | 0.74 | 0.61 | 0.70 | 0.00 |
| L2 | 22 | 1.00 | 0.00 | 0.91 | 0.00 |
| L3 | 22 | 1.00 | 0.95 | 1.00 | 0.00 |
| L4 | 22 | 1.00 | 0.77 | 0.82 | 0.00 |
| L5 | 22 | 1.00 | 0.23 | 0.45 | 0.00 |
| L6 | 22 | 0.77 | 1.00 | 1.00 | 0.00 |
| L7 | 22 | 0.86 | 0.36 | 0.14 | 0.00 |
| L8 | 22 | 0.50 | 0.09 | 0.50 | 0.00 |
| L9 | 22 | 0.32 | 0.45 | 0.23 | 0.00 |
| L10 | 4 | 1.00 | 0.75 | 1.00 | 0.25 |
| L11 | 22 | 1.00 | 0.95 | 0.95 | 0.00 |
| L12 | 15 | 0.87 | 0.87 | 0.93 | 0.00 |

## Error attribution (first agent that went wrong, wrong answers only)

- mas: synthesizer 27, rules 15

## Most frequent step / tool errors (check these first: they are setup problems, not answers)

- 112 × single_agent · kg.run_rules: ToolError: kg.run_rules failed: Toolkit.kg_run_rules() got an unexpected keyword argument 'site'
- 21 × single_agent · kg.run_rules: ToolError: kg.run_rules failed: Toolkit.kg_run_rules() got an unexpected keyword argument 'params'
- 18 × single_agent · kg.run_cq: ToolError: kg.run_cq failed: CQL04 missing parameters: ['site']
- 7 × single_agent · cql07: ToolError: cql07 failed: unknown tool cql07
- 6 × single_agent · kg.run_cq: ToolError: kg.run_cq failed: invalid IRI parameter: 'monaragala'
- 4 × single_agent · kg.run_cq: ToolError: kg.run_cq failed: invalid IRI parameter: 'Ratnapura'
- 3 × single_agent · kg.run_cq: ToolError: kg.run_cq failed: invalid IRI parameter: 'Badulla'
- 3 × single_agent · kg.run_cq: ToolError: kg.run_cq failed: invalid IRI parameter: 'Kurunegala'

Judge grades: mas: correct 198, wrong 24, partial 18; plain_rag: correct 136, wrong 97, partial 7; single_agent: correct 166, wrong 70, no_answer 2, partial 2; llm_only: wrong 186, no_answer 48, partial 5, correct 1
