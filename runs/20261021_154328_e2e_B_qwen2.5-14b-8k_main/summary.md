# End-to-end evaluation, Part B

Answer model (all systems): qwen2.5:14b-8k · judge: gpt-oss:20b-8k (graded after the run)

240 questions × 4 systems · 'correct' = LLM judge grade correct

| system | correct | rule_check | hazard_recall | cited_hazard_recall | grounded_rate | intent_correct | p50 s | tool calls | LLM calls | tokens | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mas | 0.604 [0.542-0.662] | 0.770 [0.709-0.822] | 0.868 [0.824-0.911] | 0.926 [0.889-0.963] | 1.000 [1.000-1.000] | 0.808 [0.758-0.858] | 5.29 | 8.3 | 2.4 | 5019 | 0 |
| plain_rag | 0.604 [0.542-0.667] | 0.604 [0.538-0.667] | 0.542 [0.479-0.603] | - | - | - | 1.43 | 3.1 | 1.0 | 1774 | 0 |
| single_agent | 0.692 [0.633-0.750] | 0.707 [0.646-0.764] | 0.487 [0.424-0.550] | - | - | - | 4.0 | 4.2 | 5.3 | 8138 | 0 |
| llm_only | 0.004 [0.000-0.013] | 0.346 [0.286-0.410] | 0.350 [0.292-0.408] | - | - | - | 1.02 | 0.0 | 1.0 | 165 | 0 |

McNemar (exact) on 'correct' vs mas:

- plain_rag: mas-only correct 65, plain_rag-only correct 65, p = 1.0000
- single_agent: mas-only correct 30, single_agent-only correct 51, p = 0.0257
- llm_only: mas-only correct 145, llm_only-only correct 1, p = 0.0000

## Correct by question type

| qtype | n | mas | plain_rag | single_agent | llm_only |
|---|---|---|---|---|---|
| L1 | 23 | 0.65 | 0.52 | 0.65 | 0.00 |
| L2 | 23 | 1.00 | 0.00 | 0.83 | 0.00 |
| L3 | 23 | 1.00 | 1.00 | 0.96 | 0.00 |
| L4 | 22 | 0.86 | 0.91 | 0.95 | 0.00 |
| L5 | 22 | 0.41 | 0.32 | 0.59 | 0.00 |
| L6 | 23 | 0.26 | 1.00 | 1.00 | 0.00 |
| L7 | 22 | 0.32 | 0.45 | 0.27 | 0.00 |
| L8 | 22 | 0.59 | 0.36 | 0.59 | 0.00 |
| L9 | 22 | 0.18 | 0.55 | 0.09 | 0.00 |
| L10 | 4 | 0.00 | 0.75 | 0.75 | 0.25 |
| L11 | 22 | 0.64 | 0.86 | 0.82 | 0.00 |
| L12 | 12 | 1.00 | 0.67 | 0.92 | 0.00 |

## Error attribution (first agent that went wrong, wrong answers only)

- mas: synthesizer 79, planner (plan misses risk) 9, rules 5, live_data (step failed) 2

## Most frequent step / tool errors (check these first: they are setup problems, not answers)

- 95 × single_agent · kg.run_rules: ToolError: kg.run_rules failed: Toolkit.kg_run_rules() got an unexpected keyword argument 'site'
- 30 × single_agent · kg.run_cq: ToolError: kg.run_cq failed: CQL04 missing parameters: ['site']
- 7 × single_agent · kg.run_cq: ToolError: kg.run_cq failed: invalid IRI parameter: 'Ratnapura'
- 6 × single_agent · kg.run_cq: ToolError: kg.run_cq failed: invalid IRI parameter: 'monaragala'
- 5 × single_agent · kg.run_cq: ToolError: kg.run_cq failed: invalid IRI parameter: 'Kandy'
- 5 × single_agent · firms.get_hotspots: ToolError: firms.get_hotspots failed: Toolkit.firms_get_hotspots() got an unexpected keyword argument 'category'
- 4 × single_agent · kg.run_cq: ToolError: kg.run_cq failed: invalid IRI parameter: 'Nuwara_Eliya'
- 4 × single_agent · kg.run_rules: ToolError: kg.run_rules failed: Toolkit.kg_run_rules() got an unexpected keyword argument 'lat'

Judge grades: mas: correct 145, wrong 59, partial 34, no_answer 2; plain_rag: correct 145, wrong 81, partial 14; single_agent: correct 166, wrong 65, no_answer 6, partial 3; llm_only: wrong 185, no_answer 54, correct 1
