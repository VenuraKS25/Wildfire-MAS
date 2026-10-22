# End-to-end evaluation, Part B

Answer model (all systems): qwen2.5:14b-8k · judge: gpt-oss:20b-8k (graded after the run)

240 questions × 4 systems · 'correct' = LLM judge grade correct

| system | correct | rule_check | hazard_recall | cited_hazard_recall | grounded_rate | intent_correct | p50 s | tool calls | LLM calls | tokens | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mas | 0.925 [0.892-0.958] | 0.881 [0.843-0.923] | 0.874 [0.824-0.918] | 0.940 [0.901-0.973] | 1.000 [1.000-1.000] | 0.817 [0.767-0.867] | 4.71 | 10.4 | 2.8 | 6866 | 0 |
| plain_rag | 0.583 [0.521-0.650] | 0.652 [0.589-0.714] | 0.475 [0.412-0.536] | - | - | - | 1.41 | 3.1 | 1.0 | 1767 | 0 |
| single_agent | 0.650 [0.592-0.708] | 0.712 [0.653-0.770] | 0.357 [0.297-0.415] | - | - | - | 4.31 | 4.2 | 5.3 | 8273 | 0 |
| llm_only | 0.008 [0.000-0.021] | 0.322 [0.262-0.383] | 0.379 [0.319-0.440] | - | - | - | 0.98 | 0.0 | 1.0 | 162 | 0 |

McNemar (exact) on 'correct' vs mas:

- plain_rag: mas-only correct 93, plain_rag-only correct 11, p = 0.0000
- single_agent: mas-only correct 72, single_agent-only correct 6, p = 0.0000
- llm_only: mas-only correct 220, llm_only-only correct 0, p = 0.0000

## Correct by question type

| qtype | n | mas | plain_rag | single_agent | llm_only |
|---|---|---|---|---|---|
| L1 | 22 | 0.86 | 0.45 | 0.64 | 0.00 |
| L2 | 22 | 1.00 | 0.05 | 0.86 | 0.00 |
| L3 | 22 | 1.00 | 1.00 | 0.91 | 0.00 |
| L4 | 21 | 0.95 | 0.81 | 0.90 | 0.00 |
| L5 | 21 | 1.00 | 0.38 | 0.48 | 0.00 |
| L6 | 22 | 1.00 | 1.00 | 1.00 | 0.00 |
| L7 | 21 | 1.00 | 0.43 | 0.38 | 0.00 |
| L8 | 21 | 0.95 | 0.24 | 0.52 | 0.00 |
| L9 | 22 | 0.82 | 0.32 | 0.05 | 0.00 |
| L10 | 4 | 1.00 | 0.75 | 0.75 | 0.50 |
| L11 | 21 | 1.00 | 0.95 | 0.86 | 0.00 |
| L12 | 21 | 0.57 | 0.76 | 0.52 | 0.00 |

## Error attribution (first agent that went wrong, wrong answers only)

- mas: synthesizer 10, rules 7, rules/filter (false alarm) 1

## Most frequent step / tool errors (check these first: they are setup problems, not answers)

- 87 × single_agent · kg.run_rules: ToolError: kg.run_rules failed: Toolkit.kg_run_rules() got an unexpected keyword argument 'site'
- 32 × single_agent · kg.run_cq: ToolError: kg.run_cq failed: CQL04 missing parameters: ['site']
- 10 × single_agent · firms.get_hotspots: ToolError: firms.get_hotspots failed: Toolkit.firms_get_hotspots() got an unexpected keyword argument 'category'
- 8 × single_agent · kg.run_cq: ToolError: kg.run_cq failed: invalid IRI parameter: 'Kandy'
- 7 × single_agent · kg.run_cq: ToolError: kg.run_cq failed: invalid IRI parameter: 'monaragala'
- 6 × single_agent · kg.run_cq: ToolError: kg.run_cq failed: invalid IRI parameter: 'Kurunegala'
- 3 × single_agent · kg.run_cq: ToolError: kg.run_cq failed: invalid IRI parameter: 'sigiriya'
- 3 × single_agent · kg.run_cq: ToolError: kg.run_cq failed: invalid IRI parameter: 'Hambantota'

Judge grades: mas: correct 222, wrong 16, partial 2; plain_rag: correct 140, wrong 89, partial 11; single_agent: correct 156, wrong 72, partial 10, no_answer 2; llm_only: wrong 200, no_answer 37, correct 2, partial 1
