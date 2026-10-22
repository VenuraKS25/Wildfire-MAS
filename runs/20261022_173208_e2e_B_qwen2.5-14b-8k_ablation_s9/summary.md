# End-to-end evaluation, Part B

Answer model (all systems): qwen2.5:14b-8k · judge: gpt-oss:20b-8k (graded after the run)

120 questions × 7 systems · 'correct' = LLM judge grade correct

| system | correct | rule_check | hazard_recall | cited_hazard_recall | grounded_rate | intent_correct | p50 s | tool calls | LLM calls | tokens | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mas | 0.958 [0.917-0.992] | 0.871 [0.810-0.931] | 0.863 [0.795-0.926] | 0.947 [0.895-0.989] | 1.000 [1.000-1.000] | 0.817 [0.750-0.883] | 4.43 | 10.3 | 2.8 | 6845 | 0 |
| mas-no_iors | 0.967 [0.933-0.992] | 0.895 [0.833-0.947] | 0.874 [0.811-0.932] | 0.947 [0.895-0.989] | 1.000 [1.000-1.000] | 0.817 [0.750-0.883] | 4.36 | 9.6 | 2.6 | 6695 | 0 |
| mas-no_crm | 0.925 [0.875-0.967] | 0.949 [0.907-0.983] | 0.879 [0.816-0.937] | 0.947 [0.895-0.989] | 1.000 [1.000-1.000] | 0.817 [0.750-0.883] | 4.8 | 10.3 | 2.7 | 6791 | 0 |
| mas-no_ialt | 0.958 [0.917-0.992] | 0.886 [0.825-0.947] | 0.884 [0.821-0.942] | 0.947 [0.895-0.989] | 1.000 [1.000-1.000] | 0.817 [0.750-0.883] | 4.46 | 10.3 | 2.8 | 6853 | 0 |
| mas-no_verifier | 0.925 [0.875-0.967] | 0.896 [0.835-0.948] | 0.484 [0.395-0.574] | 0.411 [0.326-0.505] | 0.991 [0.974-1.000] | 0.817 [0.750-0.883] | 3.47 | 10.3 | 2.1 | 5144 | 0 |
| mas-no_filter | 0.800 [0.725-0.867] | 0.763 [0.686-0.839] | 0.889 [0.826-0.947] | 0.947 [0.895-0.989] | 1.000 [1.000-1.000] | 0.817 [0.750-0.883] | 4.55 | 10.1 | 2.8 | 7088 | 0 |
| mas-no_rules | 0.750 [0.667-0.825] | 0.690 [0.602-0.779] | 0.305 [0.226-0.389] | 0.000 [0.000-0.000] | 1.000 [1.000-1.000] | 0.817 [0.750-0.883] | 3.14 | 8.1 | 2.2 | 4790 | 0 |

McNemar (exact) on 'correct' vs mas:

- mas-no_iors: mas-only correct 2, mas-no_iors-only correct 3, p = 1.0000
- mas-no_crm: mas-only correct 5, mas-no_crm-only correct 1, p = 0.2188
- mas-no_ialt: mas-only correct 0, mas-no_ialt-only correct 0, p = 1.0000
- mas-no_verifier: mas-only correct 4, mas-no_verifier-only correct 0, p = 0.1250
- mas-no_filter: mas-only correct 21, mas-no_filter-only correct 2, p = 0.0001
- mas-no_rules: mas-only correct 25, mas-no_rules-only correct 0, p = 0.0000

## Correct by question type

| qtype | n | mas | mas-no_iors | mas-no_crm | mas-no_ialt | mas-no_verifier | mas-no_filter | mas-no_rules |
|---|---|---|---|---|---|---|---|---|
| L1 | 11 | 0.91 | 1.00 | 1.00 | 0.91 | 0.82 | 0.91 | 0.73 |
| L2 | 11 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.82 | 1.00 |
| L3 | 11 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.64 | 1.00 |
| L4 | 10 | 1.00 | 1.00 | 0.90 | 1.00 | 0.90 | 0.00 | 0.90 |
| L5 | 10 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.30 |
| L6 | 11 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| L7 | 10 | 1.00 | 0.90 | 0.70 | 1.00 | 1.00 | 0.90 | 0.80 |
| L8 | 10 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.30 |
| L9 | 11 | 0.82 | 0.73 | 0.73 | 0.82 | 0.64 | 0.64 | 0.36 |
| L10 | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| L11 | 10 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| L12 | 11 | 0.82 | 1.00 | 0.82 | 0.82 | 0.82 | 0.82 | 0.73 |

## Error attribution (first agent that went wrong, wrong answers only)

- mas: synthesizer 3, rules 2
- mas-no_iors: rules 2, synthesizer 2
- mas-no_crm: synthesizer 7, rules 2
- mas-no_ialt: synthesizer 3, rules 2
- mas-no_verifier: synthesizer 5, rules 3, synthesizer (hazard not cited) 1
- mas-no_filter: synthesizer 15, rules/filter (false alarm) 7, rules 2
- mas-no_rules: planner (plan misses risk) 23, synthesizer 4, rules 3

Judge grades: mas: correct 115, wrong 5; mas-no_iors: correct 116, wrong 3, partial 1; mas-no_crm: correct 111, wrong 5, partial 4; mas-no_ialt: correct 115, wrong 5; mas-no_verifier: correct 111, wrong 6, partial 3; mas-no_filter: correct 96, wrong 23, partial 1; mas-no_rules: correct 90, wrong 26, partial 4
