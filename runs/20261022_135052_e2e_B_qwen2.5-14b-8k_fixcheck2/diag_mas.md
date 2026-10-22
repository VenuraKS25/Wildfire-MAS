# MAS diagnosis: 20261022_135052_e2e_B_qwen2.5-14b-8k_fixcheck2

| qtype | n | correct | partial | wrong | no_answer | rule_check ok | intent ok | top attribution |
|---|---|---|---|---|---|---|---|---|
| L6 | 23 | 22 | 0 | 1 | 0 | 20 | 23 | synthesizer 1 |
| L7 | 22 | 22 | 0 | 0 | 0 | 22 | 22 | - |
| L8 | 22 | 22 | 0 | 0 | 0 | 22 | 0 | - |
| L9 | 23 | 22 | 0 | 1 | 0 | 22 | 23 | rules 1 |
| L11 | 22 | 22 | 0 | 0 | 0 | 11 | 22 | - |

## L8: 0 not correct


## L9: 1 not correct

**B-Q0655** · What hazards should crews at Sigiriya expect, and what should they do?
- reference: Hazards: satellite data conflicting with the image, with matching actions.
- judge: wrong · The answer incorrectly states there are no hazards, while the reference indicates hazards exist due to conflicting satellite data and matching actions. · rule_check False
- intent: hazard_advice (gold hazard_advice) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['rag', None]]
- failed steps: none · issues: 
- live evidence: [{'total': 1, 'likely_wildfire': 1, 'by_category': {'likely_vegetation_fire': 1}, '_radius_km': 25.0}]
- risk notes: ["rules derived {'R10_event': 1, 'R12': 1}; 0 relevant to this request", 'hazards for other sites (not used): R12 SatelliteSceneConflict site=None']
- MAS answer: **Answer** Crews at Sigiriya should expect no wildfire hazards based on the current evidence. **Hazards** No SAFETY-CRITICAL hazards are present.


## L6: 1 not correct

**B-Q0507** · What is the fire danger level at Anuradhapura today?
- reference: The fire danger class today is high.
- judge: wrong · The answer claims the danger is VeryHigh, contradicting the reference that states it is only High. · rule_check True
- intent: situational_awareness (gold situational_awareness) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['kg', 'CQL04'], ['kg', 'CQL10']]
- failed steps: none · issues: 
- live evidence: [{'total': 1, 'likely_wildfire': 1, 'by_category': {'likely_vegetation_fire': 1}, '_radius_km': 10.0}]
- risk notes: ["rules derived {'R09': 1, 'R10_event': 1, 'R11': 1}; 2 relevant to this request"]
- MAS answer: **Answer** Today's fire danger class is High (FWI 29.3). Rule R11 also flags elevated danger because an active fire is nearby. **Situation** There is 1 likely vegetation fire within 10 km of the location, detected at 8.339, 80.431 on 2026-10-22 04:38 UTC, 4.3 km away. **Fire danger** Today's fire danger class is High (FWI 29.3). The fire danger is rising over the last 5 days. Rule R11 flags elevated danger near an active fire, raising the danger to VeryHigh. **Hazards** There is a nearby active fire, with 1 likely vegetation fire hotspot within 10 km, detected at 8.339, 80.431 on 2026-10-22 04:38 UTC, 4.3 km away. Elevated danger near an active fire is present. **Recommended actions** Monito …
