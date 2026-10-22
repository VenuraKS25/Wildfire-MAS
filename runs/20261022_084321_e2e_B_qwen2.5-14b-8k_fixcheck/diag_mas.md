# MAS diagnosis: 20261022_084321_e2e_B_qwen2.5-14b-8k_fixcheck

| qtype | n | correct | partial | wrong | no_answer | rule_check ok | intent ok | top attribution |
|---|---|---|---|---|---|---|---|---|
| L5 | 23 | 23 | 0 | 0 | 0 | 23 | 0 | - |
| L6 | 23 | 18 | 0 | 5 | 0 | 23 | 23 | synthesizer 5 |
| L7 | 23 | 21 | 2 | 0 | 0 | 23 | 23 | synthesizer 2 |
| L8 | 22 | 12 | 0 | 10 | 0 | 12 | 0 | rules 10 |
| L9 | 23 | 9 | 13 | 1 | 0 | 22 | 23 | synthesizer 13 |
| L10 | 4 | 4 | 0 | 0 | 0 | 4 | 2 | - |
| L11 | 22 | 21 | 0 | 1 | 0 | 7 | 22 | synthesizer 1 |

## L8: 10 not correct

**B-Q0685** · Does the satellite data contradict what this image shows?
- reference: Yes: a satellite hotspot near the image contradicts the image's below-threshold fire score.
- judge: wrong · The system answer incorrectly states that the satellite data does not contradict the image, whereas the reference fact says it does. · rule_check False
- intent: situational_awareness (gold hazard_advice) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['kg', 'CQL08'], ['kg', 'CQL04'], ['kg', 'CQL10'], ['kg', 'CQ05'], ['kg', 'CQ24'], ['kg', 'CQL08']]
- failed steps: none · issues: ['verifier: safety-critical evidence R09-1 is not mentioned: [R09] nearby active fire: 1 likely vegetation-fire hotspot(s) within 10 km of query location: record', 'appended 1 safety-critical item(s)  …
- live evidence: [{'total': 1, 'likely_wildfire': 1, 'by_category': {'likely_vegetation_fire': 1}, '_radius_km': 10.0}]
- MAS answer: **Hazards** nearby active fire: 1 likely vegetation-fire hotspot(s) within 10 km of query location: record B0139-r12-img; closest 0.4 km, detected 2026-10-22 00:27 UTC. Recommended actions (FFOnto vocabulary): Monitor the fire front; Prepare evacuation routes; Alert crews in the area. **Answer** No, the satellite data does not contradict what the image shows.

**B-Q0654** · Does the satellite data contradict what this image shows?
- reference: Yes: a satellite hotspot near the image contradicts the image's below-threshold fire score.
- judge: wrong · The system states the satellite data does not contradict the image, whereas the reference says it does. · rule_check False
- intent: situational_awareness (gold hazard_advice) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['kg', 'CQL08'], ['kg', 'CQL04'], ['kg', 'CQL10'], ['kg', 'CQ05'], ['kg', 'CQ24'], ['kg', 'CQL08']]
- failed steps: none · issues: ["verifier: 'Answer' sentence 1 cites unknown evidence ['KG12']"]
- live evidence: [{'total': 1, 'likely_wildfire': 1, 'by_category': {'likely_vegetation_fire': 1}, '_radius_km': 10.0}]
- MAS answer: **Answer** The satellite data does not contradict the image. **Situation** There is one likely vegetation fire within 10 km of the image location, detected 0.2 km away.

**B-Q0673** · Does the satellite data contradict what this image shows?
- reference: Yes: a satellite hotspot near the image contradicts the image's below-threshold fire score.
- judge: wrong · The system answer states the satellite data does not contradict the image, whereas the reference fact says it does. · rule_check False
- intent: situational_awareness (gold hazard_advice) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['kg', 'CQL08'], ['kg', 'CQL04'], ['kg', 'CQL10'], ['kg', 'CQ05'], ['kg', 'CQ24'], ['kg', 'CQL08']]
- failed steps: none · issues: 
- live evidence: [{'total': 1, 'likely_wildfire': 1, 'by_category': {'likely_vegetation_fire': 1}, '_radius_km': 10.0}]
- MAS answer: **Answer** No, the satellite data does not contradict what the image shows.

**B-Q0711** · Does the satellite data contradict what this image shows?
- reference: Yes: a satellite hotspot near the image contradicts the image's below-threshold fire score.
- judge: wrong · The system answer states the satellite data does not contradict the image, which directly contradicts the reference fact that it does. · rule_check False
- intent: situational_awareness (gold hazard_advice) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['kg', 'CQL08'], ['kg', 'CQL04'], ['kg', 'CQL10'], ['kg', 'CQ05'], ['kg', 'CQ24'], ['kg', 'CQL08']]
- failed steps: none · issues: 
- live evidence: [{'total': 1, 'likely_wildfire': 1, 'by_category': {'likely_vegetation_fire': 1}, '_radius_km': 10.0}]
- MAS answer: **Answer** No, the satellite data does not contradict the image.

**B-Q0670** · Does the satellite data contradict what this image shows?
- reference: Yes: a satellite hotspot near the image contradicts the image's below-threshold fire score.
- judge: wrong · The answer claims the evidence does not answer the question, contradicting the reference that the satellite hotspot does contradict the image. · rule_check None
- intent: situational_awareness (gold hazard_advice) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['kg', 'CQL08'], ['kg', 'CQL04'], ['kg', 'CQL10'], ['kg', 'CQ05'], ['kg', 'CQ24'], ['kg', 'CQL08']]
- failed steps: none · issues: ["verifier: 'Answer' sentence 1 cites unknown evidence ['KG12']", 'verifier: safety-critical evidence R09-1 is not mentioned: [R09] nearby active fire: 1 likely vegetation-fire hotspot(s) within 10 km …
- live evidence: [{'total': 1, 'likely_wildfire': 1, 'by_category': {'likely_vegetation_fire': 1}, '_radius_km': 10.0}]
- MAS answer: **Hazards** nearby active fire: 1 likely vegetation-fire hotspot(s) within 10 km of query location: record B0133-r12-img; closest 0.6 km, detected 2026-10-22 02:55 UTC. Recommended actions (FFOnto vocabulary): Monitor the fire front; Prepare evacuation routes; Alert crews in the area. **Data gaps** The retrieved evidence does not answer this question; if it is about a place, please name the place or give coordinates.

**B-Q0714** · Does the satellite data contradict what this image shows?
- reference: Yes: a satellite hotspot near the image contradicts the image's below-threshold fire score.
- judge: wrong · The system states the satellite data does not contradict the image, but the reference says it does. · rule_check False
- intent: situational_awareness (gold hazard_advice) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['kg', 'CQL08'], ['kg', 'CQL04'], ['kg', 'CQL10'], ['kg', 'CQ05'], ['kg', 'CQ24'], ['kg', 'CQL08']]
- failed steps: none · issues: ["verifier: 'Answer' sentence 1 cites unknown evidence ['KG12']"]
- live evidence: [{'total': 1, 'likely_wildfire': 1, 'by_category': {'likely_vegetation_fire': 1}, '_radius_km': 10.0}]
- MAS answer: **Answer** The satellite data does not contradict what the image shows. **Situation** There is one likely vegetation fire within 10 km of the image location, detected by NASA FIRMS at 7.101, 80.949 on 2026-10-21 23:14 UTC. **Fire danger** The fire danger class is Low based on the Fire Weather Index (FWI) of 8.0 on 2026-10-21. **Hazards** There is a nearby active fire within 10 km of the query location, with a recommended action to monitor the fire front, prepare evacuation routes, and alert crews in the area. **Recommended actions** Monitor the fire front; Prepare evacuation routes; Alert crews in the area. **Data gaps** No evidence is available to determine if the image score exceeds its th …


## L9: 14 not correct

**B-Q0948** · What hazards should crews at Anuradhapura expect, and what should they do?
- reference: Hazards: danger raised by a nearby fire, an active fire nearby, with matching actions.
- judge: partial · It correctly identifies the hazards (nearby active fires and elevated fire danger) but omits the required matching actions. · rule_check True
- intent: hazard_advice (gold hazard_advice) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['rag', None]]
- failed steps: none · issues: 
- live evidence: [{'total': 4, 'likely_wildfire': 2, 'by_category': {'static_land_source': 1, 'likely_vegetation_fire': 2, 'persistent_static_source': 1}, '_radius_km': 10.0}]
- MAS answer: **Answer** Crews at Anuradhapura should expect nearby active fires and elevated fire danger.

**B-Q0305** · What hazards should crews at Nuwara Eliya expect, and what should they do?
- reference: Hazards: an active fire nearby, with matching actions.
- judge: partial · It correctly identifies the active fire nearby but omits the required actions for crews. · rule_check True
- intent: hazard_advice (gold hazard_advice) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['rag', None]]
- failed steps: none · issues: 
- live evidence: [{'total': 4, 'likely_wildfire': 4, 'by_category': {'likely_vegetation_fire': 4}, '_radius_km': 10.0}]
- MAS answer: **Answer** Crews at Nuwara Eliya should expect nearby active fires and moderate fire danger.

**B-Q0123** · What hazards should crews at Kruger Park expect, and what should they do?
- reference: Hazards: an active fire nearby, with matching actions.
- judge: partial · Mentions the active fire hazard but omits the required actions for crews. · rule_check True
- intent: hazard_advice (gold hazard_advice) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['rag', None]]
- failed steps: none · issues: 
- live evidence: [{'total': 1, 'likely_wildfire': 1, 'by_category': {'likely_vegetation_fire': 1}, '_radius_km': 10.0}]
- MAS answer: **Answer** Crews at Kruger Park should expect a nearby active fire hazard.

**B-Q0371** · What hazards should crews at Sigiriya expect, and what should they do?
- reference: Hazards: an active fire nearby, with matching actions.
- judge: partial · The answer correctly identifies the active fire hazard but omits the required actions and adds extra details not in the reference. · rule_check True
- intent: hazard_advice (gold hazard_advice) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['rag', None]]
- failed steps: none · issues: 
- live evidence: [{'total': 4, 'likely_wildfire': 4, 'by_category': {'likely_vegetation_fire': 4}, '_radius_km': 10.0}]
- MAS answer: **Answer** Crews at Sigiriya should expect nearby active fires and moderate fire danger. **Hazards** Nearby active fire: 4 likely vegetation-fire hotspots within 10 km.

**B-Q0655** · What hazards should crews at Sigiriya expect, and what should they do?
- reference: Hazards: satellite data conflicting with the image, with matching actions.
- judge: wrong · The answer incorrectly states there are no hazards, while the reference indicates hazards exist (satellite data conflicting with the image). · rule_check False
- intent: hazard_advice (gold hazard_advice) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['rag', None]]
- failed steps: none · issues: 
- live evidence: [{'total': 1, 'likely_wildfire': 1, 'by_category': {'likely_vegetation_fire': 1}, '_radius_km': 25.0}]
- MAS answer: **Answer** There are no SAFETY-CRITICAL hazards for crews at Sigiriya based on the evidence.

**B-Q0005** · What hazards should crews at Anuradhapura expect, and what should they do?
- reference: Hazards: an active fire nearby, with matching actions.
- judge: partial · It mentions the active fire hazard but omits the required matching actions. · rule_check True
- intent: hazard_advice (gold hazard_advice) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['rag', None]]
- failed steps: none · issues: 
- live evidence: [{'total': 1, 'likely_wildfire': 1, 'by_category': {'likely_vegetation_fire': 1}, '_radius_km': 10.0}]
- MAS answer: **Answer** Crews at Anuradhapura should expect a nearby active fire hazard.


## L6: 5 not correct

**B-Q0528** · What is the fire danger level at Nuwara Eliya today?
- reference: The fire danger class today is high.
- judge: wrong · The system states the danger is raised to Very High, contradicting the reference that the fire danger class today is only High. · rule_check True
- intent: situational_awareness (gold situational_awareness) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['kg', 'CQL04'], ['kg', 'CQL10']]
- failed steps: none · issues: 
- live evidence: [{'total': 1, 'likely_wildfire': 1, 'by_category': {'likely_vegetation_fire': 1}, '_radius_km': 10.0}]
- MAS answer: **Answer** The fire danger level at Nuwara Eliya today is High; raised to Very High by the nearby fire. **Situation** There is one likely vegetation fire within 10 km of Nuwara Eliya, detected on 2026-10-21 at 20:52 UTC. **Fire danger** The Fire Weather Index (FWI) at Nuwara Eliya on 2026-10-21 is 29.6, indicating a High fire danger class. The FWI trend over the last 5 days is falling. **Hazards** There is a nearby active fire within 10 km, and the danger is elevated near this active fire. The recommended actions are to monitor the fire front, prepare evacuation routes, alert crews in the area, pre-position resources, and restrict ignition sources. **Recommended actions** Monitor the fire fr …

**B-Q0468** · What is the fire danger level at Knuckles Range today?
- reference: The fire danger class today is very high.
- judge: wrong · The answer adds contradictory information (Extreme) not present in the reference, which only states the fire danger class is Very High. · rule_check True
- intent: situational_awareness (gold situational_awareness) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['kg', 'CQL04'], ['kg', 'CQL10']]
- failed steps: none · issues: 
- live evidence: [{'total': 1, 'likely_wildfire': 1, 'by_category': {'likely_vegetation_fire': 1}, '_radius_km': 10.0}]
- MAS answer: **Answer** The fire danger level at Knuckles Range today is Very High; raised to Extreme by the nearby fire. **Situation** There is 1 likely vegetation fire hotspot within 10 km of the location, detected 2026-10-21 20:59 UTC.

**B-Q0935** · What is the fire danger level at Ratnapura today?
- reference: The fire danger class today is very high.
- judge: wrong · The answer claims the danger level is Extreme, which contradicts the reference that states it is only Very High. · rule_check True
- intent: situational_awareness (gold situational_awareness) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['kg', 'CQL04'], ['kg', 'CQL10']]
- failed steps: none · issues: ['verifier: safety-critical evidence R09-1 is not mentioned: [R09] nearby active fire: 2 likely vegetation-fire hotspot(s) within 10 km of query location: 6.6828', 'appended 1 safety-critical item(s)  …
- live evidence: [{'total': 3, 'likely_wildfire': 2, 'by_category': {'likely_vegetation_fire': 2, 'persistent_static_source': 1}, '_radius_km': 10.0}]
- MAS answer: **Hazards** nearby active fire: 2 likely vegetation-fire hotspot(s) within 10 km of query location: 6.6828, 80.3992; closest 8.5 km, detected 2026-10-22 00:15 UTC. Recommended actions (FFOnto vocabulary): Monitor the fire front; Prepare evacuation routes; Alert crews in the area. **Answer** The fire danger level at Ratnapura today is Very High; raised to Extreme by the nearby fire.

**B-Q0507** · What is the fire danger level at Anuradhapura today?
- reference: The fire danger class today is high.
- judge: wrong · The answer states the danger is "Very High" in addition to "High", contradicting the reference that the fire danger class today is only high. · rule_check True
- intent: situational_awareness (gold situational_awareness) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['kg', 'CQL04'], ['kg', 'CQL10']]
- failed steps: none · issues: ['verifier: safety-critical evidence R09-1 is not mentioned: [R09] nearby active fire: 1 likely vegetation-fire hotspot(s) within 10 km of query location: 8.3114', 'appended 1 safety-critical item(s)  …
- live evidence: [{'total': 1, 'likely_wildfire': 1, 'by_category': {'likely_vegetation_fire': 1}, '_radius_km': 10.0}]
- MAS answer: **Hazards** nearby active fire: 1 likely vegetation-fire hotspot(s) within 10 km of query location: 8.3114, 80.4037; closest 4.3 km, detected 2026-10-21 23:38 UTC. Recommended actions (FFOnto vocabulary): Monitor the fire front; Prepare evacuation routes; Alert crews in the area. **Answer** The fire danger level at Anuradhapura today is High; raised to Very High by the nearby fire.

**B-Q0815** · What is the fire danger level at Kruger Park today?
- reference: The fire danger class today is high.
- judge: wrong · The answer claims the danger level is raised to Very High, which contradicts the reference that states it is only High. · rule_check True
- intent: situational_awareness (gold situational_awareness) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['kg', 'CQL04'], ['kg', 'CQL10']]
- failed steps: none · issues: ['verifier: safety-critical evidence R09-1 is not mentioned: [R09] nearby active fire: 1 likely vegetation-fire hotspot(s) within 10 km of query location: -24.01', 'appended 1 safety-critical item(s)  …
- live evidence: [{'total': 5, 'likely_wildfire': 1, 'by_category': {'persistent_static_source': 1, 'likely_vegetation_fire': 1, 'low_confidence': 2, 'offshore': 1}, '_radius_km': 10.0}]
- MAS answer: **Hazards** nearby active fire: 1 likely vegetation-fire hotspot(s) within 10 km of query location: -24.0110, 31.4850; closest 6.9 km, detected 2026-10-21 22:18 UTC. Recommended actions (FFOnto vocabulary): Monitor the fire front; Prepare evacuation routes; Alert crews in the area. **Answer** The fire danger level at Kruger Park today is High; raised to Very High by the nearby fire.


## L7: 2 not correct

**B-Q0469** · Has the fire danger near Knuckles Range been raised because of a nearby fire?
- reference: Yes: the danger is raised because an active fire is nearby while fire weather is high.
- judge: partial · Answer correctly states danger is raised due to a nearby fire but omits the reference fact that fire weather is also high. · rule_check True
- intent: hazard_advice (gold hazard_advice) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['rag', None]]
- failed steps: none · issues: 
- live evidence: [{'total': 1, 'likely_wildfire': 1, 'by_category': {'likely_vegetation_fire': 1}, '_radius_km': 10.0}]
- MAS answer: **Answer** Yes, the fire danger near Knuckles Range has been raised to Extreme because of a nearby fire. **Hazards** Nearby active fire: 1 likely vegetation-fire hotspot within 10 km; closest 8.4 km. Elevated danger near an active fire: FWI 45.2 (VeryHigh) with an active fire 8.4 km away; danger raised to Extreme. **Recommended actions** Monitor the fire front; Prepare evacuation routes; Alert crews in the area; Pre-position resources; Restrict ignition sources. **Supporting evidence** Fire Weather Index at 7.4500, 80.8000 on 2026-10-21: FWI 45.2; today's fire danger class (from the FWI) is VeryHigh. Nearby active fire: 1 likely vegetation-fire hotspot(s) within 10 km of query location: 7.45 …

**B-Q0515** · Has the fire danger near Kandy been raised because of a nearby fire?
- reference: Yes: the danger is raised because an active fire is nearby while fire weather is high.
- judge: partial · The answer correctly states that the danger is raised due to a nearby fire, but it omits the key fact that the fire weather is also high. · rule_check True
- intent: hazard_advice (gold hazard_advice) · plan: [['resolve', None], ['live_data', None], ['live_data', None], ['risk', None], ['kg', 'CQL02'], ['rag', None]]
- failed steps: none · issues: ['verifier: safety-critical evidence R09-1 is not mentioned: [R09] nearby active fire: 1 likely vegetation-fire hotspot(s) within 10 km of query location: 7.2906', 'appended 1 safety-critical item(s)  …
- live evidence: [{'total': 1, 'likely_wildfire': 1, 'by_category': {'likely_vegetation_fire': 1}, '_radius_km': 10.0}]
- MAS answer: **Hazards** nearby active fire: 1 likely vegetation-fire hotspot(s) within 10 km of query location: 7.2906, 80.6337; closest 6.5 km, detected 2026-10-21 22:27 UTC. Recommended actions (FFOnto vocabulary): Monitor the fire front; Prepare evacuation routes; Alert crews in the area. **Answer** Yes, the fire danger near Kandy has been raised to Very High because of a nearby fire.
