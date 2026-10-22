"""Why does the MAS lose on some Part B question types?  Usage:
    python diag_e2e.py runs/<date>_e2e_B_qwen2.5-14b-8k_main  [L6,L9,L10,L11,L7,L5]
Writes diag_mas.md into the run folder: for each question type, the MAS's wrong / partial answers next to the
reference, the judge's reason, the plan, failed steps, and the best baseline's answer to the same question."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

run = Path(sys.argv[1])
types = (sys.argv[2] if len(sys.argv) > 2 else "L6,L9,L10,L11,L7,L5").split(",")
rows = [json.loads(x) for x in (run / "items.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
by_q = defaultdict(dict)
for r in rows:
    by_q[r["id"]][r["system"]] = r


def cut(s, n):
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[:n] + " …"


L = [f"# MAS diagnosis: {run.name}", ""]
mas = [r for r in rows if r["system"] == "mas"]
L += ["| qtype | n | correct | partial | wrong | no_answer | rule_check ok | intent ok | top attribution |",
      "|---|---|---|---|---|---|---|---|---|"]
for q in sorted({r["qtype"] for r in mas}, key=lambda x: int(x[1:])):
    rs = [r for r in mas if r["qtype"] == q]
    g = Counter(r.get("judge_grade") for r in rs)
    rc = sum(1 for r in rs if r.get("rule_check") is True)
    io = sum(1 for r in rs if r.get("intent_correct") is True)
    at = Counter(str(r.get("attribution")).split(" (")[0] for r in rs if r.get("attribution")).most_common(1)
    L.append(f"| {q} | {len(rs)} | {g['correct']} | {g['partial']} | {g['wrong']} | {g['no_answer']} | {rc} | {io} | "
             f"{at[0][0] + ' ' + str(at[0][1]) if at else '-'} |")
for q in types:
    bad = [r for r in mas if r["qtype"] == q and r.get("judge_grade") != "correct"]
    L += ["", f"## {q}: {len(bad)} not correct", ""]
    for r in bad[:6]:
        tr = r.get("trace") or {}
        other = by_q[r["id"]]
        alt = next((other[s] for s in ("single_agent", "plain_rag") if s in other
                    and other[s].get("judge_grade") == "correct"), None)
        failed = [f"{st.get('agent')}: {cut(st.get('error'), 120)}" for st in tr.get("steps", []) if not st.get("ok")]
        L += [f"**{r['id']}** · {cut(r.get('question'), 200)}",
              f"- reference: {cut(r.get('reference'), 250)}",
              f"- judge: {r.get('judge_grade')} · {cut(r.get('judge_why'), 200)} · rule_check {r.get('rule_check')}",
              f"- intent: {r.get('intent')} (gold {r.get('gold_intent')}) · plan: {tr.get('plan_steps')}",
              f"- failed steps: {failed or 'none'} · issues: {cut(r.get('issues'), 200)}",
              f"- live evidence: {cut(tr.get('live'), 250)}",
              f"- risk notes: {cut([n for st in tr.get('steps', []) if st.get('agent') == 'risk' for n in st.get('notes') or []], 400)}",
              f"- MAS answer: {cut(r.get('answer'), 700)}"]
        if alt:
            L.append(f"- {alt['system']} (correct): {cut(alt.get('answer'), 300)}")
        L.append("")
out = run / "diag_mas.md"
out.write_text("\n".join(L), encoding="utf-8")
print(f"wrote {out} ({len(L)} lines)")
