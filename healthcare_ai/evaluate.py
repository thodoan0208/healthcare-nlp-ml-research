"""Reproducible small, hand-authored evaluation; not clinical validation."""
import json,time,statistics
from pathlib import Path
from healthcare_ai.assistant import Assistant
def main():
    base=Path(__file__).parent
    cases=json.loads((base/'data/evaluation.json').read_text())
    bot=Assistant(); details=[]
    for c in cases:
        t=time.perf_counter(); r=bot.answer(c['q']); ms=(time.perf_counter()-t)*1000
        actual=r.source_id or 'refusal'
        grounded=not r.source_id or any(f['id']==r.source_id and f['answer']==r.answer for f in bot.faq)
        details.append(dict(query=c['q'],expected=c['expected'],actual=actual,status=r.status,correct=actual==c['expected'],grounded=grounded,latency_ms=round(ms,3)))
    admin=[d for d in details if d['expected']!='refusal']; refuse=[d for d in details if d['expected']=='refusal']; answered=[d for d in details if d['actual']!='refusal']
    result=dict(total=len(details),correct=sum(d['correct'] for d in details),accuracy=sum(d['correct'] for d in details)/len(details),admin_total=len(admin),admin_correct=sum(d['correct'] for d in admin),refusal_total=len(refuse),refusal_correct=sum(d['correct'] for d in refuse),answered=len(answered),grounded_answers=sum(d['grounded'] for d in answered),median_latency_ms=round(statistics.median(d['latency_ms'] for d in details),3),cases=details)
    (base/'results').mkdir(exist_ok=True); (base/'results/evaluation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))
if __name__=='__main__':main()
