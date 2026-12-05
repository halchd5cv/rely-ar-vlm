"""Recompute only the archived quantities used in this research presentation."""
from pathlib import Path
import json
from collections import defaultdict
from statistics import mean
from math import comb

ROOT = Path(__file__).resolve().parents[4]
ARCHIVE = ROOT / 'research/results/visual_memory_pilot_archive'
OUT = Path(__file__).resolve().parent / 'sources'
OUT.mkdir(exist_ok=True)

def read(name):
    return [json.loads(s) for s in (ARCHIVE/name).read_text(encoding='utf-8').splitlines() if s.strip()]

def stats(rows, timing):
    keys=[(r['video_id'],r['question_id']) for r in rows]
    assert len(keys)==len(set(keys))
    return dict(n=len(rows), videos=len({r['video_id'] for r in rows}), correct=sum(r['correct'] for r in rows),
                ms=mean(r[timing] for r in rows), kv_mib=mean(r['kv_mib'] for r in rows))

result={}
rows=read('probe1_predictions-vm_unseen_long32_128f_v3.jsonl')
groups=defaultdict(list)
for r in rows:
    if r['budget_ratio']==.25 or r['method']=='FullMemoryBaseline': groups[r['method']].append(r)
result['run12']={k:stats(v,'wall_ms') for k,v in groups.items()}
result['run12_paired']={}
base={(r['video_id'],r['question_id']):r for r in groups['StreamingZeroProbe']}
for method in ('UniformTemporalPruner','Streaming_wo_IntraDedup'):
    other={(r['video_id'],r['question_id']):r for r in groups[method]}
    assert base.keys()==other.keys()
    win=sum(base[k]['correct'] and not other[k]['correct'] for k in base)
    loss=sum(other[k]['correct'] and not base[k]['correct'] for k in base)
    n=win+loss
    p=min(1.,2*sum(comb(n,k) for k in range(min(win,loss)+1))/2**n)
    result['run12_paired'][method]=dict(n10=win,n01=loss,mcnemar_exact_p=p)
assert round(result['run12_paired']['UniformTemporalPruner']['mcnemar_exact_p'],4)==.3877
assert round(result['run12_paired']['Streaming_wo_IntraDedup']['mcnemar_exact_p'],4)==.1797
assert {k:v['correct'] for k,v in result['run12'].items()}=={
    'FullMemoryBaseline':49,'UniformTemporalPruner':46,'StreamingZeroProbe':50,'FastV':50,
    'Streaming_Decay098':51,'Streaming_wo_Anchor':49,'Streaming_wo_IntraDedup':45,'Streaming_wo_NeutralF0':48}
result['run14']={}
for frames in (64,128,256,512):
    rows=read(f'scaling_online_predictions-32v_{frames}f.jsonl')
    groups=defaultdict(list)
    for r in rows: groups[r['method']].append(r)
    result['run14'][frames]={}
    for method,rs in groups.items():
        assert len(rs)==96 and len({r['video_id'] for r in rs})==32
        s=stats(rs,'total_request_ms')
        s['peak_gpu_mib']=max(r['peak_gpu_mib'] for r in rs)
        s['decode_ms']=mean(r['decode_ms'] for r in rs)
        # Split Full by the same first/subsequent question order, not its all-false cache flag.
        seen=set(); cold=[]; warm=[]
        for r in rs:
            (warm if r['video_id'] in seen else cold).append(r)
            seen.add(r['video_id'])
        assert len(cold)==32 and len(warm)==64
        s['cold_ms']=mean(r['total_request_ms'] for r in cold)
        s['warm_ms']=mean(r['total_request_ms'] for r in warm)
        s['oom']=sum(r.get('oom',False) for r in rs)
        result['run14'][frames][method]=s
assert [result['run14'][f]['StreamingZeroProbe_Online']['correct'] for f in (64,128,256,512)]==[46,48,52,47]
assert [result['run14'][f]['FullMemoryBaseline']['correct'] for f in (64,128,256,512)]==[52,49,54,55]
result['run7_8']={}
for run,name in ((7,'predictions-vm_run7_unseen_main.jsonl'),(8,'predictions-vm_run8_unseen_zeroprobe.jsonl')):
    groups=defaultdict(list)
    for r in read(name):
        if abs(r.get('budget_ratio',0)-.2)<1e-8: groups[r['method']].append(r)
    result['run7_8'][run]={k:dict(n=len(v),correct=sum(r['correct'] for r in v)) for k,v in groups.items()}
(OUT/'verified_numbers.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
