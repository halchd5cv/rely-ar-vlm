"""Verify all five chart objects against archived quantities, without altering SVGs."""
from pathlib import Path
import json, subprocess, sys
import xml.etree.ElementTree as ET
P=Path(__file__).resolve().parent
D=json.loads((P/'sources/verified_numbers.json').read_text(encoding='utf-8'))
S='{http://www.w3.org/2000/svg}'
CALC=Path('C:/Users/Redmi/.codex/skills/ppt-master/scripts/svg_position_calculator.py')
receipts=[]
def scope(file,key):
    r=ET.parse(P/'svg_output'/file).getroot()
    return next(g for g in r.iter(S+'g') if g.get('id')==key+'-chartArea')
def line(file,key,series,area,low,high):
    marks=scope(file,key).findall(S+'polyline')
    assert len(marks)==len(series)
    x0,y0,x1,y1=area
    for mark,values in zip(marks,series):
        pts=[tuple(map(float,p.split(','))) for p in mark.get('points').split()]
        expected=[(x0+i*(x1-x0)/(len(values)-1),y1-(v-low)/(high-low)*(y1-y0)) for i,v in enumerate(values)]
        assert max(abs(a-b) for p,q in zip(pts,expected) for a,b in zip(p,q))<.12,(key,pts,expected)
        subprocess.run([sys.executable,str(CALC),'calc','line','--data',','.join(f'{i}:{v}' for i,v in enumerate(values)),
                        '--area',','.join(map(str,area)),f'--x-range=0,{len(values)-1}',f'--y-range={low},{high}'],check=True,stdout=subprocess.DEVNULL)
    receipts.append(f'{file} | {key}: archived values / plot scale / points verified; error < 0.12 px')
R=D['run14']; F=['64','128','256','512']
methods=['FullMemoryBaseline','StreamingZeroProbe_Online']
line('07_memory.svg','memory-scaling',[[R[f][m]['peak_gpu_mib']/1024 for f in F] for m in methods],(110,220,590,540),15,24)
line('07_memory.svg','kv-scaling',[[R[f][m]['kv_mib'] for f in F] for m in methods],(770,220,1184,540),0,1800)
line('09_accuracy.svg','accuracy-scaling',[[R[f][m]['correct']/96*100 for f in F] for m in methods],(115,230,670,530),40,60)
g=scope('06_offline.svg','latency-comparison')
circles=g.findall(S+'circle')
for mark,m in zip(circles,['UniformTemporalPruner','FastV','StreamingZeroProbe','FullMemoryBaseline']):
    assert abs(float(mark.get('cx'))-(200+D['run12'][m]['ms']/1000*560))<.02
receipts.append('06_offline.svg | latency-comparison: x=200+ms/1000*560; endpoints verified from archive')
g=scope('08_latency.svg','request-latency')
rs=g.findall(S+'rect')
vals=[R['512'][m][t]/1000 for t in ['cold_ms','warm_ms'] for m in methods]
for rect,v in zip(rs,vals):
    assert abs(float(rect.get('width'))-v/9*580)<.02
receipts.append('08_latency.svg | request-latency: width=seconds/9*580, shared zero baseline; all four values verified')
assert len(receipts)==5
(P/'validation/chart-verification.txt').write_text('\n'.join(receipts),encoding='utf-8')
print('\n'.join(receipts))
