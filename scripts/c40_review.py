"""Build an offline, answer-blind review from the 512-frame C39 cache."""
import base64
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
data = Path("research/visual_memory/c40_pairs.json").read_bytes().replace(b"\r\n",b"\n")
version = hashlib.sha256(data).hexdigest()[:12]
cards = []
for v,a,z,scene,task,zh,options,_ in json.loads(data):
    def clip(window):
        return [base64.b64encode((root/str(v)/f"frame_{j:03d}.jpg").read_bytes()).decode()
                for j in range(2*window[0],2*window[1]+2)]
    cards.append([clip(a),clip(z),scene,task,zh.split("|"),options.split("|")])

page = r"""<!doctype html><html lang="zh-CN"><meta charset=utf-8>
<title>C40 双片段复标</title>
<style>
body{background:#f4f6f9;color:#152935;max-width:1150px;margin:24px auto;font:17px/1.55 system-ui}
main,section{background:white;padding:20px;border-radius:14px;margin:14px 0}
img{width:24%;margin:2px;cursor:zoom-in}img.big{width:75%;cursor:zoom-out}
button,select,textarea{font:inherit;border:1px solid #9baeb9;border-radius:6px;padding:8px;margin:6px}
button{background:#075e61;color:white;cursor:pointer}textarea{width:96%;height:220px;font:15px monospace}
h2,p{margin:6px}strong{color:#075e61}
</style>
<h2>C40　跨片段人物关联复标</h2>
<p>按画面左右定位 A 中两人，再分别判断他们在 B 中的表现。点击图片可放大。答案仅保存在本机。</p>
<p>如果单段或文字就能确定答案、左右位置有歧义、身份或画面不清，请排除整组。请勿根据性别常识猜测。</p>
<main id="card"></main>
<section><button onclick="move(-1)">上一组</button><button onclick="move(1)">下一组</button>
<button onclick="finish()">生成 AutoDL 命令</button><span id="statusLine"></span>
<div id="result" hidden><textarea readonly id="cmd"></textarea><button onclick="copyCommand()">复制命令</button></div></section>
<script>
const cards=CARDS, key='C40-VERSION', el=id=>document.getElementById(id)
let i=0, answers=Array(cards.length).fill('')
try{answers=JSON.parse(localStorage.getItem(key))||answers}catch{}
function draw(){
 const [a,b,s,t,zh,en]=cards[i], value=answers[i]
 const photos=arr=>arr.map(x=>'<img onclick="this.classList.toggle(\'big\')" src="data:image/jpeg;base64,'+x+'">').join('')
 const options=['A','B','C','D'].map((x,j)=>'<option value="'+x+'">'+x+' · '+zh[j]+' / '+en[j]+'</option>').join('')
 el('card').innerHTML='<strong>第 '+(i+1)+' / '+cards.length+' 组　已处理 '+answers.filter(Boolean).length+' 组</strong>'+
 '<p>A　定位画面左侧和右侧的人　'+s+'</p>'+photos(a)+'<p>B　'+t+'?</p>'+photos(b)+
 '<p>逐人选择后，确认两段都必需。只要有一人不确定，就排除整组。</p>'+
 ['左','右'].map((x,j)=>x+'侧<select id="s'+j+'" onchange="change()"><option value="">请选择</option>'+options+'</select>').join('<br>')+
 '<br><button onclick="save(false)">确认两段都必需并保存</button><button onclick="save(true)">排除整组</button>'+
 (value==='XX'?'已排除':value?'已确认':'待处理')
 if(value && value!=='XX'){el('s0').value=value[0];el('s1').value=value[1]}
}
function change(){answers[i]='';persist()}
function persist(){el('result').hidden=true;el('statusLine').textContent='';try{localStorage.setItem(key,JSON.stringify(answers))}catch{}}
function move(n){i=Math.min(cards.length-1,Math.max(0,i+n));draw();window.scrollTo(0,0)}
function save(skip){
 const x=el('s0').value,y=el('s1').value
 if(!skip&&(!x||!y||x===y))return alert('请选择两个不同答案，或排除整组')
 answers[i]=skip?'XX':x+y;persist();move(1)
}
function finish(){
 const missing=answers.indexOf('')
 if(missing!==-1){i=missing;move(0);return alert('请先处理这组')}
 if(answers.every(x=>x==='XX'))return alert('全部排除，没有可测试题目')
 el('cmd').value='(\nset -e\ncd /root/autodl-tmp/rely-ar-vlm\ngit fetch origin refs/heads/codex/c40-autodl\ngit switch --detach COMMIT\ntest "$(git rev-parse HEAD)" = COMMIT\nbash scripts/run_c40_autodl.sh VERSION-'+answers.join('')+'\n)'
 el('result').hidden=false;el('cmd').select()
}
async function copyCommand(){el('cmd').select();try{await navigator.clipboard.writeText(el('cmd').value);el('statusLine').textContent='已复制'}catch{alert('请按 Ctrl+C 复制')}}
draw()
</script></html>"""
Path(sys.argv[3]).write_text(page.replace("CARDS",json.dumps(cards)).replace("VERSION",version)
                             .replace("COMMIT",sys.argv[2]),encoding="utf-8")
