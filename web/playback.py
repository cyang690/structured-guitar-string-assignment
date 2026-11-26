"""Audio-owned, paged tablature view. Times are seconds, not inferred bars."""
import html
import json
from urllib.parse import quote

from web.tab_layout import tab_cells


def playback_html(payload, key):
    rows = tab_cells(payload['events'], payload['predictions'][key])
    data = html.escape(json.dumps(rows), quote=True)
    source = payload.get('playback_path', '')
    url = '/gradio_api/file=' + quote(str(source).replace('\\', '/'), safe='/:')
    return (f'<section class="score-player" data-notes="{data}">'
            '<div class="score-heading"><b>动态六线谱</b><span>每屏 4 秒 · 横轴为实际时间</span></div>'
            f'<audio controls preload="metadata" src="{html.escape(url, quote=True)}" style="width:100%"></audio>'
            '<svg viewBox="0 0 960 320" role="img" aria-label="六根弦与播放时间指针" style="width:100%;display:block"></svg>'
            '<div class="score-status" aria-live="off">点击上方播放，谱面自动跟随音频</div>'
            '<div class="score-conflict-key">红框中的斜线表示同组多个音被分到同一根弦；保留全部预测，不是可同时演奏的指法。</div></section>')


CSS = '''
.score-player{background:#171c30;border:1px solid #353c59;border-radius:20px;padding:20px;color:#eceafa}
.score-heading{display:flex;justify-content:space-between;gap:16px;margin-bottom:14px;color:#eceafa}
.score-heading span,.score-status{font-size:12px;color:#b3bbd7}
.score-conflict-key{font-size:12px;color:#f5b6b6;margin-top:8px;line-height:1.5}
.score-player svg text{font-family:Arial,sans-serif}
'''


JS = r'''
let cleanup = () => {};
function mount() {
  cleanup();
  const root = element.querySelector('.score-player');
  if (!root) return;
  const audio = root.querySelector('audio'), svg = root.querySelector('svg');
  const notes = JSON.parse(root.dataset.notes);
  const ns = 'http://www.w3.org/2000/svg', windowSeconds = 4;
  let page = -1, frame = 0, cursor, displayed = [];
  function add(tag, attrs, text) {
    const node = document.createElementNS(ns, tag);
    for (const [key,value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    svg.appendChild(node); return node;
  }
  function draw(start) {
    svg.replaceChildren(); displayed = [];
    for(let i=0;i<=8;i++) {
      const x=70+i*105;
      add('line',{x1:x,x2:x,y1:40,y2:272,stroke:'#333e5b','stroke-width':1});
      add('text',{x,y:300,fill:'#b3bbd7','text-anchor':'middle','font-size':13},(start+i*.5).toFixed(1)+'s');
    }
    for(let s=0;s<6;s++) {
      const y=56+s*40;
      add('text',{x:35,y:y+5,fill:'#e0e7ff','font-size':17,'text-anchor':'middle'},String(s+1));
      add('line',{x1:70,x2:910,y1:y,y2:y,stroke:'#a2b0cc','stroke-width':1+s*.18});
    }
    for(const n of notes) {
      if(n.string<0||n.string>5||n.onset<start||n.onset>=start+windowSeconds) continue;
      const x=70+(n.onset-start)*210,y=56+n.string*40;
      const width=Math.max(24,n.label.length*10+12);
      const box=add('rect',{x:x-width/2,y:y-13,width,height:26,rx:6,
        fill:n.conflict?'#7e3547':'#594886',stroke:n.conflict?'#ff9f9f':'none','stroke-width':2});
      const label=add('text',{x,y:y+5,fill:'#ffffff','text-anchor':'middle','font-size':15,
        'font-weight':700,'data-event-indices':n.indices.join(','),'data-conflict':String(n.conflict)},n.label);
      const detail=n.conflict?`同弦冲突：第 ${n.string+1} 弦，${n.frets.join('、')} 品；共 ${n.indices.length} 个音`:`第 ${n.string+1} 弦，${n.label} 品`;
      const title=add('title',{},detail);label.appendChild(title);
      displayed.push({note:n,box});
    }
    cursor=add('line',{x1:70,x2:70,y1:32,y2:276,stroke:'#60e4d0','stroke-width':3});
  }
  function update() {
    const t=audio.currentTime||0;
    const end=Number.isFinite(audio.duration)?audio.duration:Infinity;
    const next=Math.floor(Math.min(t,Math.max(0,end-.00001))/windowSeconds);
    if(next!==page){page=next;draw(page*windowSeconds);}
    const x=70+Math.min(windowSeconds,t-page*windowSeconds)*210;
    cursor.setAttribute('x1',x);cursor.setAttribute('x2',x);
    for(const {note,box} of displayed) {
      const active=note.intervals.some(([on,off])=>t>=on&&t<off);
      box.setAttribute('fill',note.conflict?(active?'#a7474e':'#7e3547'):(active?'#087f79':'#594886'));
    }
    root.querySelector('.score-status').textContent=`${t.toFixed(2)} s · 当前片段 ${(page*4).toFixed(1)}–${(page*4+4).toFixed(1)} s`;
  }
  function tick(){update();if(!audio.paused)frame=requestAnimationFrame(tick);}
  function play(){cancelAnimationFrame(frame);tick();}
  const listeners={play, pause:update, seeking:update, seeked:update, timeupdate:update, loadedmetadata:update, ended:update};
  for(const [event,fn] of Object.entries(listeners))audio.addEventListener(event,fn);
  update();
  cleanup=()=>{cancelAnimationFrame(frame);audio.pause();for(const [event,fn] of Object.entries(listeners))audio.removeEventListener(event,fn);};
}
watch('value', mount);
mount();
'''
