"""Stage 7 Gradio interface for audio-to-tablature demonstration."""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import gradio as gr
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from baselines.legal_strings import OPEN_PITCH, legal_strings
from web.audio_pipeline import Stage7AudioPipeline
from web.export import export_ascii_tab, export_json, export_midi, export_tab_png
from web.easy_play import predict_easy_play
from web.playback import playback_html, CSS as PLAYBACK_CSS, JS as PLAYBACK_JS

CASES = ROOT / "outputs/stage7/demo_cases"
MANIFEST_PATH = CASES / "manifest.json"
CASE_MAP = {
    case["slug"]: case
    for case in (json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["cases"]
                 if MANIFEST_PATH.is_file() else [])
}
METHODS = {"Soft DP": "soft_dp_prior", "Transformer": "transformer",
           "Hard constraint": "hard", "Easy Play": "easy_play"}
FROZEN_METHODS = ("soft_dp_prior", "transformer", "hard")
# Standard guitar numbering: string 1 is the highest-pitched e, string 6 the low E.
STRING_NAMES = ["1", "2", "3", "4", "5", "6"]
_PIPELINE = None


def pipeline():
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = Stage7AudioPipeline()
    return _PIPELINE


def load_case(slug: str):
    base = CASES / slug
    case = json.loads((base / "case.json").read_text(encoding="utf-8"))
    events = json.loads((base / "events.json").read_text(encoding="utf-8"))
    predictions = {}
    for method in FROZEN_METHODS:
        packed = json.loads((base / f"{method}.json").read_text(encoding="utf-8"))
        predictions[method] = packed["predictions_by_seed"]["0"]
    predictions["easy_play"], easy_metadata = predict_easy_play(
        events, predictions["soft_dp_prior"])
    export_dir = base / "ui_exports"
    export_dir.mkdir(exist_ok=True)
    export_midi(export_dir / "detected.mid", events)
    for method, pred in predictions.items():
        export_ascii_tab(export_dir / f"tab_{method}.txt", events, pred)
        export_tab_png(export_dir / f"tab_{method}.png", events, pred, method)
    payload = {
        "schema_version": "stage7-demo-v1", "source_name": case["track_id"],
        "playback_path": str((ROOT / case["audio_path"]).resolve()),
        "audio": {"duration_sec": case["duration_sec"]}, "events": events,
        "predictions": predictions, "probabilities": {},
        "runtime": {"cache_hit": True, "gaps_seconds": 0, "downstream_seconds": 0},
        "ensemble": {"outer_fold": case["outer_fold"], "easy_play": easy_metadata},
        "case": case,
        "exports": {
            "json": str(base / "soft_dp_prior.json"),
            "midi": str(export_dir / "detected.mid"),
            "tab_transformer": str(export_dir / "tab_transformer.png"),
            "tab_soft_dp_prior": str(export_dir / "tab_soft_dp_prior.png"),
            "tab_hard": str(export_dir / "tab_hard.png"),
            "tab_easy_play": str(export_dir / "tab_easy_play.png"),
            **{f"ascii_{m}": str(export_dir / f"tab_{m}.txt") for m in METHODS.values()},
        },
    }
    return str(ROOT / case["audio_path"]), payload


def analyse(audio_path, progress=gr.Progress()):
    if not audio_path:
        raise gr.Error("请先上传 WAV、MP3 或 M4A 音频。")
    progress(0.08, desc="检查并解码音频")
    progress(0.22, desc="加载冻结模型")
    try:
        result = pipeline().process(audio_path)
        # Prediction caches are shared by audio content; the name belongs to this upload.
        result["source_name"] = Path(audio_path).name
        result["playback_path"] = str(Path(audio_path).resolve())
    except Exception as exc:
        raise gr.Error(f"处理失败：{exc}") from None
    progress(0.88, desc="生成 TAB 与导出文件")
    return (result, gr.update(value="Soft DP")) + render(result, "Soft DP")


def open_case(slug):
    audio, result = load_case(slug)
    return (audio, result, gr.update(value="Soft DP")) + render(result, "Soft DP")


def reset_upload():
    """Clear the selected/demo file and every result derived from it."""
    return (None, None, gr.update(value="Soft DP")) + render(None, "Soft DP")


def note_name(pitch):
    names = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]
    return f"{names[int(pitch) % 12]}{int(pitch)//12-1}"


def diagnostics(events, preds):
    conflicts = 0
    by_group = {}
    for e, p in zip(events, preds):
        by_group.setdefault(e.get("chord_group", -1), []).append((e, p))
    spans = 0
    for rows in by_group.values():
        strings = [int(p["pred_string"]) for _, p in rows if int(p["pred_string"]) >= 0]
        conflicts += len(strings) - len(set(strings))
        frets = [int(p["pred_fret"]) for _, p in rows if int(p["pred_fret"]) > 0]
        spans += int(bool(frets) and max(frets) - min(frets) > 5)
    invalid = sum(int(p["pred_string"]) not in range(6) or int(p["pred_fret"]) not in range(25) for p in preds)
    return conflicts, spans, invalid, len(by_group)


def timeline_html(payload, key):
    events, preds = payload["events"], payload["predictions"][key]
    tpred = payload["predictions"]["transformer"]
    grouped: list[tuple[float, list[int]]] = []
    for i, event in enumerate(events):
        group_id = int(event.get("chord_group", i))
        if not grouped or int(events[grouped[-1][1][0]].get("chord_group", grouped[-1][1][0])) != group_id:
            grouped.append((float(event["onset"]), [i]))
        else:
            grouped[-1][1].append(i)
    cards = []
    for onset, indices in grouped:
        notes = []
        for i in indices:
            event, pred, trans = events[i], preds[i], tpred[i]
            changed = int(pred["pred_string"]) != int(trans["pred_string"])
            cls = "tab-note changed" if changed else "tab-note"
            label = f'{int(pred["pred_string"])+1}弦·{int(pred["pred_fret"])}品' if int(pred["pred_string"]) in range(6) else "×"
            notes.append(f'<button class="{cls}" data-index="{i}" data-string="{int(pred["pred_string"])}" '
                         f'data-fret="{int(pred["pred_fret"])}" data-pitch="{int(event["pitch"])}" '
                         f'title="#{i} · {note_name(event["pitch"])} · duration {float(event["duration"]):.2f}s">{html.escape(label)}</button>')
        kind = "同时音" if len(indices) > 1 else "单音"
        cards.append(f'<div class="event-group" data-onset="{onset:.4f}"><div class="group-time">{onset:.3f}s · {kind}</div>'
                     f'<div class="group-notes">{"".join(notes)}</div></div>')
    shown = {"soft_dp_prior": "Soft DP", "transformer": "Transformer",
             "hard": "Hard constraint", "easy_play": "Easy Play"}[key]
    comparison = ("当前显示 = Transformer 基准" if key == "transformer" else
                  f"紫色描边 = {shown} 改变 Transformer")
    return f'<div class="timeline-shell"><div class="timeline-caption">TIME-ALIGNED CHORD / EVENT GROUPS <span>同一卡片 = 同时音；{comparison}</span></div><div class="timeline">' + "".join(cards) + '</div></div>'


def fretboard_html(event=None, pred=None):
    dots = ""
    if event and pred and int(pred["pred_string"]) in range(6):
        s, f = int(pred["pred_string"]), int(pred["pred_fret"])
        left = 4 + min(f, 24) / 24 * 92
        top = 11 + s * 15.5
        dots = f'<div class="fret-dot" style="left:{left}%;top:{top}%">{f}</div>'
    strings = "".join(f'<div class="fb-string"><b>{n}</b></div>' for n in STRING_NAMES)
    return f'<div id="live-fretboard" class="fretboard">{strings}{dots}<div class="fb-hint">播放音频或选择事件以定位指板</div></div>'


def fretboard_for_index(payload, key, index):
    events, preds = payload.get("events", []), payload.get("predictions", {}).get(key, [])
    if not events:
        return fretboard_html()
    index = max(0, min(int(index), len(events) - 1))
    group = events[index].get("chord_group", index)
    selected = [(e, p) for e, p in zip(events, preds) if e.get("chord_group") == group]
    dots = []
    for event, pred in selected:
        string, fret = int(pred["pred_string"]), int(pred["pred_fret"])
        if string in range(6) and fret >= 0:
            left, top = 4 + min(fret, 24) / 24 * 92, 11 + string * 15.5
            dots.append(f'<div class="fret-dot" style="left:{left}%;top:{top}%" title="{note_name(event["pitch"])} · {string+1}弦{fret}品">{fret}</div>')
    strings = "".join(f'<div class="fb-string"><b>{n}</b></div>' for n in STRING_NAMES)
    return f'<div id="live-fretboard" class="fretboard">{strings}{"".join(dots)}<div class="fb-hint">当前和弦组：{len(selected)} 个音</div></div>'


def event_rows(payload, key):
    rows = []
    trans = payload["predictions"]["transformer"]
    soft = payload["predictions"]["soft_dp_prior"]
    for i, (e, p) in enumerate(zip(payload["events"], payload["predictions"][key])):
        legal = ", ".join(f"{STRING_NAMES[s]}弦:{f}品" for s, f in legal_strings(int(e["pitch"]))) or "—"
        rows.append([i, round(float(e["onset"]), 3), round(float(e["duration"]), 3), note_name(e["pitch"]),
                     int(e["pitch"]), STRING_NAMES[int(p["pred_string"])] if int(p["pred_string"]) in range(6) else "×",
                     int(p["pred_fret"]), "●" if int(trans[i]["pred_string"]) != int(soft[i]["pred_string"]) else "", legal])
    return pd.DataFrame(rows, columns=["#", "onset (s)", "duration (s)", "note", "MIDI", "string (1–6)", "fret", "T↔S", "legal positions"])


def probability_rows(payload, index):
    index = max(0, min(int(index or 0), len(payload.get("events", [])) - 1))
    probs = payload.get("probabilities", {})
    rows = []
    for s, name in enumerate(STRING_NAMES):
        def get(k):
            try: return round(float(probs[k][index][s]), 4)
            except (KeyError, IndexError, TypeError): return None
        rows.append([name, get("transformer"), get("dp_prior"), get("soft_dp_prior")])
    return pd.DataFrame(rows, columns=["string (1–6)", "Transformer", "DP prior", "Soft fused"])


def render(payload, method_label):
    if not payload:
        return ("", "", None, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), fretboard_html(),
                gr.update(minimum=0, maximum=1, value=0), [], None, "")
    key = METHODS[method_label]
    events, preds = payload["events"], payload["predictions"][key]
    conflicts, spans, invalid, groups = diagnostics(events, preds)
    case = payload.get("case")
    if case:
        badge = f'<span class="badge">{html.escape(case["badge"])}</span>'
        meta = f'Evaluation replay · fold {case["outer_fold"]} · frozen configuration'
        observation = case["observation"]
        if case.get("key_time") is not None:
            relative = float(case["key_time"]) - float(case.get("start", 0))
            observation += f" In this clipped display, that event is at {relative:.2f} s."
        explanation = (f'<div class="case-card"><b>{html.escape(case["role"])}</b><p>{html.escape(observation)}</p>'
                       f'<small>{html.escape(case["disclaimer"])}</small></div>')
    else:
        badge = '<span class="badge deploy">Deployment ensemble</span>'
        meta = '5 song folds × seed 0 · no held-out score claimed'
        explanation = '<div class="case-card"><b>用户上传</b><p>结果没有 accuracy 真值；标准调弦，最长 60 秒。准确度受录音域和上游音符检测影响。</p></div>'
    runtime = payload.get("runtime", {})
    total = float(runtime.get("gaps_seconds", 0)) + float(runtime.get("downstream_seconds", 0))
    header = f'<div class="result-head">{badge}<div><b>{html.escape(payload["source_name"])}</b><span>{meta}</span></div></div>'
    summary = (f'<div class="metrics"><div><strong>{len(events)}</strong><span>检测音符</span></div><div><strong>{groups}</strong><span>和弦组</span></div>'
               f'<div><strong>{total:.2f}s</strong><span>处理耗时</span></div><div><strong>{conflicts}</strong><span>弦冲突</span></div>'
               f'<div><strong>{spans}</strong><span>跨度警告</span></div><div><strong>{invalid}</strong><span>非法位置</span></div></div>')
    trans, soft = payload["predictions"]["transformer"], payload["predictions"]["soft_dp_prior"]
    diffs = [[i, note_name(e["pitch"]), int(t["pred_string"]) + 1, int(t["pred_fret"]),
              int(s["pred_string"]) + 1, int(s["pred_fret"])]
             for i, (e, t, s) in enumerate(zip(events, trans, soft)) if int(t["pred_string"]) != int(s["pred_string"])]
    diff_df = pd.DataFrame(diffs, columns=["#", "note", "Transformer string (1–6)", "fret", "Soft string (1–6)", "fret "])
    tab_path = payload.get("exports", {}).get(f"tab_{key}")
    files = [x for x in payload.get("exports", {}).values() if Path(x).is_file()]
    first = preds[0] if preds else None
    return (header, summary, tab_path, event_rows(payload, key), diff_df, probability_rows(payload, 0),
            playback_html(payload, key),
            gr.update(minimum=0, maximum=max(1, len(events)-1), value=0),
            files, explanation, timeline_html(payload, key))


def switch_method(payload, label):
    return render(payload, label)


def inspect_event(payload, label, index):
    if not payload or not payload.get("events"):
        return pd.DataFrame(), fretboard_html(), gr.update(choices=[], value=None)
    i = max(0, min(int(index or 0), len(payload["events"])-1))
    event, pred = payload["events"][i], payload["predictions"][METHODS[label]][i]
    choices = [f"{STRING_NAMES[s]}弦 · fret {f}" for s, f in legal_strings(int(event["pitch"]))]
    current = f'{STRING_NAMES[int(pred["pred_string"])]}弦 · fret {int(pred["pred_fret"])}' if int(pred["pred_string"]) in range(6) else None
    return probability_rows(payload, i), gr.skip(), gr.update(choices=choices, value=current if current in choices else (choices[0] if choices else None))


def apply_edit(payload, label, index, position):
    if not payload or not position:
        raise gr.Error("请选择事件和合法弦位。")
    i, key = int(index), METHODS[label]
    name, fret_text = position.split(" · fret ")
    string = STRING_NAMES.index(name.removesuffix("弦")); fret = int(fret_text)
    pitch = int(payload["events"][i]["pitch"])
    if (string, fret) not in legal_strings(pitch):
        raise gr.Error("该弦位不能演奏当前音高。")
    edited = json.loads(json.dumps(payload))
    edited["predictions"][key][i]["pred_string"] = string
    edited["predictions"][key][i]["pred_fret"] = fret
    out = ROOT / "outputs/stage7/user_edits" / edited.get("audio_sha256", edited["source_name"].replace("/", "_"))
    out.mkdir(parents=True, exist_ok=True)
    json_path, png_path = out / f"edited_{key}.json", out / f"edited_{key}.png"
    export_json(json_path, {"source": edited["source_name"], "method": key, "events": edited["events"], "prediction": edited["predictions"][key]})
    txt_path = out / f"edited_{key}.txt"
    export_tab_png(png_path, edited["events"], edited["predictions"][key], f"edited {key}")
    export_ascii_tab(txt_path, edited["events"], edited["predictions"][key])
    rendered = render(edited, label)
    files = list(rendered[8]) + [str(json_path), str(png_path), str(txt_path)]
    return (edited,) + rendered[:8] + (files,) + rendered[9:]


CSS = """
:root{--ink:#172033;--muted:#667085;--accent:#7656d6;--accent2:#16a6a1;--paper:#f6f7fb}
.gradio-container{max-width:1380px!important;background:radial-gradient(circle at 10% 0,#eee9ff 0,transparent 32%),var(--paper)!important;color:var(--ink)!important}
.hero{padding:38px 42px;border-radius:26px;background:linear-gradient(125deg,#17152d,#302761 58%,#155e63);color:white;box-shadow:0 22px 60px #352b7a28;margin-bottom:20px}
.hero small{letter-spacing:.18em;color:#b8f2ee!important;-webkit-text-fill-color:#b8f2ee;font-weight:700}.hero #hero-title{font-family:Georgia,"Times New Roman",serif;font-size:clamp(38px,5.5vw,66px);font-weight:700;letter-spacing:-.035em;line-height:1;margin:12px 0;background:linear-gradient(100deg,#ddd3ff 0%,#a9e8e3 58%,#f1c9a5 100%);background-clip:text;-webkit-background-clip:text;color:transparent!important;-webkit-text-fill-color:transparent!important;text-shadow:0 8px 30px #7d64dc33}.hero p{max-width:760px;color:#ddd9f8!important;-webkit-text-fill-color:#ddd9f8;font-size:16px}.hero-tags .hero-chip{display:inline-block;padding:6px 11px;border-radius:999px;background:#ffffff14;border:1px solid #ffffff55;margin:8px 5px 0 0;font-size:12px;color:#f2f0ff!important;-webkit-text-fill-color:#f2f0ff!important}.badge{display:inline-block;padding:6px 11px;border-radius:999px;margin:8px 5px 0 0;font-size:12px}.panel{background:#ffffff!important;border:1px solid #e7e8ef!important;border-radius:20px!important;box-shadow:0 9px 30px #24314d0b!important;padding:10px!important}.result-head{display:flex;align-items:center;gap:14px;padding:14px 2px}.result-head .badge{background:#ede9fe;color:#6842cf!important;border:0}.result-head .deploy{background:#dff8f4;color:#087d78!important}.result-head b{display:block;font-size:18px}.result-head span{font-size:12px;color:var(--muted)}
#audio-player [data-testid="upload-text"],#audio-player [data-testid="upload-icon"],#audio-player .or{color:#667085!important;-webkit-text-fill-color:#667085!important;font-weight:500!important}
#audio-player .upload-link{color:#2563eb!important;-webkit-text-fill-color:#2563eb!important;font-weight:750!important;text-decoration:underline;text-underline-offset:3px}
#audio-player button:hover .upload-link{color:#1d4ed8!important;-webkit-text-fill-color:#1d4ed8!important}
.metrics{display:grid;grid-template-columns:repeat(6,1fr);gap:10px}.metrics div{background:linear-gradient(180deg,#fff,#f8f8fc);border:1px solid #eaebf1;padding:14px;border-radius:15px}.metrics strong{font-size:22px;display:block}.metrics span{font-size:11px;color:var(--muted)}
.timeline-shell{background:#121426;color:white;border-radius:18px;padding:15px}.timeline-caption{font-size:11px;letter-spacing:.12em;color:#aeb4ce}.timeline-caption span{float:right;letter-spacing:0;color:#b9a8ff}.timeline{display:flex;align-items:stretch;gap:9px;overflow-x:auto;padding:17px 2px 7px}.event-group{flex:0 0 auto;min-width:94px;border:1px solid #30354f;background:#191d31;border-radius:12px;padding:7px}.event-group.active{background:#282350;border-color:#8f70ee;box-shadow:0 0 0 1px #8f70ee inset;transform:translateY(-2px)}.group-time{font-size:10px;color:#9ba4c6;text-align:center;margin-bottom:6px}.group-notes{display:flex;flex-direction:column;gap:5px}.tab-note{border:1px solid #343954;background:#222740;color:#e8e9f5;border-radius:7px;padding:6px 8px;cursor:pointer}.tab-note.changed{border-color:#a987ff;box-shadow:0 0 0 1px #7b58db inset}.event-group.active .tab-note{background:#3a3563}
.fretboard{position:relative;min-height:205px;padding:18px 4% 28px;border-radius:18px;background:linear-gradient(100deg,#231b1c,#614130);overflow:hidden}.fretboard:before{content:"";position:absolute;inset:18px 4% 28px;background:repeating-linear-gradient(90deg,transparent 0,transparent 3.9%,#d1b79280 4%,transparent 4.2%)}.fb-string{height:15.5%;border-bottom:1px solid #f1dbafaa;position:relative;color:#f5e8ce}.fb-string b{position:absolute;left:-3%;font-size:11px}.fret-dot{position:absolute;transform:translate(-50%,-50%);width:29px;height:29px;border-radius:50%;background:#9d7bff;color:white;display:grid;place-items:center;font-weight:800;box-shadow:0 0 0 4px #ffffff22}.fb-hint{position:absolute;right:5%;bottom:6px;color:#e9d8bd99;font-size:10px}.case-card{border-left:3px solid var(--accent2);padding:10px 14px;background:#effbf9;border-radius:0 12px 12px 0}.case-card p{margin:6px 0}.case-card small{color:var(--muted)}
@media(max-width:800px){.metrics{grid-template-columns:repeat(3,1fr)}.hero{padding:28px 22px}}
"""

HEAD = """<script>setInterval(()=>{const upload=document.querySelector('#audio-player [data-testid="upload-text"]');if(upload&&!upload.querySelector('.upload-link')){for(const node of [...upload.childNodes]){if(node.nodeType===3&&node.textContent.includes('点击上传')){const parts=node.textContent.split('点击上传');node.replaceWith(document.createTextNode(parts[0]),Object.assign(document.createElement('span'),{className:'upload-link',textContent:'点击上传'}),document.createTextNode(parts.slice(1).join('点击上传')));break}}}const audios=[...document.querySelectorAll('#audio-player audio')];const a=audios.find(x=>!x.paused)||audios.find(x=>x.currentTime>0)||audios[0];if(!a)return;const groups=[...document.querySelectorAll('.event-group')];let active=null;for(const g of groups){if(Number(g.dataset.onset)<=a.currentTime)active=g;else break}groups.forEach(g=>g.classList.toggle('active',g===active));if(active){active.scrollIntoView({behavior:'smooth',block:'nearest',inline:'center'});const fb=document.querySelector('#live-fretboard');if(fb){fb.querySelectorAll('.fret-dot').forEach(d=>d.remove());for(const note of active.querySelectorAll('.tab-note')){const s=Number(note.dataset.string),f=Number(note.dataset.fret);if(s>=0&&s<6&&f>=0){const dot=document.createElement('div');dot.className='fret-dot';dot.style.left=`${4+Math.min(f,24)/24*92}%`;dot.style.top=`${11+s*15.5}%`;dot.textContent=f;fb.appendChild(dot)}}const hint=fb.querySelector('.fb-hint');if(hint)hint.textContent=`播放位置 ${a.currentTime.toFixed(2)} s · 当前组 ${active.querySelectorAll('.tab-note').length} 个音`}}},120);</script>"""


with gr.Blocks(title="FretFlow · Guitar Audio to Tablature") as demo:
    state = gr.State()
    gr.HTML('<section class="hero"><small>DEEP LEARNING · EXPLAINABLE MUSIC AI</small><div id="hero-title">FretFlow</div><p>将吉他音频转换为可演奏六线谱，并比较 Transformer、Soft DP 与结构硬约束的弦位选择。</p><div class="hero-tags"><span class="hero-chip">Standard tuning</span><span class="hero-chip">WAV / MP3 / M4A</span><span class="hero-chip">≤ 60 seconds</span><span class="hero-chip">5-fold deployment ensemble</span></div></section>')
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, elem_classes="panel"):
            gr.Markdown("### 01 · 输入音频")
            audio = gr.File(label="吉他录音 · WAV / MP3 / M4A", type="filepath", file_types=[".wav", ".mp3", ".m4a"], elem_id="audio-player")
            with gr.Row():
                analyse_btn = gr.Button("分析音频", variant="primary", size="lg", scale=3)
                reset_btn = gr.Button("重新上传音频", variant="secondary", size="lg", scale=1)
        with gr.Column(scale=3, elem_classes="panel", visible=bool(CASE_MAP)):
            gr.Markdown("### 冻结研究案例")
            case_choice = gr.Dropdown(choices=[(f'{c["role"]} · {c["track_id"]}', c["slug"]) for c in CASE_MAP.values()], value=next(iter(CASE_MAP), None), label="选择案例")
            load_btn = gr.Button("加载案例", variant="secondary")
            gr.Markdown("案例使用对应 outer fold 的冻结结果，可显示 truth 语境；用户上传走固定 5-fold ensemble。")
    header = gr.HTML()
    summary = gr.HTML()
    with gr.Row():
        method = gr.Radio(list(METHODS), value="Soft DP", label="输出方法")
    timeline = gr.HTML()
    fretboard = gr.HTML('<p>加载案例或分析音频后，在此播放动态六线谱。</p>', js_on_load=PLAYBACK_JS)
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_classes="panel"):
            tab_img = gr.Image(label="六线谱时间轴", type="filepath")
        with gr.Column(scale=4, elem_classes="panel"):
            event_index = gr.Slider(0, 1, step=1, value=0, label="检查事件（查看概率与合法弦位）")
            explanation = gr.HTML()
    with gr.Tabs():
        with gr.Tab("事件明细"):
            events_df = gr.Dataframe(interactive=False, wrap=True)
        with gr.Tab("Transformer ↔ Soft"):
            diff_df = gr.Dataframe(interactive=False)
        with gr.Tab("逐弦概率与手动修正"):
            probs_df = gr.Dataframe(interactive=False)
            position = gr.Radio([], label="合法弦位")
            edit_btn = gr.Button("应用修正并生成新导出")
    downloads = gr.File(label="导出 MIDI / JSON / TAB", file_count="multiple")

    outputs = [header, summary, tab_img, events_df, diff_df, probs_df, fretboard, event_index, downloads, explanation, timeline]
    load_btn.click(open_case, case_choice, [audio, state, method] + outputs)
    analyse_btn.click(analyse, audio, [state, method] + outputs)
    reset_btn.click(reset_upload, outputs=[audio, state, method] + outputs)
    method.change(switch_method, [state, method], outputs)
    event_index.change(inspect_event, [state, method, event_index], [probs_df, fretboard, position])
    edit_btn.click(apply_edit, [state, method, event_index, position], [state] + outputs)


if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=7860, css=CSS + PLAYBACK_CSS, head=HEAD,
                        allowed_paths=[str(ROOT / "web/assets")] if CASE_MAP else [])
