"""Local human-review UI for the frozen GOAT calibration clips.

No model is loaded. Reviews are saved atomically after every explicit save.
The fixed gates below are declared before human labels are inspected.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/processed/stage8/goat"
MANIFEST = BASE / "calibration_review_manifest.json"
SAMPLE = BASE / "calibration_sample.json"
RESULTS = BASE / "calibration_results.json"

FIELDS = ("audio_onset_ok", "audio_duration_ok", "pitch_ok", "string_fret_ok")
LABELS = {"通过": True, "失败": False, "无法判断": None}
REVERSE_LABELS = {True: "通过", False: "失败", None: "无法判断"}
GATES = {
    "audio_onset_ok": {"min_pass_rate": 0.95, "max_unknown_rate": 0.10},
    "audio_duration_ok": {"min_pass_rate": 0.90, "max_unknown_rate": 0.10},
    "pitch_ok": {"min_pass_rate": 0.98, "max_unknown_rate": 0.10},
    "string_fret_ok": {"min_pass_rate": 1.00, "max_unknown_rate": 0.10},
}
STRING_NAMES = {0: "1弦/高E", 1: "2弦/B", 2: "3弦/G", 3: "4弦/D", 4: "5弦/A", 5: "6弦/低E"}


def load_payloads() -> tuple[dict, dict]:
    return (json.loads(MANIFEST.read_text(encoding="utf-8")),
            json.loads(SAMPLE.read_text(encoding="utf-8")))


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.stem + "_", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name): os.unlink(temp_name)


def sample_lookup(sample: dict) -> dict[tuple[str, int], dict]:
    return {(category, index): row for category in ("single_note", "polyphonic_group", "cross_group_sustain")
            for index, row in enumerate(sample[category])}


def event_table(row: dict) -> list[list[Any]]:
    events = row.get("events") or [row["event"]]
    return [[e["pitch"], STRING_NAMES.get(e["string"], str(e["string"])), e["fret"],
             round(e["onset"], 4), round(e["duration"], 4), ", ".join(e.get("techniques", [])) or "普通音"]
            for e in events]


def progress_text(manifest: dict, index: int) -> str:
    completed = sum(all(clip["review"].get(field, "missing") != "missing" for field in FIELDS)
                    for clip in manifest["clips"])
    return f"第 {index + 1} / {len(manifest['clips'])} 条 · 已完整填写 {completed} 条"


def clip_view(manifest: dict, sample: dict, index: int):
    index = max(0, min(int(index), len(manifest["clips"]) - 1))
    clip = manifest["clips"][index]
    row = sample_lookup(sample)[(clip["category"], clip["sample_index"])]
    review = clip["review"]
    description = (f"### {clip['category']} · {clip['item']}\n"
                   f"原音频区间 `{clip['source_onset']:.3f}–{clip['source_end']:.3f}s`；"
                   f"片段内目标起点约 `{clip['source_onset'] - clip['clip_start']:.3f}s`。\n\n"
                   f"目标组有 **{clip.get('target_event_count', '?')}** 个音；完整上下文参考包含 "
                   f"**{clip.get('context_reference_event_count', '?')}** 个标注事件。\n\n"
                   "**只检查肉耳明显错误，不估计毫秒差。** 先听真实 DI，再听合成参考音；"
                   "目标音大致出现在相同位置且音高/音数相符即可通过。")
    audio = str((ROOT / clip["file"]).resolve())
    reference = str((ROOT / clip["reference_file"]).resolve())
    radios = [REVERSE_LABELS[review.get(field)] if field in review else None for field in FIELDS]
    return (index, progress_text(manifest, index), description, audio, reference, event_table(row), *radios,
            review.get("reviewer_note", ""))


def save_review(manifest: dict, index: int, onset, duration, pitch, string_fret, note: str) -> dict:
    values = (onset, duration, pitch, string_fret)
    for field, value in zip(FIELDS, values):
        if value not in LABELS:
            raise ValueError("四项检查都必须选择：通过、失败或无法判断")
        manifest["clips"][int(index)]["review"][field] = LABELS[value]
    manifest["clips"][int(index)]["review"]["reviewer_note"] = note or ""
    atomic_json(MANIFEST, manifest)
    return manifest


def summarize(manifest: dict) -> dict:
    metrics = {}
    complete = True
    for field in FIELDS:
        values = [clip["review"].get(field, "missing") for clip in manifest["clips"]]
        missing = sum(v == "missing" for v in values)
        complete &= missing == 0
        known = [v for v in values if isinstance(v, bool)]
        unknown = sum(v is None for v in values)
        pass_rate = sum(v is True for v in known) / len(known) if known else None
        unknown_rate = unknown / len(values) if values else None
        gate = GATES[field]
        passed = (missing == 0 and pass_rate is not None and pass_rate >= gate["min_pass_rate"]
                  and unknown_rate <= gate["max_unknown_rate"])
        metrics[field] = {"pass": sum(v is True for v in known), "fail": sum(v is False for v in known),
                          "unknown": unknown, "missing": missing, "pass_rate_known": pass_rate,
                          "unknown_rate": unknown_rate, "gate": gate, "gate_pass": passed}
    failed_clips = [{"index": i, "file": clip["file"], "review": clip["review"]}
                    for i, clip in enumerate(manifest["clips"])
                    if any(clip["review"].get(field) is False for field in FIELDS)]
    return {"status": "PASS" if complete and all(v["gate_pass"] for v in metrics.values()) else
            ("FAIL" if complete else "INCOMPLETE"), "predeclared_gates": GATES,
            "metrics": metrics, "failed_clips": failed_clips,
            "interpretation": "Calibration quality gate only; no model predictions were run."}


def build_app():
    import gradio as gr
    manifest, sample = load_payloads()
    with gr.Blocks(title="GOAT S8-B2 人工校准") as app:
        gr.Markdown("# GOAT S8-B2 人工校准\n**不需要听出几十毫秒的差异。** 只检查明显错位、错音、漏音或多音。先听真实 DI，再听合成参考音；无法判断就选择“无法判断”。")
        state = gr.State(manifest)
        index = gr.Number(value=0, visible=False)
        progress = gr.Markdown()
        description = gr.Markdown()
        audio = gr.Audio(type="filepath", label="真实 DI 校准片段", interactive=False)
        reference = gr.Audio(type="filepath", label="完整上下文合成参考音（用于音高/音数 A/B）", interactive=False)
        table = gr.Dataframe(headers=["MIDI pitch", "弦", "品", "原音频 onset", "duration", "技巧"],
                             datatype=["number", "str", "number", "number", "number", "str"], interactive=False)
        with gr.Row():
            onset = gr.Radio(list(LABELS), label="起音是否有肉耳明显错位")
            duration = gr.Radio(list(LABELS), label="持续时间是否明显不合理")
            pitch = gr.Radio(list(LABELS), label="音高/和弦")
            string_fret = gr.Radio(list(LABELS), label="弦品标注")
        note = gr.Textbox(label="备注", placeholder="记录提前/滞后、漏音、额外音、技巧或无法判断的原因")
        with gr.Row():
            previous = gr.Button("← 保存并上一条")
            save = gr.Button("保存当前", variant="secondary")
            next_button = gr.Button("保存并下一条 →", variant="primary")
        result = gr.JSON(label="校准汇总与门槛")

        outputs = [index, progress, description, audio, reference, table, onset, duration, pitch, string_fret, note]
        app.load(lambda: clip_view(manifest, sample, 0), outputs=outputs)

        def act(current_manifest, current_index, a, d, p, sf, n, delta):
            current_manifest = save_review(current_manifest, int(current_index), a, d, p, sf, n)
            target = max(0, min(int(current_index) + delta, len(current_manifest["clips"]) - 1))
            summary = summarize(current_manifest)
            atomic_json(RESULTS, summary)
            return (current_manifest, *clip_view(current_manifest, sample, target), summary)

        inputs = [state, index, onset, duration, pitch, string_fret, note]
        previous.click(lambda *args: act(*args, -1), inputs=inputs, outputs=[state, *outputs, result])
        save.click(lambda *args: act(*args, 0), inputs=inputs, outputs=[state, *outputs, result])
        next_button.click(lambda *args: act(*args, 1), inputs=inputs, outputs=[state, *outputs, result])
    return app


if __name__ == "__main__":
    build_app().launch(server_name="127.0.0.1", server_port=7861, inbrowser=False)
