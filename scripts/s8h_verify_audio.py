"""Recompute saved audio scores without executing any prediction."""
import json
import sys
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from s8h_audio_diagnostic import OUT, TRUTH, write
from web.model_registry import file_sha256
from evaluation.note_matching import match_notes
from evaluation.end_to_end_metrics import (
    annotate_matched_with_strings, end_to_end_metrics, matched_string_metrics, aggregate_tracks,
)


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text())
    for name, digest in protocol['artifacts'].items():
        assert file_sha256(ROOT / name) == digest, name
    protocol_hash = file_sha256(OUT / 'protocol.json')
    truth = defaultdict(list)
    for line in TRUTH.read_text().splitlines():
        event = json.loads(line)
        truth[event['track_id']].append(event)
    results = json.loads((OUT / 'results.json').read_text())
    assert results['protocol_sha256'] == protocol_hash
    rows = []
    for tid in sorted(truth):
        doc = json.loads((OUT / 'tracks' / f'{tid}.json').read_text())
        assert doc['protocol_sha256'] == protocol_hash
        events = doc['events']
        for tolerance in (.05, .1):
            match = match_notes(truth[tid], events, track_id=tid, onset_tolerance=tolerance)
            for method in protocol['comparison']:
                preds = doc['predictions'][method]
                assert len(preds) == len(events)
                annotated = [dict(e, **p) for e, p in zip(events, preds)]
                pairs = annotate_matched_with_strings(match, truth[tid], annotated)
                metric = end_to_end_metrics(match, truth[tid], annotated, pairs)
                if not events:
                    metric['note_f1'] = metric['note_string_f1'] = 0.0
                metric.update(method=method, matched_string=matched_string_metrics(pairs))
                assert metric in doc['scores']
                rows.append(metric)
    assert rows == results['rows'] and len(rows) == 48
    for summary in results['summaries']:
        subset = [r for r in rows if r['method'] == summary['method'] and
                  r['onset_tolerance_sec'] == summary['onset_tolerance_sec']]
        assert len(subset) == 12
        assert dict(method=summary['method'], onset_tolerance_sec=summary['onset_tolerance_sec'],
                    **aggregate_tracks(subset)) == summary
    write(OUT / 'verification.json', {
        'status': 'PASS_SAVED_SCORE_INTEGRITY_ALIGNMENT_STILL_UNVERIFIED',
        'tracks': 12, 'truth_events': sum(map(len, truth.values())), 'metric_rows': 48,
        'model_inference_executed': False, 'protocol_sha256': protocol_hash,
        'results_sha256': file_sha256(OUT / 'results.json'),
        'track_hashes': {p.name: file_sha256(p) for p in sorted((OUT / 'tracks').glob('*.json'))},
        'checks': ['frozen artifact hashes', 'recomputed matches and scores', 'equal track summaries'],
    })
    report = '''# S8-H EGSet12 完整音频诊断（2026-10-10）

## 范围

12 首完整 WAV，1,567 个标注音符；同一位演奏者。此前已查看该来源的 oracle 弦位结果，因此本次为版本化探索性扩展。协议在本次音频预测前冻结；未调整模型、GAPS 阈值、DP 参数或时间偏移。

使用冻结的 Stage7 五折 seed0 部署集成，与 S8-G 的 15 个单模型统计口径不同，不能直接横向比较。输入特征全部来自预测音符；30 ms 首音锚定和弦分组，beat_phase=0。完整录音不受网页上传 60 秒限制。未执行 GOAT 音频评分。

## 暂定结果（逐曲等权）

| onset 容差 | 音符 F1 | Transformer 音符+弦位 F1 | fixed soft 音符+弦位 F1 |
|---|---:|---:|---:|
| 50 ms | 0.8936 | 0.5579 | 0.5720 |
| 100 ms（敏感性） | 0.9113 | 0.5701 | 0.5850 |

50 ms 下 fixed soft 比 Transformer 高 0.0141（1.41 个百分点）。这不构成跨演奏者泛化或显著性结论。音符+弦位 F1 需要 pitch、onset、string 同时正确；offset/duration 不参与匹配，不能称作完整节奏与时值精度。

## 验证与限制

27 项已有音符匹配/端到端指标测试通过。保存结果的 12 首、48 行指标已通过独立重算、冻结输入 SHA256 和计数守恒核对；复核未重新推理。

声学对齐尚未独立验收，以上是直接使用发布标注时间的暂定评分。较高音符 F1 不能替代对齐验收。没有利用预测结果优化对齐、选择时间偏移、删除曲目或重新调参。原 S8-G 注册表继续锁定。

## 下一步

先补齐 EGSet12 与 GOAT 的独立声学对齐证据：冻结抽样方案，检查原始波形/频谱与标注 onset 的对应，记录审核来源和偏差分布；不能通过扫时间偏移最大化测试 F1 来验收。通过后再冻结新的正式端到端协议。对齐不通过时保留诊断结果并明确限制，不强行升级结论。真实演奏者可弹性评价仍未完成。
'''
    (OUT / 'S8H_AUDIO_REPORT.md').write_text(report, encoding='utf-8')
    current = ROOT / 'outputs/stage8/DATA_READINESS_CURRENT.md'
    body = current.read_text(encoding='utf-8')
    note = '> 2026-10-10 S8-H：EGSet12 12 首完整音频探索性诊断已完成。50 ms 下音符 F1=0.8936，fixed soft 音符+弦位 F1=0.5720；声学对齐未独立验收，不能升级为正式端到端结论。见 `experiments/audio_diagnostic_v1/S8H_AUDIO_REPORT.md`。GOAT 音频未运行。\n\n'
    if note not in body:
        head, rest = body.split('\n', 1)
        body = head + '\n' + note + rest
        body = body.replace('音频到 TAB 端到端外部评测未运行。',
                            '正式音频到 TAB 端到端外部评测未验收；S8-H 已完成 EGSet12 暂定诊断。')
        current.write_text(body, encoding='utf-8')
    print('PASS: 12 tracks, 48 score rows, frozen inputs; report written')


if __name__ == '__main__':
    main()
