"""Build a versioned, checked Stage 8 inventory without model inference."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/processed/stage8'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    external = [json.loads(s) for s in (BASE / 'external_events.jsonl').read_text(encoding='utf-8').splitlines()]
    groups = json.loads((BASE / 'external_groups.json').read_text(encoding='utf-8'))['groups']
    entries = []
    gs = ROOT / 'data/processed/events_all.jsonl'
    rows = [json.loads(s) for s in gs.read_text(encoding='utf-8').splitlines()]
    assert all([64,59,55,50,45,40][r['string']] + r['fret'] == r['pitch'] for r in rows)
    entries.append(dict(id='guitarset', role='development_only', status='ready_development',
                        events=str(gs.relative_to(ROOT)).replace('\\','/'), events_sha256=digest(gs),
                        tracks=len({r['track_id'] for r in rows}), event_count=len(rows),
                        split='data/processed/splits_song_v2.json', predictions_allowed=True))
    for source in ['guitar_techs', 'egset12']:
        selected = []
        for row in external:
            if row['source'] != source: continue
            row = dict(row)
            assert [40,45,50,55,59,64][row['string']] + row['fret'] == row['pitch']
            row['source_string_low_to_high'] = row['string']
            row['string'] = 5 - row['string']
            assert [64,59,55,50,45,40][row['string']] + row['fret'] == row['pitch']
            selected.append(row)
        path = BASE / (source + '_events_high_to_low_v2.jsonl')
        path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in selected), encoding='utf-8')
        relevant = [g for g in groups if g['source'] == source]
        missing = []
        for group in relevant:
            for p in [group['annotation']] + ([group['audio']] if 'audio' in group else group.get('audio_variants', [])):
                if not (ROOT / p).is_file(): missing.append(p)
        quality_file = ROOT/'outputs/stage8/guitar_techs_quality_audit.json'
        adapter_file = ROOT/'outputs/stage8/guitar_techs_feature_adapter_audit.json'
        techs_audit = source == 'guitar_techs' and quality_file.exists() and adapter_file.exists() and \
                      json.loads(quality_file.read_text(encoding='utf-8'))['outside_audio_bounds'] == 0 and \
                      json.loads(adapter_file.read_text(encoding='utf-8'))['dp_groups_without_state'] == 0 and \
                      (BASE/'guitar_techs_events_core_d_v3.jsonl').exists()
        entries.append(dict(id=source, role='external_validation' if source=='guitar_techs' else 'locked_secondary_test',
                            status='ready_symbolic_string_validation_audio_e2e_locked' if techs_audit else 'schema_normalized_quality_gate_pending', events=str(path.relative_to(ROOT)).replace('\\','/'),
                            events_sha256=digest(path), event_count=len(selected), tracks=len(relevant),
                            eligible_event_count=sum(r['core_eligible'] for r in selected),
                            missing_referenced_files=missing, predictions_allowed=bool(techs_audit),
                            allowed_prediction_scopes=['S8_D_oracle_MIDI_note_to_string_validation'] if techs_audit else [],
                            prohibited_prediction_scopes=['audio_to_note_end_to_end', 'ordinary_technique_only_claim'] if techs_audit else [],
                            blockers=['audio_e2e_requires_alignment_correction', 'ordinary_technique_subset_not_identifiable'] if techs_audit else
                                     ['timing_and_technique_validation', 'work_identity_audit', 'feature_adapter_validation'],
                            performer_group='P3_music' if techs_audit else None,
                            feature_ready_events='data/processed/stage8/guitar_techs_events_feature_ready_v3.jsonl' if techs_audit else None,
                            core_d_events='data/processed/stage8/guitar_techs_events_core_d_v3.jsonl' if techs_audit else None))
    feasibility = json.loads((ROOT/'outputs/stage8/goat_feasibility.json').read_text(encoding='utf-8'))
    goat_v4 = ROOT/'data/processed/stage8/goat/adapter_score_time_v4_audit.json'
    goat_v4_audit = json.loads(goat_v4.read_text(encoding='utf-8')) if goat_v4.exists() else None
    goat_manifest_path = ROOT/'data/processed/stage8/goat/test_population_v4_frozen.json'
    goat_manifest = json.loads(goat_manifest_path.read_text(encoding='utf-8')) if goat_manifest_path.exists() else None
    goat_pass_path = ROOT/'outputs/stage8/goat_data_acceptance_v4.json'
    goat_pass = goat_manifest is not None and goat_pass_path.exists() and \
                json.loads(goat_pass_path.read_text(encoding='utf-8'))['status'] == 'PASS_LOCKED'
    entries.append(dict(id='goat', role='locked_primary_external_test',
                        status='data_gate_pass_model_eval_locked' if goat_pass else 'score_time_mapping_provisional',
                        archive='data/raw/stage8/GOAT.zip', archive_exists=(ROOT/'data/raw/stage8/GOAT.zip').is_file(),
                        archive_bytes=(ROOT/'data/raw/stage8/GOAT.zip').stat().st_size,
                        archived_expected_sha256=feasibility.get('archive_sha256'),
                        raw_items=172, standard_capo0_aligned_candidates=130,
                        final_test_count=goat_manifest['primary_items'] if goat_pass else None,
                        events='data/processed/stage8/goat/events_primary_v4_locked.jsonl' if goat_pass else None,
                        events_sha256=goat_manifest['artifacts_sha256']['primary_events'] if goat_pass else None,
                        sensitivity_events='data/processed/stage8/goat/events_sensitivity_v4_locked.jsonl' if goat_pass else None,
                        locked_manifest='data/processed/stage8/goat/test_population_v4_frozen.json' if goat_pass else None,
                        diagnostics_only='data/processed/stage8/goat/events_score_time_v4_candidates.jsonl',
                        provisional_mapped_items=goat_v4_audit['mapped_items'] if goat_v4_audit else None,
                        provisional_mapped_events=goat_v4_audit['events'] if goat_v4_audit else None,
                        provisional_core_events=goat_v4_audit['core_events'] if goat_v4_audit else None,
                        predictions_allowed=False,
                        blockers=['model_and_protocol_freeze_before_external_predictions'] if goat_pass else
                                 ['goat_data_acceptance']))
    anime_accept_path = ROOT/'outputs/stage8/S8E_ANIMETAB_DATA_ACCEPTANCE.json'
    anime_accept = json.loads(anime_accept_path.read_text(encoding='utf-8')) if anime_accept_path.exists() else None
    anime_ready = anime_accept is not None and anime_accept.get('status') == 'PASS_SCOPED_INTERNAL_NONCOMMERCIAL_SYMBOLIC_TRAINING' and \
                  (ROOT/anime_accept['event_file']).exists() and digest(ROOT/anime_accept['event_file']) == anime_accept['event_sha256']
    entries.extend([
        dict(id='synthtab_symbolic',role='S8_E_original_symbolic_pretraining_source',status='unavailable_symbolic_package_not_acquired',
             code='external/SynthTab', code_readme_exists=(ROOT/'external/SynthTab/README.md').is_file(),
             expected_package='all_jams_midi_V2_60000_tracks.zip', expected_bytes=1113087972,
             official_baidu_share_file_confirmed=True, predictions_allowed=False,
             omitted_reason='original source presently unavailable; S8-E reopened with AnimeTAB candidate audit',
             blockers=[]),
        dict(id='dadagp',role='fallback_only_same_origin_as_synthtab',status='not_acquired',predictions_allowed=False),
        dict(id='animetab',role='S8_E_recovery_symbolic_pretraining',
             status='ready_scoped_internal_noncommercial_training' if anime_ready else 'candidate_final_gate_pending',
             audit='outputs/stage8/S8E_ANIMETAB_CANDIDATE_AUDIT.json',
             recovery_decision='outputs/stage8/S8E_RECOVERY_DATA_DECISION.md',
             acceptance='outputs/stage8/S8E_ANIMETAB_DATA_ACCEPTANCE.json',
             events='data/processed/stage8/animetab/events_training_candidate_v2.jsonl',
             events_sha256=anime_accept['event_sha256'] if anime_ready else None,
             original_full_songs=403, qualified_works=anime_accept['works'] if anime_ready else None,
             eligible_events=anime_accept['events'] if anime_ready else None,
             training_allowed=bool(anime_ready), training_scope='internal_noncommercial_course_research_only',
             raw_score_redistribution_allowed=False, predictions_allowed=False,
             limitations=['not_equivalent_to_original_synthtab_scale',
                          'underlying_composition_rights_not_independently_certified']),
        dict(id='gaps',role='existing_frozen_upstream_checkpoint',status='reuse_stage6_checkpoint_no_dataset_download',
             dataset_is_independent_test=False),
        dict(id='self_recorded_or_human_playability',role='optional_S8_F',status='not_collected',predictions_allowed=False),
    ])
    payload=dict(version='readiness_v4_in_v3_path', status='DEVELOPMENT_READY_EXTERNAL_TEST_LOCKED',
                 string_convention='0=high_E_64;5=low_E_40',
                 raw_retention='retain_all; no raw deletions',
                 goat_screen_policy='old 75/76/101 heuristic sets superseded; v4 primary 76 independently regenerated and frozen',
                 datasets=entries)
    target=ROOT/'configs/stage8/data_registry_v3.json'
    target.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(payload,ensure_ascii=False,indent=2))


if __name__ == '__main__': main()
