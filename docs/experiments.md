# Experiments and setup

## GuitarSet symbolic workflow

1. Download the official annotation ZIP from [GuitarSet on Zenodo](https://zenodo.org/records/3371780).
2. Generate symbolic events and the grouped split.

   ```bash
   python scripts/prepare_guitarset.py annotation.zip
   python scripts/s55d_song_split_v2.py
   ```

   Events are stored in `data/processed/events_all.jsonl`. The annotation adapter extracts each string's MIDI notes and beat positions, rounds pitches, and groups onsets within 30 ms of the first onset of each group. Strings use indices 0 (high E) through 5 (low E). The split keeps every performance of one lead sheet together and assigns 20/4/6 sheets to train/validation/test in each outer fold.
3. Train each model for folds 0–4 and seeds 0–2. For example:

   ```bash
   python scripts/s55e_train_song.py --model transformer --fold 0 --seed 0
   python scripts/s55e_train_song.py --model mlp --fold 0 --seed 0
   ```

   Checkpoints go to `checkpoints/stage5_5/`. For offline audio application setup, train the five transformer folds for seed 0.
4. To reproduce protocol selection in a fresh run, run the following commands after training all 15 Transformer checkpoints. The packaged JSON files preserve the original selected settings for use with the original backbone recipe.

   ```bash
   python scripts/s55e_tune_dp_song.py
   python scripts/s55i_freeze_protocol.py
   python scripts/s55i_build_song_priors.py
   python scripts/s55i_tune_song_soft.py
   ```

The historical evaluation scripts expect precomputed artifacts for some comparisons. See the imports and file constants in `scripts/s55e_evaluate_song.py` and `scripts/s55i_evaluate_song_soft.py` before rerunning the full suite. The public workflow uses the original symbolic extraction and split logic. Training on different hardware or library releases can yield different checkpoints.

## Decoder comparisons

- **Transformer** uses contextual note features and a per-note pitch legality mask.
- **Mask only** limits each note to strings appearing in feasible chord states and applies flat scores on that support.
- **Fixed soft** multiplies neural scores by an exponential penalty derived from minimum DP path costs. The costs score fret span, position, open strings, and movement. Fold-specific parameters are selected on validation data.
- **Hard structure** selects a joint injective assignment using neural scores. Its group collision guarantee applies to feasible decoded onset groups. Sustained notes can still collide across groups.

Main symbolic accuracy gives each track equal weight. Supported-class macro-F1 averages strings present in the track's truth. GuitarSet confidence intervals resample lead sheets after averaging seeds within tracks. The additional GuitarSet cost and data-budget experiments use previously inspected folds and are exploratory. The frozen external annotated-note score uses work groups as the unit of analysis. Audio scores match pitch and onset within the stated tolerance and omit offset accuracy.

## Audio application

Install `requirements-web.txt` and supply:

| File | Origin |
| --- | --- |
| `checkpoints/guitar-gaps.pth` | Guitar checkpoint used by the [GAPS model package](https://github.com/xavriley/hf_midi_transcription) |
| `checkpoints/stage5_5/song_transformer_fold{0..4}_seed0.pt` | Five seed-zero backbones from the symbolic training workflow |
| `outputs/stage5_5/song_dp_weights_by_fold.json` | Fold-specific DP parameters, supplied in this repository |
| `outputs/stage5_5/song_soft_selected_params.json` | Fold-specific fusion strengths, supplied in this repository |

The browser app can start before models are installed. Inference loads the weights on the first upload. The research-case picker appears if a locally generated case manifest is available. The upload path uses a five-model probability ensemble. It has no reference annotations for user audio. Span and collision counts are structural proxies, and Easy Play is a heuristic display mode.

## Data and attribution

- [GuitarSet](https://zenodo.org/records/3371780) provides annotated development recordings. The symbolic path needs only the annotation archive. Historic audio evaluation scripts use microphone-audio Parquet shards at `data/raw/guitarset_parquet/` with the metadata format documented in `src/data/extract_events.py`.
- [GAPS](https://arxiv.org/abs/2408.08653) supplies the frozen upstream note detector. Obtain its checkpoint from the associated upstream distribution.
- [GOAT](https://ismir2025program.ismir.net/poster_245.html) and [EGSet12](https://robust-guitar-tabs.github.io/) supply external annotated-note test material. The protocol and adapters are preserved for inspection. The saved external evaluation was re-locked after scoring.
- [Guitar-TECHS](https://arxiv.org/abs/2501.03720) supplies MIDI-note validation excerpts. Project-specific filtered external events, recordings, and AnimeTAB source scores are outside this code release.
