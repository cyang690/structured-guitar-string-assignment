# Reproduction guide

## Archived numerical results

`python scripts/summarize_results.py --output runs/paper_results.json` reads the saved metrics in [`results/frozen/`](../results/frozen/). It generates machine-readable means, effect sizes, and confidence intervals. The records contain metric values and public GuitarSet recording identifiers or anonymous external work indices. Recording audio, note-level labels, and source scores are obtained separately.

| Evidence | Archived inputs | Recalculation |
| --- | --- | --- |
| GuitarSet held-out benchmark | Per-track scores for all six methods and three training seeds | Main table and paired intervals for fixed vs. Transformer, Transformer vs. MLP, and hard decoding vs. Transformer |
| Support and cost controls | Per-track scores by training seed | Flat support, shuffled costs, strength changes, graded corruption, and four cost-term ablations |
| Training budgets | Per-track scores for four nested budgets and two alternative 10% subsets | Fixed-minus-mask means, intervals, and the paired 10%-minus-100% contrast |
| GOAT and EGSet12 | Mean method scores for each work group | Equal-work means and paired adaptive-minus-fixed bootstrap intervals |
| GuitarSet audio | Per-recording method scores averaged across training seeds | Solo and accompaniment means and paired note-plus-string F1 intervals |

The symbolic summaries give each recording equal weight and average repeated training seeds within each recording. Paired intervals resample whole lead sheets. The external summaries resample groups of works. Reported intervals use 10,000 paired draws.

## GuitarSet from annotations

1. Obtain the official JAMS annotation ZIP from [Zenodo](https://zenodo.org/records/3371780).
2. Run `python scripts/prepare_guitarset.py annotation.zip`. The adapter writes `data/processed/events.jsonl` with 360 recordings and 62,476 note events.
3. Use the checked-in [split](../configs/guitarset_splits.json) and [decoder settings](../configs/guitarset_decoders.json). Each outer fold keeps performances of the same lead sheet together and uses 20 training, four validation, and six held-out sheets. To independently regenerate the split and its audit, run `python scripts/make_splits.py`.
4. Train all model and fold combinations. Example for a POSIX shell:

   ```bash
   for model in transformer mlp; do
     for fold in 0 1 2 3 4; do
       for seed in 0 1 2; do
         python scripts/train_guitarset.py --model "$model" --fold "$fold" --seed "$seed"
       done
     done
   done
   python scripts/evaluate_guitarset.py --interventions
   python scripts/summarize_results.py --input runs/guitarset.json --output runs/guitarset_summary.json
   ```

   In PowerShell, the same training sweep is:

   ```powershell
   foreach ($model in 'transformer','mlp') {
     foreach ($fold in 0..4) {
       foreach ($seed in 0..2) {
         python scripts/train_guitarset.py --model $model --fold $fold --seed $seed
       }
     }
   }
   ```

The evaluator reads annotations, the selected decoder settings, and checkpoints. It computes the rule baselines, MLP, Transformer, fixed soft fusion, support-only mask, and hard chord decoding. With `--interventions` it also recomputes the permutations, corruptions, strength controls, and term ablations. It writes per-track scores to `runs/guitarset.json`.

Training uses AdamW at learning rate 0.001, weight decay 0.0001, and early stopping with patience 20 over a maximum of 200 epochs. The original environment used Python 3.11 and PyTorch 2.5.1 with CUDA 12.1. Use a compatible PyTorch wheel for your hardware. Training on another device or library version may produce different checkpoints.

The six-method table and the cost interventions were rerun against the original checkpoints. The [checkpoint hashes](../results/frozen/guitarset_checkpoint_hashes.json) identify those artifacts. Downloadable metric records support exact numerical checks without the checkpoint binaries.

### Training budgets

Use `--percent 10`, `25`, or `50` with the Transformer trainer. Each fraction keeps complete training lead sheets in the same seeded order. The 10% alternative subsets use `--subset 1` and `--subset 2`. Evaluate using the same budget and subset arguments:

```bash
python scripts/train_guitarset.py --model transformer --fold 0 --seed 0 --percent 10
python scripts/evaluate_guitarset.py --fold 0 --seed 0 --percent 10 --output runs/10pct.json
python scripts/summarize_results.py --input runs/10pct.json
```

After training all five folds and three seeds for a budget, omit `--fold` and `--seed` from the evaluation command to score the full population. The 100% condition reuses the full-data checkpoints. To compare a complete low-budget run with the complete full-data run, use `python scripts/summarize_results.py --budget runs/10pct.json runs/guitarset.json`. The command pairs the gain from costs across the same held-out tracks, folds, and seeds.

## External and audio evidence

The [GOAT](https://ismir2025program.ismir.net/poster_245.html) and [EGSet12](https://robust-guitar-tabs.github.io/) tables evaluate string assignment given annotated notes. The primary GOAT population has 76 groups, the wider sensitivity set has 104, and EGSet12 has 12 excerpts. The frozen-work CSV supports verification of means and intervals. Reexecuting external inference requires the exact filtered, aligned inputs and frozen adaptive checkpoints, which are not distributed here.

The GuitarSet audio table uses a [GAPS](https://arxiv.org/abs/2408.08653) front end and one-to-one pitch-and-onset matching at 50 ms. The downloadable metric records support recalculation of the reported means and intervals. Recreating the historical audio benchmark also requires the original audio inputs, detector checkpoint, fold checkpoints, and event streams. The release does not bundle these materials. The supplementary AnimeTAB pretraining study is outside this package.

## FretFlow demonstration

Install `requirements-web.txt`, place the guitar checkpoint from the [upstream GAPS model package](https://github.com/xavriley/hf_midi_transcription) at `checkpoints/guitar-gaps.pth`, and train the five seed-zero Transformer folds. The expected paths are `checkpoints/guitarset/song_transformer_fold0_seed0.pt` through `song_transformer_fold4_seed0.pt`.

Run `python -m web.app` and open `http://127.0.0.1:7860`. The interface supports WAV, MP3, and M4A uploads up to 60 seconds. Its five-model upload ensemble serves the demo. Research statistics use scores from the appropriate held-out fold.
