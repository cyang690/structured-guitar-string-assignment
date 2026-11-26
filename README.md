# When Structured Priors Help Guitar String Assignment

Research code and evaluation artifacts for assigning guitar notes to strings from annotated pitches and onsets. The central comparison keeps the Transformer and its candidate support fixed to isolate the information supplied by dynamic-programming costs. **FretFlow** is the accompanying audio-to-tablature demonstration in [`web/`](web/).

## Key results

| Comparison | Result |
| --- | --- |
| Held-out GuitarSet lead sheets, fixed fusion vs. Transformer | 72.43% vs. 71.14% string accuracy, paired gain **+1.29 pp** [0.79, 1.84] |
| Fixed fusion vs. support-matched mask | **+1.19 pp** [0.68, 1.73] on the same frozen classifier |
| Fixed fusion vs. mask at 10% and 100% of training lead sheets | **+5.49 pp** and **+1.19 pp**, respectively |
| GOAT annotated notes, adaptive vs. fixed fusion | **−1.82 pp** [−2.60, −1.07] over 76 work groups |
| GuitarSet solo recordings, fixed fusion vs. Transformer | Note-plus-string F1 **0.5859 vs. 0.5816**. The paired interval includes zero. |

The costs and training-budget analyses reuse GuitarSet folds and are exploratory. The GOAT comparison tests the complete recipes, including their different DP weights. Accuracy measures agreement with the annotated string. Chord collisions and fret span are structural proxies.

## Recompute the results

Use Python 3.11. From the repository root:

```bash
python -m pip install -r requirements-results.txt
python scripts/summarize_results.py --output runs/paper_results.json
```

This recomputes the six-method benchmark, cost interventions, term ablations, training-budget contrasts, external work-level means and intervals, and audio track-level means and intervals from [archived metric records](results/frozen/). This command requires no datasets, checkpoints, or GPU. See [the reproduction guide](docs/reproduction.md) for the benchmark, full training commands, checkpoint conventions, and release coverage.

## Retrain and evaluate

```bash
python -m pip install -r requirements.txt
python scripts/prepare_guitarset.py path/to/annotation.zip
python scripts/train_guitarset.py --model transformer --fold 0 --seed 0
python scripts/train_guitarset.py --model mlp --fold 0 --seed 0
python scripts/evaluate_guitarset.py --fold 0 --seed 0 --interventions
python scripts/summarize_results.py --input runs/guitarset.json
```

Download the annotation archive from [GuitarSet on Zenodo](https://zenodo.org/records/3371780). The example trains and evaluates one fold and seed. The paper uses all five folds and three seeds. [Full procedures](docs/reproduction.md)

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/`](src/) | Note features, classifiers, DP decoders, and metrics |
| [`configs/`](configs/) | Published test splits and validation-selected decoder parameters |
| [`scripts/`](scripts/) | Dataset preparation, training, inference, and statistical summaries |
| [`results/frozen/`](results/frozen/) | Archived metrics for numerical verification |
| [`web/`](web/) | FretFlow web application |
| [`examples/`](examples/) and [`tests/`](tests/) | Synthetic example and regression tests |

To run the synthetic demonstration, install `requirements.txt` and run `python examples/symbolic_demo.py`. To run tests including the web interface, install `requirements-dev.txt` and run `python -m pytest -q`. [FretFlow setup](docs/reproduction.md#fretflow-demonstration)
