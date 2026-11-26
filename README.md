# FretFlow

FretFlow assigns guitar notes to playable string–fret positions in standard tuning. Its research pipeline compares an event MLP and a contextual Transformer with three ways to use fretboard structure: a feasible-state mask, soft fusion with dynamic-programming costs, and injective chord decoding. The audio application pairs a frozen GAPS note detector with the string-assignment models and exports tablature, MIDI, and JSON.

## Try the symbolic example

Use Python 3.11. Run commands from the repository root.

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python examples/symbolic_demo.py
```

The example prints tablature for a synthetic phrase and writes `outputs/example_tab.txt`. It uses the chord-aware cost-only baseline and requires no recordings, annotations, or checkpoints.

## Repository layout

| Path | Purpose |
| --- | --- |
| [`src/data/`](src/data/) | Annotation adapters and group-aware dataset splits |
| [`src/features/`](src/features/) | Event features, sequence windows, and batching |
| [`src/baselines/`](src/baselines/) | Lowest-fret, chord DP, and min-marginal decoders |
| [`src/models/`](src/models/) | MLP, Transformer, fixed fusion, and adaptive fusion |
| [`src/evaluation/`](src/evaluation/) | String metrics, note matching, and paired statistics |
| [`scripts/`](scripts/) | Data preparation, model training, and experiment entry points |
| [`configs/`](configs/) | External validation and experimental protocols |
| [`web/`](web/) | Gradio application, audio pipeline, playback, and export |
| [`tests/`](tests/) | Unit and integration tests |

## Research results

On GuitarSet with disjoint lead sheets, five folds and three seeds, track-balanced string accuracy increased from **71.14%** for the Transformer to **72.43%** with fixed cost fusion. The paired 95% lead-sheet bootstrap interval for the gain was **0.79 to 1.84 percentage points**. In an exploratory comparison holding the candidate support fixed, aligned DP costs outperformed the flat-cost mask by **1.19 points**.

On the 76-work GOAT annotated-note test, the frozen adaptive recipe scored **58.22%**, compared with **60.04%** for fixed fusion. Both recipes also differed in their DP weights. GuitarSet solo audio note-plus-string F1 was **0.5859** with fixed fusion and **0.5816** with the Transformer; the paired interval included zero. See [the experiment guide](docs/experiments.md) for protocols, data requirements, and definitions.

## Audio application

```bash
python -m pip install -r requirements-web.txt
python -m web.app
```

Open `http://127.0.0.1:7860`. Upload runs require a GAPS checkpoint and five trained Transformer checkpoints at the paths in [the setup guide](docs/experiments.md#audio-application). The interface accepts WAV, MP3, and M4A clips up to 60 seconds. Its fixed, pure Transformer, hard constraint, and Easy Play views support pitch-preserving edits and downloadable TAB, MIDI, and JSON.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Unit tests use synthetic fixtures. Tests that need GuitarSet events or checkpoints skip when those resources are absent. Public datasets and the GAPS checkpoint are available separately under their respective upstream terms. See [data and attribution](docs/experiments.md#data-and-attribution).
