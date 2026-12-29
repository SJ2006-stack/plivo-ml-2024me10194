# Causal end-of-turn detection for English and Hindi

This repository is an evaluation project for a live voice-agent decision: at each annotated pause, predict `p_eot`, the probability that the human turn is over. The agent then uses that score to decide whether to take the floor or keep waiting.

The hard constraint is causality. A live agent cannot hear the future, so features for a pause may use only audio from time `0` up to `pause_start`.

The shipped artifact is a frozen unified English+Hindi model at `starter/models/unified.joblib`. Scoring uses the contest metric implemented in `starter/score.py`: mean response delay at a false-cutoff rate of at most 5%. Lower delay is better.

## Task

Each WAV file is one user turn from a human to voice-agent conversation. Every silence of at least 100 ms inside the turn is labeled:

| Column | Meaning |
| --- | --- |
| `turn_id` | Turn identifier, matching the WAV stem |
| `audio_file` | Relative path to the WAV |
| `pause_index` | Pause number inside the turn, starting at 0 |
| `pause_start` | Seconds when speech stops |
| `pause_end` | Seconds when speech resumes, or the file ends |
| `label` | `hold` if the user continues, `eot` if this pause is the true end of turn |

The model writes one row per pause:

```
turn_id,pause_index,p_eot
```

`predict.py` must work on a folder with the same schema, including turns it has not seen.

Handout size, counted from the committed labels:

| Language | Turns | Pauses | Hold | EOT |
| --- | ---: | ---: | ---: | ---: |
| English | 100 | 248 | 148 | 100 |
| Hindi | 100 | 248 | 148 | 100 |

Audio is 16 kHz mono.

## Causal constraint

For a pause at `pause_start`, features may use only:

- audio samples from the start of the file through `pause_start`
- labels and timestamps that are already known at that moment, such as `pause_index` and the previous pause end

Features may not use:

- audio after `pause_start`
- the current pause duration
- the current `pause_end`

`starter/features.py` enforces the audio cut with:

```python
x_causal = x[:int(pause_start * sr)]
```

`tests/test_causality.py` checks that replacing audio after `pause_start` leaves the feature vector unchanged.

The scorer is allowed to read `pause_end`, because delay and interruption are defined on the completed pause. That information is evaluation-only. It is not a model input.

## Evaluation setup

There are two scoring protocols in this repo. They answer different questions.

### 1. Handout sweep (`score.py`)

This is the contest scorer. It simulates a live agent:

1. At each pause the agent waits `delay` seconds of silence.
2. If `p_eot >= threshold`, the agent takes the floor at that delay.
3. If the score never crosses the threshold, a 1.6 s timeout forces a response on true turn ends.

Outcomes:

- **False cutoff.** The model fires on a `hold` pause and the chosen delay is shorter than the pause duration, so the agent talks before the user resumes. A turn with any false cutoff counts as interrupted.
- **Response delay.** On the true EOT pause, delay is the action delay if the model fires, otherwise the 1.6 s timeout.

`score.py` sweeps:

- threshold from 0.05 to 0.95 in steps of 0.05
- delay from 0.10 s to 1.60 s in steps of 0.05 s

It reports the lowest mean EOT delay among operating points whose interrupted-turn rate is at most 5%. It also prints pause-level ROC AUC. AUC is diagnostic. The ranking metric is delay at the 5% interruption budget.

The silence baseline in `starter/baseline.py` sets `p_eot = 1` on every pause. That reduces the agent to a silence timer.

### 2. Turn-grouped protocol (`eval_holdout.py --mode protocol`)

`eot_splits/{english,hindi}` stores a 60/20/20 split by `turn_id`, with seed 0. Pauses from the same turn never cross splits.

Protocol mode:

1. Load a frozen model. It does not retrain.
2. On validation, sweep thresholds `{0.5, 0.6, 0.7, 0.8}` and keep the highest threshold that can meet a 4.5% false-cutoff cap. Then choose the delay that minimizes latency under that cap.
3. Score the test split only at that frozen operating point. Test is not re-swept.

This protocol is implemented and runnable. It is a stricter operating-point check than the handout sweep. It is not automatically a clean unseen-turn estimate for the current ship model, because `unified.joblib` was later retrained on the full labeled handout. Treat protocol numbers from that ship model as a frozen-OP check, and treat earlier RUNLOG holdout rows as the historical generalization record.

OOF mode in `eval_holdout.py` is disabled, because it would refit models.

## Metrics actually implemented

| Metric | Where | Definition |
| --- | --- | --- |
| Mean response delay (ms) | `score.py`, `eval_holdout.py` | Mean EOT wait after the contest policy above |
| Interrupted-turn rate | `score.py`, `eval_holdout.py` | Fraction of turns with at least one false cutoff |
| Pause ROC AUC | `score.py`, `eval_holdout.py` | Rank AUC of `p_eot` against `eot` vs `hold` |
| Frozen-OP test delay | `eval_holdout.py --mode protocol` | Test delay at the validation-chosen threshold and delay |

No other official metric is computed by the scoring scripts.

## Results

Historical numbers below are copied from the existing run log and summary files. They are not rewritten here.

### Previously reported

From `RUNLOG.md`, `NOTES.md`, and `SUMMARY.html`:

| System | English delay | Hindi delay | Notes |
| --- | ---: | ---: | --- |
| Silence baseline | 1600 ms | 850 ms | Status-quo timer |
| Weak 3-feature starter | 1190 ms | 850 ms | Hindi AUC rose while delay stayed flat |
| Pre-unified 5-fold OOF | 1229 ms | 840 ms | Best honest Hindi bar in the run log |
| Unified protocol, val-frozen OP | 1300 ms | 1600 ms | Earlier protocol run recorded in RUNLOG |
| Full-data ship + gates + Hindi nudge | 1000 ms | 781 ms | Submission artifact, scored on the labeled handout |

RUNLOG also records invalid in-sample scores of 298 ms English and 398 ms Hindi. Those rows are marked invalid and are not claimed as results.

An earlier README line listed Hindi handout delay as 783 ms. RUNLOG rows 28 and 29 record 783 ms before the Hindi nudge. The shipped row is 781 ms.

### Reproduced in this environment

These numbers were produced by running the committed scripts against the committed data and `starter/models/unified.joblib`.

Handout sweep with `predict.py` + `score.py`:

| Language | Delay | Interrupted turns | AUC | Operating point |
| --- | ---: | ---: | ---: | --- |
| English | 1000 ms | 5.0% | 0.838 | threshold 0.65, delay 100 ms |
| Hindi | 781 ms | 5.0% | 0.857 | threshold 0.45, delay 700 ms |

Silence baseline with `baseline.py` + `score.py`:

| Language | Delay | Interrupted turns | AUC |
| --- | ---: | ---: | ---: |
| English | 1600 ms | 0.0% | 0.514 |
| Hindi | 850 ms | 5.0% | 0.501 |

The reproduced handout delays and AUCs match the shipped RUNLOG row. A few pause probabilities differ from `deleieverable/predictions.csv` by less than 0.01. The contest delay is unchanged.

Protocol mode on the current ship model, which was trained on the full handout:

| Language | Split | Delay | Interrupted turns | AUC | Frozen OP |
| --- | --- | ---: | ---: | ---: | --- |
| English | val | 1450 ms | 0.0% | 0.816 | threshold 0.8, delay 100 ms |
| English | test | 1300 ms | 0.0% | 0.894 | same frozen OP |
| Hindi | val | 1570 ms | 0.0% | 0.880 | threshold 0.8, delay 1450 ms |
| Hindi | test | 1585 ms | 0.0% | 0.774 | same frozen OP |

These protocol rows are a frozen operating-point check of the current artifact. They are not a substitute for the earlier unseen-turn OOF numbers in RUNLOG.

## Quickstart

Python 3.12 was used for the reproduction above. `libsndfile` is required by `soundfile`.

```bash
# from the repo root
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# optional one-shot reproduction of the tables above
bash scripts/reproduce_handout.sh
```

Manual handout predict and score:

```bash
cd starter
python predict.py --data_dir ../eot_data/english --out predictions.csv
python predict.py --data_dir ../eot_data/hindi   --out predictions_hi.csv
python score.py --data_dir ../eot_data/english --pred predictions.csv
python score.py --data_dir ../eot_data/hindi   --pred predictions_hi.csv
```

The same commands work from the repo root:

```bash
python starter/predict.py --data_dir eot_data/english --out /tmp/pred_en.csv
python starter/score.py --data_dir eot_data/english --pred /tmp/pred_en.csv
```

Silence baseline:

```bash
cd starter
python baseline.py --data_dir ../eot_data/english --out baseline_en.csv
python score.py --data_dir ../eot_data/english --pred baseline_en.csv
```

Protocol check on the committed splits:

```bash
cd starter
python eval_holdout.py --mode protocol --splits_dir ../eot_splits/english --out_prefix pred_en
python eval_holdout.py --mode protocol --splits_dir ../eot_splits/hindi --out_prefix pred_hi
```

Tests:

```bash
python -m unittest discover -s tests -v
```

The graded submission pack is still in `deleieverable/`. From that folder, `predict.py` resolves `../starter` for features and the saved model:

```bash
cd deleieverable
python predict.py --data_dir ../eot_data/english --out /tmp/pred_en.csv
```

## Model

`predict.py` loads, in order:

1. `starter/models/unified.joblib`
2. `starter/models/<language>.joblib`
3. `starter/models/default.joblib`

The ship bundle is a logistic regression plus a shallow histogram gradient boosting classifier, trained on causal prosody features:

- `librosa.piptrack` F0 with `fmin=50`
- energy decay into the pause
- final lengthening and speaking rate
- relative pitch fall versus rise
- spectral shape on the last 120 ms before the pause
- turn structure: `pause_index`, time since the previous pause, first-pause flags
- language id

Post-model gates, implemented in `predict_proba_bundle`:

- rising F0 reduces `p_eot`
- falling F0 raises `p_eot`
- both gates are softened on the first pause
- Hindi rows that are not a first-pause rise-over-fall case get a 1.10 multiplier

`starter/models/DO_NOT_RETRAIN` documents the freeze. Retraining is optional and is not required to reproduce scores:

```bash
cd starter
python train.py --unified --data_root ../eot_data \
  --model_out models/unified.joblib --out mine_unified_full.csv
```

Do not treat a retrained handout score as a hidden-test estimate.

## Data layout

```
<data_dir>/
  labels.csv
  audio/*.wav
```

Expected prediction schema:

```
turn_id,pause_index,p_eot
```

## Repository map

```
README.md                      this file
requirements.txt               pinned Python dependencies
scripts/reproduce_handout.sh   handout predict, score, and silence baseline
tests/                         causality, scorer, and handout reproduction tests
.github/workflows/ci.yml       GitHub Actions unit tests
eot_data/{english,hindi}/      handout audio and labels
eot_splits/                    turn-grouped 60/20/20 splits
starter/                       train, predict, score, features, protocol eval
starter/models/unified.joblib  shipped model
deleieverable/                 original graded pack
RUNLOG.md                      chronological scored runs
NOTES.md                       short method and failure notes
SUMMARY.html                   original contest summary
```

## What this repo does not claim

- Hidden-test performance. The original contest grade used unseen turns, mostly Hindi.
- That handout delay is an unbiased generalization estimate. The ship model was fit on the labeled handout.
- That AUC is the contest objective. Hindi AUC can move while delay stays flat.
- Bit-exact equality with every stored `p_eot` in the submission CSV. Delay and AUC reproduced; a few probabilities moved by less than 0.01 under the pinned environment.
