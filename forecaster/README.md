# Forecaster: top-3 probabilistic trajectory forecasts

Given the last **2 s** of the evader's and pursuer's positions and velocities, and the evader's destination, the forecaster predicts the evader's path over the next **3 s**. It returns the **3 most likely trajectories**, each with a probability. An animated 3D replay, in the style of the simulator's visualizer, shows the forecasts updating at every time step of a recorded run.

The forecaster reads `data/runs/run_<id>.csv` and `point_mass/config.yaml` as files. It never imports or runs the simulator.

## Model

A multimodal trajectory Transformer, in the style of MultiPath and Wayformer: K learned mode queries over an encoded scene, trained with a winner-takes-all loss.

| Part | What it does |
| --- | --- |
| Frame | Everything is expressed relative to the evader: the origin is its current position, x points along its horizontal velocity, z is up. The model is therefore unaffected by where the engagement happens or which way the evader flies; a test checks this. |
| Inputs | 21 history tokens (2 s at 10 Hz): evader position and velocity, pursuer position relative to the evader, pursuer velocity, range. One goal token: destination offset and distance. Nothing after the current row. |
| Encoder | Transformer encoder (3 layers, width 128, 4 heads) over the 22 tokens |
| Decoder | 3 learned mode queries attend to the encoded scene (2 Transformer decoder layers). Each query produces one 30-step trajectory, per-step uncertainty (Laplace scales) and a score. |
| Output | Constant-velocity extrapolation plus a learned correction for each mode. Probabilities are the softmax of the 3 scores, and trajectories are returned most likely first. |
| Loss | The mode closest to the true future (lowest average displacement) gets the Laplace negative log-likelihood. Cross-entropy trains the probabilities to pick that mode. The other two modes stay free to cover other plausible manoeuvres. |
| Training | AdamW with warm-up and cosine decay; 400k random training windows per epoch; early stopping on validation loss. Uses an NVIDIA GPU (CUDA) or the Apple GPU (MPS) when available, otherwise the CPU. |

No model is "the best" in general. The claim this project can support is how the model compares on held-out runs with two physics baselines: constant velocity, and constant turn rate (turn rate estimated over the last 0.5 s). `evaluate.py` reports that comparison.

## Data and splits

- **Data:** the simulator writes every run to `data/runs/run_<id>.csv`.
- **Splits:** `prepare_data.py` assigns **whole runs** to train, valid and test (80/10/10, seeded) and writes `data/runs/splits/splits.csv` (`run_id,split`). This happens before any windows are built.
- **Left out:** the configured reference run of every invocation (recognised from `point_mass/config.yaml`), the runs in `data.exclude_runs` (the 5 sample runs), duplicate starting states, and anything not sampled at 10 Hz. Each is listed with its reason in `outputs/excluded_runs.csv`.
- **Uses:** `valid` only picks the stopping epoch, and `test` is used only by `evaluate.py`.
- **Cache:** a compact float32 copy of the assigned runs goes to `forecaster/cache/runs.npz` and is rebuilt whenever the split changes.

A window is any time step with 2 s of history before it and 3 s of recorded future after it. Forecasts near the end of a run, when the evader is about to be caught or arrive, therefore don't count towards training or evaluation.

## Commands (from the repository root)

After cloning, steps 5 and 6 work straight away on the 5 sample runs in `data/runs/`, since the trained model is in `outputs/`. Step 4, or retraining, needs the full dataset and split from steps 1 and 2.

| # | Command | Uses recorded future? |
| - | --- | --- |
| 1 | `python point_mass/main.py --runs 5001 --duration 90 --hertz 10 --seed 20261128` | Generates the data (run 6 is the configured case; runs 7–5006 are randomized) |
| 2 | `python forecaster/prepare_data.py --overwrite` | No. After step 1 this rebuilds the exact split the included model used. The `splits.csv` in the repository only covers the 5 sample runs. |
| 3 | `python forecaster/train.py` | Yes, train and valid runs |
| 4 | `python forecaster/evaluate.py` | Yes, test runs |
| 5 | `python forecaster/predict.py --csv data/runs/run_3.csv --time 20.0` | No. Parsing stops at the row for `--time`. |
| 6 | `python forecaster/visualize.py` | No for the forecasts. The dashed "actual future" is drawn from the recording for comparison only. |

`visualize.py` works like `point_mass/visualize.py`. It asks whether you want to see a run, lists the runs the model never saw, opens an animated 3D window for the one you pick, and offers another when you close it. Options:
- `--run <id>`: open that run directly instead of asking (1–5 are the sample runs; 6–5006 exist after generating the full dataset);
- `--speed 2`: play at 2× real time;
- `--start 20 --end 45`: play this time range in seconds instead of the interaction;
- `--full`: play the whole run;
- `--no-truth`: hide the recorded future.

By default only the **interaction** is played, skipping the approach where the two aircraft just fly towards each other. It runs from 2 s before the pursuer first comes within the evader's `evasion_range` (800 m in `point_mass/config.yaml`, where the simulated evader starts reacting) to 1 s after it was last that close, or to the end of the run. In the test runs this cuts a median 51.5 s run to 21.4 s. In the 3 of 500 test runs where the pursuer never comes that close, the whole run is played. The left panel frames only the played part.

The window plays the run in real time, and both panels can be rotated with the mouse while it plays:
- **Left:** the whole engagement in the simulator's style, with the pursuer in vermillion, the evader in blue, open circles at the start, a star at the destination and a cross at interception.
- **Right:** a close-up that follows the evader. Forecasts #1–#3 are drawn in green, amber and pink, thicker and more opaque the more likely they are. The dashed line is the actual future.
- **Bottom line:** the time, the pursuer's range, the distance to the destination, and the three probabilities.

Forecasts appear once 2 s of history exist. They are computed in one batch when the window opens, each from rows up to its own frame only, so playback stays smooth.

## Metrics

All metrics are computed on test windows, every 0.2 s of every test run.

| Metric | Meaning |
| --- | --- |
| minADE / minFDE | Average and final-point error of the **closest** of the 3 trajectories (m) |
| top-1 ADE / FDE | Error of the **most likely** trajectory (m) |
| miss rate | Share of windows where even the closest final point is more than 10 m off |
| brier-minFDE | minFDE + (1 − probability given to the closest trajectory)²; rewards putting probability on the right mode |
| min error at 1 / 2 / 3 s | Closest trajectory's error at each whole second ahead |
| probability calibration | For each band of top-mode probability: how often the top mode really was the closest |

Results are reported for all windows and separately for **pursuer near** (within 800 m, where the evader starts evading) and **pursuer far**.

## Results

Held-out **test** set: 500 runs never seen in training, 126,532 windows. The best checkpoint is epoch 39 of 40, trained in about 55 minutes on an Apple M4 GPU. All errors are in metres.

| Model | Regime | minADE | minFDE | top-1 FDE | miss rate (>10 m) | min error at 1 / 2 / 3 s |
| --- | --- | --- | --- | --- | --- | --- |
| **Transformer top-3** | all | **0.36** | **1.11** | **1.65** | **2.1%** | 0.11 / 0.41 / 1.11 |
| Constant turn | all | 4.20 | 12.55 | 12.55 | 27.8% | 1.23 / 5.22 / 12.55 |
| Constant velocity | all | 8.26 | 23.53 | 23.53 | 32.0% | 2.63 / 10.49 / 23.53 |
| **Transformer top-3** | pursuer near | **0.84** | **2.57** | **3.83** | **5.3%** | 0.26 / 0.94 / 2.57 |
| Constant turn | pursuer near | 9.82 | 28.93 | 28.93 | 61.9% | 2.93 / 12.28 / 28.93 |
| Constant velocity | pursuer near | 19.93 | 56.42 | 56.42 | 72.2% | 6.39 / 25.40 / 56.42 |
| **Transformer top-3** | pursuer far | **0.05** | **0.14** | **0.20** | **0.0%** | 0.02 / 0.06 / 0.14 |
| Constant turn | pursuer far | 0.47 | 1.66 | 1.66 | 5.2% | 0.09 / 0.53 / 1.66 |
| Constant velocity | pursuer far | 0.50 | 1.68 | 1.68 | 5.3% | 0.12 / 0.59 / 1.68 |

What this shows:
- **Pursuer near (evasion):** the 3 s endpoint error is about 11× lower than constant turn (2.57 m against 28.9 m), and the miss rate falls from 62% to 5%. Even the single most likely trajectory (top-1 FDE 3.83 m) beats both baselines by a wide margin.
- **Pursuer far:** the evader heads for its destination almost deterministically. The model learns that steering and is about 12× more accurate than the baselines.

**Limitation: the probabilities say little.** For 97.5% of windows, the top mode's probability is between 0.33 and 0.5, and in that range the top mode is the closest only 27% of the time. When the pursuer is far, the three trajectories nearly coincide: their endpoints differ by 0 m at the median, so the probabilities only split a single prediction. When the pursuer is near, the endpoints differ by a median of 0.9 m and 6 m at the 90th percentile. The rare confident forecasts (top probability above 0.6, 1.3% of windows) are roughly calibrated. See `outputs/evaluation/probability_calibration.csv`. The top-3 set is reliably accurate, but it is not a well-separated set of distinct manoeuvres with meaningful odds.

## Tests

`python -m pytest` from the repository root runs these checks on small synthetic runs:
- whole-run splits and exclusions;
- window and CSV alignment;
- the frame round trip, and that rotating or shifting the whole scene leaves every model input unchanged;
- that the winner-takes-all loss trains only the closest mode;
- that both baselines are exact on their own motion model;
- the metrics;
- training, evaluation, and reloading the checkpoint;
- that `predict.py` never parses rows after the origin;
- that the visualizer's forecast for every frame uses only rows up to that frame.
