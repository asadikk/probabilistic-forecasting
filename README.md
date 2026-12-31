# Probabilistic Trajectory Forecasting for 3D Pursuit–Evasion

A probabilistic trajectory forecasting model that predicts where an evading aircraft will be over the next **3 s**. Rather than a single path, it returns a distribution over futures: the evader's **3 most likely trajectories**, each with a probability, and a per-step uncertainty for each one. The model is a Transformer that reads the last 2 s of both agents' states and the evader's destination. A 3D point-mass simulator generates the pursuit–evasion engagements it is trained and tested on. An animated 3D replay re-forecasts at every step of a recorded run, so you can compare the predicted futures with the actual one.

[Read the technical report (PDF)](<assets/technical_report.pdf>)

<p align="center">
  <img src="assets/run_visual.gif" alt="Animated 3D replay of a recorded run with the three forecast trajectories updating at every step" width="480">
</p>

The pursuer is drawn in vermillion and the evader in blue. Forecasts #1–#3 are green, amber and pink, thicker and more opaque the more likely they are. The dashed line is the recorded future, the star marks the destination and the cross marks interception. 

## Repository layout

The project has two parts that communicate only through CSV files. The forecaster reads the runs and the simulator's `config.yaml` as files and never imports or runs the simulator.

| Path | Contents |
| --- | --- |
| [`point_mass/`](point_mass/README.md) | 3D point-mass pursuit–evasion simulator; writes each run to `data/runs/run_<id>.csv` |
| [`forecaster/`](forecaster/README.md) | `prepare_data.py`, `train.py`, `evaluate.py`, `predict.py`, `visualize.py`, `src/forecasting/`, `tests/` |
| `forecaster/outputs/` | Trained model (`model.pt`), training log, test-set evaluation |
| `data/runs/` | Recorded runs: 5 sample runs ship with the repository |
| `data/runs/splits/splits.csv` | `run_id` → `train` / `valid` / `test`; the 5 sample runs are all `test` (the model never trained on them) |
| `assets/` | Technical report, replay animation, error figure |
| `pyproject.toml` | Python version and exact dependency pins |

## Forecasting problem

Let $\mathbf r_e,\mathbf v_e$ be the evader's position and velocity, $\mathbf r_p,\mathbf v_p$ the pursuer's, and $\mathbf d$ the evader's destination. Positions are in meters and velocities in meters per second. At a forecast origin $t$, the model observes 21 samples (2 s at 10 Hz) of both agents and predicts the evader's next 30 positions (3 s):

$$
\left\lbrace \mathbf r_e(\tau),\ \mathbf v_e(\tau),\ \mathbf r_p(\tau),\ \mathbf v_p(\tau),\ \mathbf d \right\rbrace_{\tau=t-2}^{t}
\quad\longmapsto\quad
\left\lbrace \hat{\mathbf r}^{(k)}(t+0.1),\ \dots,\ \hat{\mathbf r}^{(k)}(t+3),\ \pi_k \right\rbrace_{k=1}^{3},
\qquad \sum_{k=1}^{3} \pi_k = 1.
$$

All inputs are expressed in a frame centered on the evader: the origin is its current position, $x$ points along its horizontal velocity and $z$ is up. The forecast therefore does not depend on where the engagement happens or which way the evader flies. A test checks this invariance.

The model is a small Transformer encoder–decoder (1.29 M parameters) in the style of MultiPath and Wayformer. Three learned mode queries each produce a trajectory, as a correction to constant-velocity extrapolation, along with per-step Laplace uncertainty scales and a score. The softmax of the three scores gives the mode probabilities $\pi_k$. Training uses a winner-takes-all loss: the mode closest to the true future receives the Laplace negative log-likelihood and cross-entropy teaches the probabilities to pick it, which leaves the other two modes free to cover other plausible manoeuvres. The full architecture is described in [forecaster/README.md](forecaster/README.md#model).

## Results

Forecasts are scored with the best-of-3 errors. For trajectory $k$ with error $e^{(k)}_j=\lVert\hat{\mathbf r}^{(k)}(t+j\Delta t)-\mathbf r_e(t+j\Delta t)\rVert$ over $J=30$ steps,

$$
\mathrm{minADE}=\min_k \frac1J\sum_{j=1}^{J} e^{(k)}_j,\qquad
\mathrm{minFDE}=\min_k e^{(k)}_J .
$$

The held-out test set has 500 runs the model never saw, giving 126,532 forecast windows. Two physics models serve as baselines: constant velocity, and constant turn rate estimated over the last 0.5 s.

<p align="center">
  <img src="assets/position_error.jpg" alt="Position error at 1, 2 and 3 seconds ahead for the Transformer and two physics baselines" width="420">
</p>

| Model | minFDE, all (m) | Miss rate, all | minFDE, pursuer near (m) | Miss rate, pursuer near |
| --- | ---: | ---: | ---: | ---: |
| **Transformer, best of 3** | **1.11** | **2.1%** | **2.57** | **5.3%** |
| Constant turn | 12.55 | 27.8% | 28.93 | 61.9% |
| Constant velocity | 23.53 | 32.0% | 56.42 | 72.2% |

"Pursuer near" means within 800 m, the range at which the evader starts evading. A miss is a 3 s endpoint error above 10 m.

When the pursuer is within the evader's 800 m reaction range, the 3 s endpoint error is about 11× lower than constant turn. The most likely single trajectory also beats both baselines, with a 3 s error of 3.83 m in that regime.

**Limitation:** the mode probabilities carry little information. For 97.5% of windows the top probability lies between 0.33 and 0.5. The top-3 set is reliably accurate, but it is not a well-separated set of distinct manoeuvres with meaningful odds. The full tables, metric definitions and calibration analysis are in [forecaster/README.md](forecaster/README.md#results).

## Reading a trajectory

Each `data/runs/run_<id>.csv` has one row per 0.1 s, starting from the initial state at time zero. Each row contains the run ID, time, both agents' positions and velocities, destination coordinates, and outcome.

| Outcome | Interpretation |
| --- | --- |
| `hit` | The pursuer caught the evader. Only the final row has `intercepted = 1`. |
| `miss` | The evader reached its destination or the run reached its time limit. |

A forecast window is any time step with 2 s of history before it and 3 s of recorded future after it. Forecasts from the last 3 s of a run therefore do not count towards training or evaluation.

## Usage

From the repository root, use Python **3.11** (tested with 3.11.9). Dependency versions are pinned in `requirements.txt`, with the same pins in `pyproject.toml`. On macOS or Linux, create an environment, install the dependencies and run the tests:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
```

### Watch the forecasts

The trained model and 5 sample runs (`run_1.csv` to `run_5.csv`) are included, so the replay works straight after installing:

```bash
python forecaster/visualize.py
```

At the prompt, enter `y` and choose a run the model never saw. Close the window to choose another. By default only the interaction is played, from just before the pursuer comes within the evader's reaction range until it is over. Both panels can be rotated with the mouse while the run plays.

| Option | Meaning |
| --- | --- |
| `--run <id>` | Open that run directly instead of asking |
| `--speed 2` | Play at 2× real time |
| `--start 20 --end 45` | Play this time range in seconds instead of the interaction |
| `--full` | Play the whole run |
| `--no-truth` | Hide the recorded future |

To print a single forecast from a chosen time, without reading any row after it:

```bash
python forecaster/predict.py --csv data/runs/run_3.csv --time 20.0
```

### Reproduce the dataset and results

The sample runs were made with `--seed 2026` and are excluded from the dataset. The full dataset the model was trained on is 5,001 runs, about 700 MB, and takes around 9 minutes to generate:

```bash
python point_mass/main.py --runs 5001 --duration 90 --hertz 10 --seed 20261128
```

This writes `run_6.csv` to `run_5006.csv`, byte for byte the same as the originals. Step 2 then rebuilds exactly the 4,000 / 500 / 500 split the included model was trained and tested on; `evaluate.py` refuses to run on any other split. The full sequence:

| # | Command | Purpose |
| - | --- | --- |
| 1 | `python point_mass/main.py --runs 5001 --duration 90 --hertz 10 --seed 20261128` | Generate the runs |
| 2 | `python forecaster/prepare_data.py --overwrite` | Rebuild the full train / valid / test split (the shipped `splits.csv` only covers the samples) |
| 3 | `python forecaster/train.py` | Train on the train runs, stop early on the valid runs |
| 4 | `python forecaster/evaluate.py` | Score the test runs against both baselines |

Training took about 55 minutes on an Apple M4 GPU. It uses an NVIDIA GPU (CUDA) or the Apple GPU (MPS) when available, otherwise the CPU. Edit `forecaster/config.yaml` to change the history and horizon lengths, splits, model size or training settings, and `point_mass/config.yaml` to change the simulated engagements.

| Simulator option | Default | Meaning |
| --- | ---: | --- |
| `--runs` | 1 | Number of runs in this invocation, including the configured first run |
| `--duration` | 40 | Maximum simulated seconds per run |
| `--hertz` | 10 | Integration steps per simulated second; the forecaster requires 10 Hz |
| `--seed` | Unset | Random seed for repeatable sampled starts |

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Amine Sadik.
