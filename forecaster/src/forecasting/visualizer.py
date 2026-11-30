"""
Animated 3D replay of a run with the top-3 forecasts drawn live, styled after
point_mass/visualize.py.

Left panel is the engagement, right panel follows the evader. Thicker forecast
lines mean higher probability. The dashed line is what actually happened; it's
only for comparison and never goes into the model.
"""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from .data import DESTINATION, STATE
from .inference import Forecast, Predictor


MAX_FRAMES: int = 600
HOLD_FRAMES: int = 20

PURSUER: str = "#D55E00"
EVADER: str = "#0072B2"
DESTINATION_COLOR: str = "black"
FORECAST_COLORS: tuple[str, ...] = ("#009E73", "#E69F00", "#CC79A7")

STYLE: dict = {
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}


def load_run(path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], pd.DataFrame]:
    """Read a run CSV: times, states, destination, and the raw table."""
    frame: pd.DataFrame = pd.read_csv(path)
    return (frame["time"].to_numpy(dtype=np.float64), frame[list(STATE)].to_numpy(dtype=np.float64),
            frame[list(DESTINATION)].iloc[0].to_numpy(dtype=np.float64), frame)


def interaction_window(time: NDArray[np.float64], states: NDArray[np.float64], evasion_range: float,
                       lead_in: float = 2.0, lead_out: float = 1.0) -> tuple[float, float] | None:
    """
    Start and end time of the interesting part of a run.

    That's from a little before the pursuer first gets within evasion_range
    (where the evader starts reacting) to a little after it was last that close.
    None if the pursuer never gets that close.
    """
    distance = np.linalg.norm(states[:, 6:9] - states[:, 0:3], axis=1)
    close = np.flatnonzero(distance < evasion_range)

    if len(close) == 0:
        return None

    return max(float(time[0]), float(time[close[0]]) - lead_in), min(float(time[-1]), float(time[close[-1]]) + lead_out)


def set_limits(axes, low: NDArray[np.float64], high: NDArray[np.float64]) -> None:
    """Same scale on all three axes, otherwise turns look squashed."""
    axes.set_xlim(low[0], high[0])
    axes.set_ylim(low[1], high[1])
    axes.set_zlim(low[2], high[2])
    axes.set_box_aspect(tuple(np.maximum(high - low, 1e-6)))


def forecast_frames(predictor: Predictor, states: NDArray[np.float64], destination: NDArray[np.float64],
                    frames: list[int]) -> dict[int, Forecast]:
    """
    Forecast every frame up front in one batch, so playback doesn't stutter.

    Frame i still only sees rows i-H..i, the same as it would live.
    """
    history: int = predictor.history_steps
    usable: list[int] = sorted({index for index in frames if index >= history})

    if not usable:
        return {}

    windows = np.stack([states[index - history:index + 1] for index in usable])
    batch: Forecast = predictor.predict(windows, np.repeat(destination[None], len(usable), axis=0))

    return {index: Forecast(batch.trajectories[k:k + 1], batch.probabilities[k:k + 1], batch.scales[k:k + 1],
                            batch.lead_times) for k, index in enumerate(usable)}


def replay(predictor: Predictor, run_csv: Path, speed: float = 1.0, show_truth: bool = True,
           start: float | None = None, end: float | None = None, show: bool = True,
           arrival_radius: float | None = None):
    """
    Play a run (or just start..end) in an animated 3D window.

    arrival_radius lets the readout say "reached the destination" vs. "time
    limit". Returns (figure, update, forecasts) so tests can step through
    frames without opening a window.
    """
    import matplotlib

    if not show:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    path: Path = Path(run_csv)
    time, states, destination, table = load_run(path)
    dt: float = float(np.median(np.diff(time)))

    if abs(dt - predictor.dt) > 1e-6 * predictor.dt:
        raise ValueError(f"run is sampled every {dt:.4g} s but the model expects {predictor.dt:.4g} s")

    history, future = predictor.history_steps, predictor.future_steps
    evader, pursuer = states[:, 0:3], states[:, 6:9]
    distance: NDArray[np.float64] = np.linalg.norm(evader - pursuer, axis=1)
    outcome: str | None = table["outcome"].iloc[0] if "outcome" in table else None

    intercept_index: int | None = None

    if "intercepted" in table and table["intercepted"].any():
        intercept_index = int(np.flatnonzero(table["intercepted"].to_numpy())[0])
    elif outcome == "hit":
        intercept_index = len(table) - 1

    # A run that isn't a hit either reached the destination (the simulator stops once the last
    # step passes within arrival_radius) or just ran out of time.
    arrived: bool = False

    if outcome != "hit" and arrival_radius is not None and len(evader) > 1:
        a, b = evader[-2], evader[-1]
        u = float(np.clip(np.dot(destination - a, b - a) / max(float(np.dot(b - a, b - a)), 1e-12), 0.0, 1.0))
        arrived = bool(np.linalg.norm(a + u * (b - a) - destination) < arrival_radius)

    first: int = 0 if start is None else int(np.searchsorted(time, start - 1e-9))
    last: int = len(time) - 1 if end is None else min(len(time) - 1, int(np.searchsorted(time, end + 1e-9)) - 1)

    if first > last:
        raise ValueError("the requested time range contains no rows")

    stride: int = max(1, int(np.ceil((last - first + 1) / MAX_FRAMES)))
    frames: list[int] = list(range(first, last + 1, stride))

    if frames[-1] != last:
        frames.append(last)

    forecasts: dict[int, Forecast] = forecast_frames(predictor, states, destination, frames)
    frames += [last] * HOLD_FRAMES

    speeds: NDArray[np.float64] = np.linalg.norm(states[:, 3:6], axis=1)
    half_width: float = 0.6 * float(np.percentile(speeds, 95)) * future * dt + 40.0

    plt.rcParams.update(STYLE)
    figure = plt.figure(figsize=(14, 6.8))
    overview = figure.add_subplot(1, 2, 1, projection="3d")
    close_up = figure.add_subplot(1, 2, 2, projection="3d")

    # Zoom the left panel to the part being played. Include the destination too, unless it's so
    # far away that the actual chase would shrink to a dot.
    played = np.vstack([pursuer[first:last + 1], evader[first:min(len(evader), last + 1 + future)]])
    span: float = max(float(np.ptp(played, axis=0).max()), 1.0)
    with_destination = np.vstack([played, destination[None]])
    show_destination: bool = float(np.ptp(with_destination, axis=0).max()) <= 3.0 * span
    extent = with_destination if show_destination else played
    margin: float = 0.05 * max(float(np.ptp(extent, axis=0).max()), 1.0)
    set_limits(overview, extent.min(axis=0) - margin, extent.max(axis=0) + margin)

    overview.set_title(f"Pursuit-evasion with top-3 forecasts, {path.stem.replace('_', ' ')}")
    close_up.set_title("Following the evader: next 3 s")

    for axes in (overview, close_up):
        axes.set_xlabel("$x$ (m)")
        axes.set_ylabel("$y$ (m)")
        axes.set_zlabel("$z$ (m)")
        axes.view_init(elev=24, azim=-58)

    if first == 0:
        overview.plot(*pursuer[0:1].T, "o", color=PURSUER, markerfacecolor="none", markersize=7, label="Pursuer initial position")
        overview.plot(*evader[0:1].T, "o", color=EVADER, markerfacecolor="none", markersize=7, label="Evader initial position")

    if show_destination:
        overview.plot(*destination.reshape(3, 1), "*", color=DESTINATION_COLOR, markersize=9, label="Destination")

    artists: dict[str, dict] = {}

    for name, axes in (("overview", overview), ("close_up", close_up)):
        artists[name] = {
            "pursuer": axes.plot([], [], [], color=PURSUER, linewidth=1.2, label="Pursuer")[0],
            "evader": axes.plot([], [], [], color=EVADER, linewidth=1.2, label="Evader")[0],
            "pursuer_now": axes.plot([], [], [], "o", color=PURSUER, markersize=4)[0],
            "evader_now": axes.plot([], [], [], "o", color=EVADER, markersize=4)[0],
            "truth": axes.plot([], [], [], "--", color="black", linewidth=0.9, label="Actual future")[0],
            "forecasts": [axes.plot([], [], [], color=color, label=f"Forecast #{rank + 1}")[0]
                          for rank, color in enumerate(FORECAST_COLORS)],
            "ends": [axes.plot([], [], [], "o", color=color, markersize=3.5)[0] for color in FORECAST_COLORS],
        }

    interception = overview.plot([], [], [], "x", color="black", markersize=9, markeredgewidth=1.5, label="Interception")[0]
    close_interception = close_up.plot([], [], [], "x", color="black", markersize=11, markeredgewidth=2.0, label="Interception")[0]
    close_destination = close_up.plot([], [], [], "*", color=DESTINATION_COLOR, markersize=13, label="Destination")[0]
    overview.legend(loc="upper left", frameon=False)
    group = artists["close_up"]
    close_up.legend(handles=[group["pursuer"], group["evader"], close_destination, group["truth"], *group["forecasts"],
                             close_interception],
                    loc="upper left", frameon=False)
    readout = figure.text(0.5, 0.025, "", ha="center", fontsize=9)
    empty = ([], [], [])

    def inside(points: NDArray[np.float64], center: NDArray[np.float64]) -> NDArray[np.float64]:
        """Hide points outside the close-up box (NaN isn't drawn), so lines don't spill over the edges."""
        keep = np.all(np.abs(points - center) <= half_width, axis=1)
        return np.where(keep[:, None], points, np.nan)

    def update(frame: int):
        index: int = min(frame, last)
        forecast: Forecast | None = forecasts.get(index)
        center: NDArray[np.float64] = evader[index]
        focus = center if forecast is None else 0.5 * (center + forecast.trajectories[0, :, -1].mean(axis=0))

        for name in ("overview", "close_up"):
            group = artists[name]
            clip = (lambda points: points) if name == "overview" else (lambda points: inside(points, focus))
            group["pursuer"].set_data_3d(*clip(pursuer[first:index + 1]).T)
            group["evader"].set_data_3d(*clip(evader[first:index + 1]).T)
            group["pursuer_now"].set_data_3d(*clip(pursuer[index:index + 1]).T)
            group["evader_now"].set_data_3d(*evader[index:index + 1].T)

            truth = evader[index:index + 1 + future]
            group["truth"].set_data_3d(*(truth.T if show_truth and len(truth) > 1 else empty))

            for rank, (line, end_marker) in enumerate(zip(group["forecasts"], group["ends"])):
                if forecast is None:
                    line.set_data_3d(*empty)
                    end_marker.set_data_3d(*empty)
                    continue

                probability: float = float(forecast.probabilities[0, rank])
                points = np.vstack([evader[index:index + 1], forecast.trajectories[0, rank]])
                line.set_data_3d(*points.T)
                line.set_linewidth(0.8 + 3.2 * probability)
                line.set_alpha(0.4 + 0.6 * probability)
                end_marker.set_data_3d(*points[-1:].T)
                end_marker.set_alpha(0.4 + 0.6 * probability)

        set_limits(close_up, focus - half_width, focus + half_width)
        close_destination.set_data_3d(*inside(destination[None], focus).T)

        text: str = f"$t$ = {time[index]:.1f} s,  range = {distance[index]:.1f} m"
        text += f",  evader-destination = {np.linalg.norm(destination - evader[index]):.1f} m"

        if forecast is None:
            text += f"   (forecasts start after {history * dt:.0f} s of history)"
        else:
            text += "   forecasts: " + ",  ".join(f"#{rank + 1} {100 * p:.0f}%" for rank, p in enumerate(forecast.probabilities[0]))

        if intercept_index is not None and index >= intercept_index:
            point = evader[intercept_index]
            interception.set_data_3d([point[0]], [point[1]], [point[2]])
            close_interception.set_data_3d(*inside(point[None], focus).T)
            text += f"   (intercepted at $t$ = {time[intercept_index]:.1f} s)"
        elif index == len(time) - 1 and arrived:
            text += f"   (evader reached the destination at $t$ = {time[-1]:.1f} s)"
        elif index == len(time) - 1 and outcome == "miss":
            text += f"   (time limit reached, minimum range {distance.min():.1f} m)"

        readout.set_text(text)
        return []

    update(frames[0])

    if not show:
        return figure, update, forecasts

    figure._animation = FuncAnimation(figure, update, frames=frames, interval=max(1.0, 1000 * dt * stride / speed),
                                      blit=False, repeat=False)
    plt.show()
    return figure, update, forecasts
