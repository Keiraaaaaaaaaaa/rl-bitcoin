"""Shared code for the DRL trading project.

Everything both of us need lives here, so that every experiment uses the same
data, the same environment settings and the same evaluation:

1. Dates and settings          (periods, positions, fees, seeds)
2. Data                        (download from Binance, check, features, split)
3. Environment                 (make_env)
4. Reference agents            (random, buy & hold)
5. Evaluation                  (one episode, several seeds, results log)
6. Plots
7. Official evaluation         (evaluate_agent, copied unchanged from the instructions)

Change this file only after agreeing on it together.
"""

import json
import random
import ssl
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import certifi
import gymnasium as gym
import gym_trading_env  # noqa: F401  (registers "TradingEnv" in gymnasium)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

# ---------------------------------------------------------------------------
# 1. Dates and settings
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
EVAL_DIR = PROJECT_DIR / "eval"
RESULTS_FILE = PROJECT_DIR / "results" / "experiments.csv"

# All dates are UTC; every period includes its start and excludes its end.
EVAL_START = pd.Timestamp("2026-08-17", tz="UTC")   # fixed by the instructions
EVAL_END = pd.Timestamp("2026-09-17", tz="UTC")     # fixed by the instructions
VAL_START = EVAL_START - pd.DateOffset(months=2)     # 2026-06-17: last 2 months before evaluation
TRAIN_START = EVAL_START - pd.DateOffset(years=1)    # 2025-08-17: one year of history, as in the instructions
DOWNLOAD_START = TRAIN_START - pd.Timedelta(days=7)  # 7 extra days so rolling features are ready on day 1

POSITIONS = [-1, 0, 0.5, 1, 2]        # short, out, half long, long, 2x leverage (instructions' default)
TRADING_FEES = 0.01 / 100             # 0.01% per trade (Binance fees)
BORROW_INTEREST_RATE = 0.0003 / 100   # 0.0003% per hour when borrowing (short or leverage)
SEEDS = [23, 24, 25]                  # same seeds as in TD3


def set_seed(seed):
    """Make a run reproducible (same idea as in TD3).

    The trading environment draws its random initial position with NumPy's
    global generator, so seeding NumPy also fixes the environment.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# 2. Data
# ---------------------------------------------------------------------------
def validate_hourly(frame, start, end, label):
    """Raise an error if an hourly candle is missing or invalid (from the instructions)."""
    expected = pd.date_range(start, end, freq="h", inclusive="left")
    missing = expected.difference(frame.index)
    unexpected = frame.index.difference(expected)
    if (frame.empty or frame.index.has_duplicates or not frame.index.is_monotonic_increasing
            or len(missing) or len(unexpected)):
        raise ValueError(f"{label}: incomplete/invalid hourly data; "
                         f"missing={len(missing)}, unexpected={len(unexpected)}, "
                         f"first missing={missing[:5].tolist()}")
    values = frame[["open", "high", "low", "close", "volume"]]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"{label}: non-finite OHLCV values")
    if ((values[["open", "high", "low", "close"]] <= 0).any().any()
            or (values["volume"] < 0).any()
            or (values["high"] < values[["open", "low", "close"]].max(axis=1)).any()
            or (values["low"] > values[["open", "high", "close"]].min(axis=1)).any()):
        raise ValueError(f"{label}: invalid OHLCV values")


def download_btc_data():
    """Hourly BTC/USDT candles from Binance's public API, cached in data/ (from the instructions)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"binance-BTCUSDT-1h-{DOWNLOAD_START:%Y%m%d}-{EVAL_END:%Y%m%d}.pkl"
    if path.exists():
        df = pd.read_pickle(path)
    else:
        rows = []
        cursor = int(DOWNLOAD_START.timestamp() * 1000)
        end_ms = int(EVAL_END.timestamp() * 1000)
        while cursor < end_ms:
            query = urlencode(dict(symbol="BTCUSDT", interval="1h", startTime=cursor,
                                   endTime=end_ms - 1, limit=1000))
            with urlopen("https://data-api.binance.vision/api/v3/klines?" + query, timeout=30,
                         context=ssl.create_default_context(cafile=certifi.where())) as response:
                batch = json.load(response)
            if not isinstance(batch, list) or not batch:
                raise RuntimeError(f"Binance returned no usable data at {cursor}: {batch}")
            next_cursor = int(batch[-1][0]) + 3_600_000
            if next_cursor <= cursor:
                raise RuntimeError("Binance pagination did not advance")
            rows.extend(batch)
            cursor = next_cursor
            time.sleep(0.1)
        df = pd.DataFrame([row[1:6] for row in rows],
                          columns=["open", "high", "low", "close", "volume"], dtype=float,
                          index=pd.to_datetime([row[0] for row in rows], unit="ms", utc=True))
        df.index.name = "date_open"
        df["date_close"] = pd.to_datetime([row[6] for row in rows], unit="ms", utc=True)
    validate_hourly(df, DOWNLOAD_START, EVAL_END, "Downloaded data")
    df.to_pickle(path)
    return df


def add_base_features(df):
    """The instructions' features. The environment uses every column whose name contains "feature".

    All of them only use the current and past candles, so nothing leaks from the future.
    """
    df = df.copy()
    df["feature_close"] = df["close"].pct_change()                              # hourly return
    df["feature_open"] = df["open"] / df["close"]                                # candle shape
    df["feature_high"] = df["high"] / df["close"]
    df["feature_low"] = df["low"] / df["close"]
    df["feature_volume"] = df["volume"] / df["volume"].rolling(7 * 24).max()    # volume vs last week's max
    return df.replace([np.inf, -np.inf], np.nan).dropna()


def load_data(add_features=add_base_features):
    """Download (or read the cache), add features, and split into periods.

    Returns a dict of DataFrames:
      "train"       2025-08-17 -> 2026-06-17   to learn
      "validation"  2026-06-17 -> 2026-08-17   to compare experiments and choose settings
      "train_full"  2025-08-17 -> 2026-08-17   to retrain the final agent (train + validation)
      "evaluation"  2026-08-17 -> 2026-09-17   official test period: use it ONCE, for the final CSV

    `add_features` lets an experiment swap in another feature function.
    Features are computed on the whole history before splitting; they only look
    at the past, so the first hours of each period are not wasted.
    """
    df = add_features(download_btc_data())
    periods = {
        "train": (TRAIN_START, VAL_START),
        "validation": (VAL_START, EVAL_START),
        "train_full": (TRAIN_START, EVAL_START),
        "evaluation": (EVAL_START, EVAL_END),
    }
    splits = {}
    for name, (start, end) in periods.items():
        part = df.loc[(df.index >= start) & (df.index < end)].copy()
        validate_hourly(part, start, end, name)
        splits[name] = part
    assert splits["train"].index.max() < splits["validation"].index.min() < splits["evaluation"].index.min()
    assert splits["train_full"].index.max() < splits["evaluation"].index.min(), "train/evaluation overlap"
    return splits


def describe_splits(splits, hide_returns=("evaluation",)):
    """One row per period: dates, number of hours and BTC's move over the period.

    The evaluation period's move is hidden by default: knowing it could steer our choices.
    """
    rows = []
    for name, part in splits.items():
        move = part["close"].iloc[-1] / part["close"].iloc[0] - 1
        rows.append({
            "period": name,
            "start": part.index.min().strftime("%Y-%m-%d"),
            "end (excluded)": (part.index.max() + pd.Timedelta(hours=1)).strftime("%Y-%m-%d"),
            "hours": len(part),
            "BTC return": "hidden" if name in hide_returns else f"{move:+.1%}",
        })
    return pd.DataFrame(rows).set_index("period")


# ---------------------------------------------------------------------------
# 3. Environment
# ---------------------------------------------------------------------------
def prepare_env_data(frame):
    """Remove the timezone from dates, as TradingEnv expects (from the instructions)."""
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index, utc=True).tz_localize(None)
    if "date_close" in frame.columns:
        frame["date_close"] = pd.to_datetime(frame["date_close"], utc=True).dt.tz_localize(None)
    return frame


def make_env(frame, positions=POSITIONS, reward_function=None, max_episode_duration="max", verbose=0):
    """Trading environment on one period, with the instructions' fees.

    - Observation: the feature columns + 2 dynamic features (last position taken, real position).
    - Action: the index of a position in `positions`.
    - Reward (default): log(portfolio value now / portfolio value one hour ago).
    - `reward_function` (history -> float) and `max_episode_duration` are for experiments.
    """
    kwargs = dict(
        name="BTCUSD",
        df=prepare_env_data(frame),
        positions=positions,
        trading_fees=TRADING_FEES,
        borrow_interest_rate=BORROW_INTEREST_RATE,
        max_episode_duration=max_episode_duration,
        verbose=verbose,
    )
    if reward_function is not None:
        kwargs["reward_function"] = reward_function
    return gym.make("TradingEnv", **kwargs)


# ---------------------------------------------------------------------------
# 4. Reference agents (the minimum a trained agent should beat)
# ---------------------------------------------------------------------------
class RandomAgent:
    """Picks a random position every hour."""

    def __init__(self, n_actions):
        self.n_actions = n_actions

    def choose_action_eval(self, state):
        return np.random.randint(self.n_actions)


class BuyAndHoldAgent:
    """Buys BTC at the start and never sells (position 1): it earns exactly the market return, minus fees."""

    def __init__(self, positions=POSITIONS):
        self.action = positions.index(1)

    def choose_action_eval(self, state):
        return self.action


# ---------------------------------------------------------------------------
# 5. Evaluation
# ---------------------------------------------------------------------------
def run_episode(agent, env, initial_position=None):
    """Play one full episode with `agent.choose_action_eval` and return its metrics.

    `initial_position`: the position held before the first hour. None = random,
    as in the instructions' environment.
    Returns (metrics dict, portfolio value per hour as a pd.Series).
    """
    if initial_position is not None:
        env.unwrapped.initial_position = initial_position
    try:
        obs, info = env.reset()
    finally:
        env.unwrapped.initial_position = "random"
    done = truncated = False
    total_reward = 0.0
    while not (done or truncated):
        obs, reward, done, truncated, info = env.step(agent.choose_action_eval(obs))
        total_reward += reward

    history = env.unwrapped.historical_info
    values = history["portfolio_valuation"].astype(float)
    closes = history["data_close"].astype(float)
    positions = history["position"].astype(float)
    peak = np.maximum.accumulate(values)
    metrics = {
        "portfolio_return": values[-1] / values[0] - 1,
        "market_return": closes[-1] / closes[0] - 1,
        "max_drawdown": float(np.max(1 - values / peak)),     # worst fall from a previous peak
        "n_trades": int(np.sum(np.diff(positions) != 0)),     # number of position changes
        "total_reward": total_reward,
        "steps": len(values) - 1,
    }
    metrics["excess_return"] = metrics["portfolio_return"] - metrics["market_return"]
    curve = pd.Series(values, index=pd.to_datetime(history["date"]), name="portfolio value")
    return metrics, curve


def evaluate_over_starts(agent, env):
    """Play one episode from EACH possible initial position and average the results.

    Why: the agent sees its current position in its state, and the environment
    starts from a random position. With a single episode, the same agent scored
    -3.9% or +6.9% on validation depending on that random start (step 2). Averaging
    over all starts removes this noise, so differences between experiments come
    from the agents, not from the draw.
    Returns (mean metrics dict, mean portfolio curve).
    """
    results = [run_episode(agent, env, initial_position=p) for p in env.unwrapped.positions]
    metrics = pd.DataFrame([m for m, _ in results]).mean().to_dict()
    curve = pd.concat([c for _, c in results], axis=1).mean(axis=1).rename("portfolio value")
    return metrics, curve


def evaluate_seeds(make_agent, env, seeds=SEEDS):
    """Run `make_agent(seed)` for each seed and evaluate it from every initial position.

    `make_agent(seed)` must return a ready agent: for the reference agents it just
    builds one; for a learning agent it trains one with that seed.
    Returns (one row of metrics per seed, {seed: mean portfolio curve}).
    """
    rows, curves = [], {}
    for seed in seeds:
        set_seed(seed)
        agent = make_agent(seed)
        set_seed(seed)  # the random agent's draws do not depend on what training did
        metrics, curves[seed] = evaluate_over_starts(agent, env)
        rows.append({"seed": seed, **metrics})
    return pd.DataFrame(rows).set_index("seed"), curves


def summarize(per_seed):
    """Mean and standard deviation across seeds, one row per metric."""
    return per_seed.agg(["mean", "std"]).T


def log_result(experiment, change, per_seed, period="validation", owner=""):
    """Append one line to results/experiments.csv (mean and std across seeds).

    Log every experiment, including the ones that did not work: this file is
    the basis of the presentation.
    """
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    row = {"date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "experiment": experiment,
           "owner": owner, "change": change, "period": period, "n_seeds": len(per_seed)}
    for col in ["portfolio_return", "excess_return", "max_drawdown", "n_trades"]:
        row[f"{col}_mean"] = round(per_seed[col].mean(), 4)
        row[f"{col}_std"] = round(per_seed[col].std(), 4) if len(per_seed) > 1 else 0.0
    new = pd.DataFrame([row])
    if RESULTS_FILE.exists():
        log = pd.read_csv(RESULTS_FILE)
        log = log[log["experiment"] != experiment]  # re-running an experiment replaces its line
        new = pd.concat([log, new], ignore_index=True)
    log = new
    log.to_csv(RESULTS_FILE, index=False)
    return log


# ---------------------------------------------------------------------------
# 6. Plots
# ---------------------------------------------------------------------------
def plot_splits(splits):
    """BTC price over the training and validation periods (the evaluation period is not drawn, on purpose)."""
    fig, ax = plt.subplots(figsize=(12, 4))
    colors = {"train": "tab:blue", "validation": "tab:orange"}
    for name, color in colors.items():
        part = splits[name]
        ax.plot(part.index, part["close"], color=color, lw=0.8, label=name)
        ax.axvspan(part.index.min(), part.index.max(), color=color, alpha=0.07)
    ax.set_ylabel("BTC price (USDT)")
    ax.set_title("BTC/USDT hourly close: training and validation periods")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def plot_curves(curves_by_label, title):
    """Portfolio value over time for several strategies (one line per label).

    `curves_by_label`: {label: pd.Series} or {label: {seed: pd.Series}} (then the mean across seeds is drawn).
    """
    fig, ax = plt.subplots(figsize=(12, 4))
    for label, curves in curves_by_label.items():
        if isinstance(curves, dict):
            curves = pd.concat(curves, axis=1).mean(axis=1)
        ax.plot(curves.index, curves.values / curves.iloc[0], lw=1, label=label)
    ax.axhline(1, color="grey", lw=0.6, ls="--")
    ax.set_ylabel("Portfolio value (start = 1)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def plot_training(rewards, losses=None, window=10):
    """Training curves, as in the TDs: reward per episode (+ moving average) and loss."""
    n = 2 if losses is not None else 1
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4), squeeze=False)
    ax = axes[0, 0]
    ax.plot(rewards, alpha=0.4, label="per episode")
    if len(rewards) >= window:
        ax.plot(pd.Series(rewards).rolling(window).mean(), label=f"{window}-episode average")
    ax.set_xlabel("episode")
    ax.set_ylabel("total reward")
    ax.legend()
    if losses is not None:
        axes[0, 1].plot(losses, alpha=0.7)
        axes[0, 1].set_xlabel("episode")
        axes[0, 1].set_ylabel("average loss")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 7. Official evaluation (copied unchanged from the instructions notebook)
#    Use it only at the end, on the evaluation period, to produce the CSV we submit.
# ---------------------------------------------------------------------------
def evaluate_agent(agent, env, num_episodes=10, max_steps=None, render=False, csv_path="evaluation_results.csv", renderer_logs_dir="render_logs"):
    """
    Evaluate the agent on the environment for a number of episodes.
    """

    results = []
    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        step = 0
        reward_total = 0.0
        while not done and not truncated:
            action = agent.choose_action_eval(obs)
            obs, reward, done, truncated, info = env.step(action)
            reward_total += reward
            step += 1
            if (max_steps is not None) and (step >= max_steps):
                break

        # Get metrics from the environment
        metrics = env.get_metrics()
        # Transform metrics
        # Assume metrics contain keys "Portfolio Return" and "Market Return" as strings like "45.24%"
        port_ret = float(metrics["Portfolio Return"].strip('%')) / 100.0
        market_ret = float(metrics["Market Return"].strip('%')) / 100.0

        results.append({
            "episode": ep+1,
            "portfolio_return": port_ret,
            "market_return": market_ret,
            "excess_return": port_ret - market_ret,
            "steps": step,
            "total_reward": reward_total,
        })
        if render:
            print(f"Eval Episode {ep+1}: Total Reward: {reward_total:.2f}, Portfolio Return: {port_ret:.2%}, Market Return: {market_ret:.2%}, Excess Return: {(port_ret - market_ret):.2%}, Steps: {step}")
            time.sleep(1)  # Pause between episodes in case the execution is too fast and files are not saved properly
            env.save_for_render(dir = renderer_logs_dir)

    df_results = pd.DataFrame(results)

    df_results.to_csv(csv_path, index=False)
    print(f"Saved submission to {csv_path}")

    return df_results
