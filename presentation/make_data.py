"""Build presentation/data.js: every number shown on the slides, read from the project's files.

Run from the project root with the project environment:
    .venv312/bin/python presentation/make_data.py
Sources: results/experiments.csv, eval/evaluation_results.csv, eval/render_logs/,
the cached BTC data, and the saved A models (models/, created by A_agent.ipynb).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import (EVAL_DIR, POSITIONS, RESULTS_FILE, SEEDS, evaluate_over_starts, load_data,  # noqa: E402
                    make_env, run_episode, set_seed)
from dqn_agent import DoubleDQNAgent, DQNAgent  # noqa: E402

log = pd.read_csv(RESULTS_FILE).set_index("experiment")
splits = load_data()
data = {}

# 1. Every logged experiment (validation, mean and std over 3 seeds)
data["log"] = {name: {"excess": row.excess_return_mean, "std": row.excess_return_std,
                      "dd": row.max_drawdown_mean, "trades": row.n_trades_mean, "ret": row.portfolio_return_mean,
                      "change": row.change}
               for name, row in log.iterrows()}

# 2. BTC per period: daily closes and total change
data["periods"] = {}
for key in ["train", "validation", "evaluation", "train_full"]:
    close = splits[key]["close"]
    daily = close.resample("D").last().dropna()
    data["periods"][key] = {"start": f"{close.index[0]:%d %b %Y}", "end": f"{close.index[-1]:%d %b %Y}",
                            "change": float(close.iloc[-1] / close.iloc[0] - 1), "hours": int(len(close)),
                            "daily": [round(float(v)) for v in daily]}
months = splits["train_full"]["close"].resample("MS").agg(["first", "last"])
data["months_down"] = int(((months["last"] / months["first"] - 1) < 0).sum())
data["months_total"] = int(len(months))

# 3. Per-seed validation results of A's saved agents (greedy, deterministic)
env_val = make_env(splits["validation"])
state_size, n_actions = env_val.observation_space.shape[0], env_val.action_space.n
A_RUNS = {"A0-baseline": (DoubleDQNAgent, {}), "A1-dqn": (DQNAgent, {}),
          "A2-gamma-0.9": (DoubleDQNAgent, {"gamma": 0.9}), "A3-target-2000": (DoubleDQNAgent, {"target_update_freq": 2000})}
data["seeds"], data["positions_a0"] = {}, {}
for name, (cls, kwargs) in A_RUNS.items():
    data["seeds"][name] = []
    for seed in SEEDS:
        set_seed(seed)
        agent = cls(state_size=state_size, n_actions=n_actions, **kwargs)
        agent.load_model(ROOT / "models" / f"{name}_seed{seed}.pth")
        metrics, _ = evaluate_over_starts(agent, env_val)
        data["seeds"][name].append(float(metrics["excess_return"]))
        if name == "A0-baseline":  # share of hours per position, episode starting out of the market (as in A 3.2)
            run_episode(agent, env_val, initial_position=0)
            held = np.asarray(env_val.unwrapped.historical_info["position"], dtype=float)
            data["positions_a0"][str(seed)] = {str(p): float(np.mean(held == p)) for p in POSITIONS}
    check = np.mean(data["seeds"][name])
    assert abs(check - log.at[name, "excess_return_mean"]) < 1e-3, (name, check)

# 4. Official evaluation (submitted CSV) and the final agent's positions (first render log)
ev = pd.read_csv(EVAL_DIR / "evaluation_results.csv")
data["eval"] = {"agent": float(ev.portfolio_return.mean()), "agent_min": float(ev.portfolio_return.min()),
                "agent_max": float(ev.portfolio_return.max()), "market": float(ev.market_return.mean()),
                "excess": float(ev.excess_return.mean()), "episodes": int(len(ev)), "steps": int(ev.steps.iloc[0])}
first_log = sorted((EVAL_DIR / "render_logs").glob("*.pkl"))[0]
held = pd.read_pickle(first_log)["position"].astype(float).to_numpy()
data["eval"]["short_share"] = float(np.mean(held < 0))
data["eval"]["changes"] = int(np.sum(np.diff(held) != 0))

out = ROOT / "presentation" / "data.js"
out.write_text("const DATA = " + json.dumps(data, indent=1) + ";\n")
print("written", out)
print({k: [round(x, 4) for x in v] for k, v in data["seeds"].items()})
print(data["positions_a0"])
print({k: v for k, v in data["eval"].items()})
print({k: (v["start"], v["end"], round(v["change"], 4)) for k, v in data["periods"].items()}, data["months_down"], data["months_total"])
