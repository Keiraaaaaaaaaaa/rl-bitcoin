# DRL Trading project

Deep reinforcement learning agent (Double DQN) trading BTC/USDT hourly data in Gym Trading Env.

- Evaluation period (fixed by the instructions): 2026-08-17 00:00 UTC to 2026-09-17 00:00 UTC, end excluded.
- Deliverables: code + `eval/evaluation_results.csv`, uploaded before the presentation at the last class session.

## Setup (Python 3.12)

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
pip install -r requirements.txt
```

Then open the notebooks with the `.venv312` kernel. The first run of `load_data()` downloads the data from Binance (about 40 s) and caches it in `data/`.

## Files

| File | Owner | Content |
| --- | --- | --- |
| `Project_Instruction_New_Class.ipynb` | — | Instructions and provided code |
| `common.py` | A + B | Shared code: data and periods, `make_env`, reference agents, evaluation on 3 seeds, results log, plots, official `evaluate_agent` |
| `A_agent.ipynb` | A | Steps 1 to 4 (done): setup, baseline, analysis, agent experiments, hand-over to B. Runs in about 30 minutes |
| `dqn_agent.py` | A | DQN and Double DQN from TD3, adapted to trading (`train_agent`, `choose_action_eval`) |
| `B_BRIEF.md` | B | B's brief: rules, what A found, the shared code, B's experiments and the final agent step by step |
| `B_data_reward.ipynb` | B | Data and reward experiments, final agent |
| `results/experiments.csv` | A + B | One line per experiment (validation, mean and std over 3 seeds), written by `log_result` |

## Periods

| Period | Dates (UTC, end excluded) | Used for |
| --- | --- | --- |
| `train` | 2025-08-17 → 2026-06-17 | learning |
| `validation` | 2026-06-17 → 2026-08-17 | comparing experiments |
| `train_full` | 2025-08-17 → 2026-08-17 | retraining the final agent |
| `evaluation` | 2026-08-17 → 2026-09-17 | once, for the submitted CSV |

## Results so far (validation, 3 seeds)

Each agent is evaluated from all 5 starting positions and averaged: with a single random start, the same agent's score changed by several points depending on the draw.

| Agent | Portfolio return | Excess return vs BTC | Max drawdown | Trades |
| --- | --- | --- | --- | --- |
| Buy & hold | -4.3% | 0.0% | 11.8% | 1 |
| Random | -17.4% ± 3.4% | -13.2% ± 3.4% | 23.6% | ~1,174 |
| A0 baseline: Double DQN, TD3 settings | -9.3% | -5.0% ± 6.5% | 17.8% | ~413 |
| A1 plain DQN | -12.7% | -8.5% ± 9.4% | 22.2% | ~766 |
| **A2 Double DQN, gamma 0.9 (new reference)** | **-5.8%** | **-1.5% ± 2.6%** | **11.8%** | **~208** |
| A3 target network copied every 2,000 updates | -10.0% | -5.7% ± 8.7% | 17.1% | ~605 |

No agent beats buy & hold yet. B starts from A2: see "Hand-over to B" at the end of `A_agent.ipynb`.

## Rules

- Never pick settings by looking at the evaluation period; compare experiments on validation (2026-06-17 to 2026-08-17).
- One change at a time vs the baseline, on seeds 23, 24 and 25.
- `common.py` is changed only after agreeing on it together.
