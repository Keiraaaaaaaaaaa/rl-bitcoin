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
| `A_agent.ipynb` | A | Step 1 setup and step 2 baseline (done), agent experiments |
| `dqn_agent.py` | A | DQN and Double DQN from TD3, adapted to trading (`train_agent`, `choose_action_eval`) |
| `B_data_reward.ipynb` | B | Data and reward experiments, final agent |
| `results/experiments.csv` | A + B | One line per experiment (validation, mean and std over 3 seeds), written by `log_result` |

## Periods

| Period | Dates (UTC, end excluded) | Used for |
| --- | --- | --- |
| `train` | 2025-08-17 → 2026-06-17 | learning |
| `validation` | 2026-06-17 → 2026-08-17 | comparing experiments |
| `train_full` | 2025-08-17 → 2026-08-17 | retraining the final agent |
| `evaluation` | 2026-08-17 → 2026-09-17 | once, for the submitted CSV |

## Reference results (validation, 3 seeds)

| Agent | Portfolio return | Excess return vs BTC | Max drawdown | Trades |
| --- | --- | --- | --- | --- |
| Buy & hold | -4.3% | 0.0% | 11.8% | 1 |
| Random | -2.6% ± 6.5% | +1.7% ± 6.5% | 13.1% | ~1,175 |
| Baseline Double DQN (A0) | +1.4% ± 19.8% | +5.7% ± 19.8% | 14.6% | ~556 |

## Rules

- Never pick settings by looking at the evaluation period; compare experiments on validation (2026-06-17 to 2026-08-17).
- One change at a time vs the baseline, on seeds 23, 24 and 25.
- `common.py` is changed only after agreeing on it together.
