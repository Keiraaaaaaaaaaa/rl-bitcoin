# DRL Trading project

Deep reinforcement learning agent (Double DQN) trading BTC/USDT hourly data in Gym Trading Env.

- Evaluation period (fixed by the instructions): 2026-08-17 00:00 UTC to 2026-09-17 00:00 UTC, end excluded.
- Deliverables: code + `eval/evaluation_results.csv`, uploaded before the presentation at the last class session.

## Setup (Python 3.12)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Files

| File | Owner | Content |
| --- | --- | --- |
| `Project_Instruction_New_Class.ipynb` | — | Instructions and provided code (data, environment, `evaluate_agent`) |
| `common.py` | A + B | Shared code: data, train / validation / test split, environment, evaluation, baselines |
| `A_agent.ipynb` | A | Baseline and agent experiments |
| `B_data_reward.ipynb` | B | Data and reward experiments, final agent |

## Rules

- Never pick settings by looking at the evaluation period; compare experiments on validation (2026-06-17 to 2026-08-17).
- One change at a time vs the baseline, on seeds 23, 24 and 25.
- `common.py` is changed only after agreeing on it together.
