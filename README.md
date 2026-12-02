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

Then open the notebooks with the `.venv312` kernel. **Start with `00_overview.ipynb`**: the whole project on one page, read from the logged results (runs in seconds, no training). The first run of `load_data()` downloads the data from Binance (about 40 s) and caches it in `data/`.

## Files

| File | Owner | Content |
| --- | --- | --- |
| `00_overview.ipynb` | A + B | Summary: task, algorithm choice, market per period, baseline diagnosis, all experiments, official result, lessons |
| `Project_Instruction_New_Class.ipynb` | — | Instructions and provided code |
| `common.py` | A + B | Shared code: data and periods, `make_env`, reference agents, evaluation on 3 seeds, results log, plots, official `evaluate_agent` |
| `A_agent.ipynb` | A | Steps 1 to 4 (done): setup, baseline, analysis, agent experiments, hand-over to B. Runs in about 30 minutes |
| `dqn_agent.py` | A | DQN and Double DQN from TD3, adapted to trading (`train_agent`, `choose_action_eval`) |
| `B_BRIEF.md` | B | B's brief: rules, what A found, the shared code, B's experiments and the final agent step by step |
| `B_data_reward.ipynb` | B | Data and reward experiments B0-B6, final agent |
| `presentation/` | A + B | Slides for the presentation: `deck-standalone.html` (offline, arrow keys), `deck.pdf`, `deck.pptx`; `deck.html` is the source, its numbers come from `data.js`, built by `make_data.py` |
| `results/experiments.csv` | A + B | One line per experiment (validation, mean and std over 3 seeds), written by `log_result` |

## Periods

| Period | Dates (UTC, end excluded) | Used for |
| --- | --- | --- |
| `train` | 2025-08-17 → 2026-06-17 | learning |
| `validation` | 2026-06-17 → 2026-08-17 | comparing experiments |
| `train_full` | 2025-08-17 → 2026-08-17 | retraining the final agent |
| `evaluation` | 2026-08-17 → 2026-09-17 | once, for the submitted CSV |

## Results (validation, 3 seeds)

Each agent is evaluated from all 5 starting positions and averaged: with a single random start, the same agent's score changed by several points depending on the draw.

| Agent | Portfolio return | Excess return vs BTC | Max drawdown | Trades |
| --- | --- | --- | --- | --- |
| Buy & hold | -4.3% | 0.0% | 11.8% | 1 |
| Random | -17.4% ± 3.4% | -13.2% ± 3.4% | 23.6% | ~1,174 |
| A0 baseline: Double DQN, TD3 settings | -9.3% | -5.0% ± 6.5% | 17.8% | ~413 |
| A1 plain DQN | -12.7% | -8.5% ± 9.4% | 22.2% | ~766 |
| **A2 Double DQN, gamma 0.9 (new reference)** | **-5.8%** | **-1.5% ± 2.6%** | **11.8%** | **~208** |
| A3 target network copied every 2,000 updates | -10.0% | -5.7% ± 8.7% | 17.1% | ~605 |

B's experiments (`B_data_reward.ipynb`): B3 (6h/24h/72h returns and volatility) has the best mean (+4.4% ± 7.1%) but trades too much; B4 (trade penalty) was promoted (-0.0% ± 3.9%, 113 trades, 8.2% drawdown); the ensemble of B4's 3 seeds gives +1.9% with 23 trades. B6 combined B3's features with B4's penalty, but failed the promotion checks (-19.7% ± 6.7%, 853 trades, 32.1% drawdown).

## Official evaluation (17 Aug – 17 Sep 2026, run once)

Final agent: ensemble of 3 Double DQN networks with B4's settings, retrained on `train_full`. Result in `eval/evaluation_results.csv`: **-14.9%** while BTC rose **+21.1%** (excess **-36.0 points**). The agent stayed short 97.6% of the time: it learned the bearish trend of its training year, and the flat validation months could not reveal that bias. See the last section of `B_data_reward.ipynb`.

## Rules

- Never pick settings by looking at the evaluation period; compare experiments on validation (2026-06-17 to 2026-08-17).
- One change at a time vs the baseline, on seeds 23, 24 and 25.
- `common.py` is changed only after agreeing on it together.
