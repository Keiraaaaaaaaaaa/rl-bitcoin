# Brief for B (and B's coding assistant)

You are helping **person B** of a two-person student team finish a graded deep reinforcement learning project.
Read this whole file first, then `README.md`, then the end of `A_agent.ipynb` (section "Hand-over to B").

## 1. The project in one paragraph

Train a deep RL agent (an algorithm from the course) to trade BTC/USDT hourly in Gym Trading Env, then improve it with motivated experiments.
The instructions are in `Project_Instruction_New_Class.ipynb`. Grading: implementation 25%, **optimisation 50%** (analysis, motivated changes, systematic comparison with the baseline, explaining what worked and what did not), presentation 25%. The top 3 teams on the evaluation results get a 10% bonus.
**Deadline: presentation on 3 December 2026** (last class session), 10 minutes + Q&A. Code and `evaluation_results.csv` must be uploaded **before** the presentation. No written report.

## 2. How the work is split (sequential plan)

| Step | Who | Status |
| --- | --- | --- |
| 1–4. Setup, baseline, analysis, agent experiments | A | **done** (`A_agent.ipynb`) |
| 5. Hand-over | A → B | now |
| **6. Data and reward experiments** | **B** | to do, 30 Nov – 1 Dec |
| **7. Final agent and official CSV** | **B** | to do, by 1 Dec |
| 8. Re-run B's notebook from scratch and check | A | 2 Dec |
| 9. Slides and rehearsal | A + B | 2 Dec |
| **10. Upload code + CSV** | **B** | 2 Dec, before the presentation |

B works in a new notebook, **`B_data_reward.ipynb`**. B presents, in the 10-minute talk, B's own experiments, the final agent against the baselines, and the conclusions (about 5 minutes).

## 3. Rules (do not break them)

1. **The evaluation period (2026-08-17 → 2026-09-17) is used exactly once**, at step 7, to produce the CSV. Never choose a setting, a seed, an episode or a feature by looking at it. All comparisons use the **validation** period (2026-06-17 → 2026-08-17).
2. **One change at a time** compared with the current reference, on the 3 seeds `SEEDS = [23, 24, 25]`, evaluated with `evaluate_seeds` (it averages over the 5 starting positions; this matters, see section 5).
3. **Log every experiment** with `log_result(...)`, including the ones that fail. `results/experiments.csv` is the basis of the slides.
4. **Write conclusions only from the numbers the notebook actually printed.** Never invent or round results favourably. A failed experiment, explained, earns points.
5. **Do not edit `A_agent.ipynb` or `dqn_agent.py`** (A owns them). `common.py` is shared: change it only if really needed, and tell A. New helper code goes in `B_data_reward.ipynb`.
6. **Commit messages carry no AI attribution** (no "Co-Authored-By: Claude" line). Commit and push only when B asks.
7. Explain every choice in plain words in markdown cells, like `A_agent.ipynb` does: what we observed, what we change, why (link to the course when possible), result, conclusion.

## 4. Setup

```bash
git clone <repo URL>            # if port 22 is blocked: ssh://git@ssh.github.com:443/<owner>/rl-bitcoin.git
cd rl-bitcoin
python3.12 -m venv .venv312
source .venv312/bin/activate
pip install -r requirements.txt
```

Use the `.venv312` kernel. The first `load_data()` downloads the data from Binance (about 40 s) and caches it in `data/`.
Long runs: `.venv312/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 B_data_reward.ipynb` (run it in the background; one experiment takes about 6 minutes).

## 5. What A found (read before changing anything)

Validation period, 3 seeds, each agent averaged over the 5 starting positions:

| Agent | Excess return vs BTC | Trades | Max drawdown |
| --- | --- | --- | --- |
| Buy & hold | 0.0% | 1 | 11.8% |
| Random | -13.2% ± 3.4% | ~1,174 | 23.6% |
| A0 baseline: Double DQN, TD3 settings | -5.0% ± 6.5% | ~413 | 17.8% |
| A1 plain DQN | -8.5% ± 9.4% | ~766 | 22.2% |
| **A2 Double DQN, gamma 0.9 — current reference** | **-1.5% ± 2.6%** | **~208** | **11.8%** |
| A3 target network copied every 2,000 updates | -5.7% ± 8.7% | ~605 | 17.1% |

**No agent beats buy & hold yet.** A's diagnosis (section 3 of `A_agent.ipynb`):
- Training is unstable: the validation result jumps by tens of points from one episode to the next.
- Each seed mostly holds one direction (one seed short 93% of the time, another long 86%), with no link to the price: the agent learned a bias, not when to trade.
- The Q-values barely separate the actions: the gap between the best and second-best action (about 0.0003–0.0006) is smaller than one hour of BTC movement (0.24%).
- **The learning signal is too weak.** Hourly rewards are around 0.001, and the state only describes the last hour. On top of that, three of the five features (`feature_open`, `feature_high`, `feature_low`) are ratios that stay at 1.00 with a standard deviation of about 0.004: the network sees almost constants.

Measurement note: with a single random starting position, the same agent's score moved by several points depending on the draw (the random agent looked like +1.7% over the market; averaged, it is -13.2%). Always use `evaluate_seeds`.

## 6. The shared code you will use

`common.py`:
- `load_data(add_features=add_base_features)` → dict of DataFrames `"train"`, `"validation"`, `"train_full"` (train + validation), `"evaluation"`. Pass your own feature function to change the state. **The environment uses every column whose name contains `feature`**, and the function receives the whole history (from 2025-08-10) before the split.
- `make_env(frame, positions=POSITIONS, reward_function=None, max_episode_duration="max", verbose=0)` → the instructions' environment with their fees. `reward_function(history) -> float`; the default is `log(value_now / value_one_hour_ago)`. In a reward function, `history["portfolio_valuation", -1]`, `history["position", -1]` and `history["position", -2]` give the latest values.
- `evaluate_seeds(make_agent, env, seeds=SEEDS)` → `(one row of metrics per seed, {seed: curve})`. `make_agent(seed)` must return a ready (trained) agent. Metrics: `portfolio_return`, `market_return`, `excess_return`, `max_drawdown`, `n_trades`, `total_reward`, `steps`.
- `log_result(experiment, change, per_seed, owner="B")` → appends to `results/experiments.csv` (re-running an experiment replaces its line).
- `RandomAgent`, `BuyAndHoldAgent`, `plot_curves`, `plot_training`, `set_seed`, `SEEDS`, `POSITIONS`, `EVAL_DIR`.
- `evaluate_agent(...)`: the instructions' official evaluation, copied unchanged. Use it only at step 7.

`dqn_agent.py`:
- `DoubleDQNAgent`, `DQNAgent` (TD3 code, adaptations marked `CHANGE vs TD3`), each with `choose_action_eval(state)`, `save_model(path)`, `load_model(path)`, and `q_network`.
- `train_agent(AgentClass, env, episodes=..., explore_fraction=..., val_env=None, verbose=True, **agent_settings)` → `(agent, history)`; `history` has one value per episode for `train_reward`, `loss`, `epsilon`, `val_return`, `val_excess`, `val_trades`.

Template for one experiment (current reference = A2):

```python
from common import *
from dqn_agent import DoubleDQNAgent, train_agent

REFERENCE = dict(episodes=30, explore_fraction=0.5, lr=1e-4, gamma=0.9, batch_size=64,
                 target_update_freq=250, replay_buffer_size=50000, hidden_size=64)
results = {}

def run_experiment(name, change, splits, positions=POSITIONS, reward_function=None, **overrides):
    env_train = make_env(splits["train"], positions=positions, reward_function=reward_function)
    env_val = make_env(splits["validation"], positions=positions, reward_function=reward_function)
    agents, histories = {}, {}
    def make(seed):
        agent, histories[seed] = train_agent(DoubleDQNAgent, env_train, val_env=env_val,
                                             verbose=False, **{**REFERENCE, **overrides})
        agents[seed] = agent
        return agent
    runs, curves = evaluate_seeds(make, env_val)
    log_result(name, change, runs, owner="B")
    results[name] = dict(runs=runs, curves=curves, agents=agents, histories=histories)
    print(f"{name}: excess {runs['excess_return'].mean():+.2%} ± {runs['excess_return'].std():.2%}, "
          f"trades {runs['n_trades'].mean():.0f}, drawdown {runs['max_drawdown'].mean():.1%}")
    return runs
```

The validation metrics do not depend on the reward function (they are computed from the portfolio value), so experiments with different rewards are comparable.

## 7. Step 6: B's experiments (in this order, about 6 minutes each)

Start the notebook by re-running the reference **A2** with this template (name it `B0-reference-A2`), so that B's results are comparable in the same notebook. Then, for each experiment: if it beats the current reference on the mean excess return **without** a clearly worse spread or drawdown, it becomes the new reference for the next experiments. Say so in the notebook.

1. **B1: reward multiplied by 100.** Motivation: rewards around 0.001 and Q-values smaller than one hour of noise (section 5). `reward_function = lambda h: 100 * np.log(h["portfolio_valuation", -1] / h["portfolio_valuation", -2])`. It changes nothing in what is optimal, only the scale of the signal the network learns from.
2. **B2: normalised features.** Motivation: `feature_open/high/low` stay at 1.00 ± 0.004, so they are almost constant inputs. Write `add_normalised_features(df)`: start from `add_base_features(df)`, then for each `feature_*` column subtract the mean and divide by the standard deviation **computed on the training dates only** (`TRAIN_START` to `VAL_START`), to avoid leaking validation or evaluation statistics.
3. **B3: features over longer windows.** Motivation: the state only describes the last hour. Add, then normalise as in B2: returns over 6 h, 24 h and 72 h, 24 h volatility (rolling standard deviation of hourly returns), and optionally RSI over 14 hours. Every rolling window must use only past and present candles (`.rolling(...)` on past data, no `shift(-k)`).
4. **B4: penalty on position changes** (if time allows). Motivation: some seeds change position hundreds of times. Reward = reference reward minus `c * |position_now - position_before|`; try one value of `c` and explain its scale relative to the reward (with B1's ×100 reward, `c` around 0.01–0.05 is a reasonable start). Alternative if quicker: positions without leverage, `[-1, 0, 1]`.
5. **B5: ensemble of the 3 seeds** (no extra training). Motivation: the seeds disagree a lot. Build an agent that averages the Q-values of the 3 trained networks of the current reference and takes the argmax, then evaluate it with `evaluate_over_starts(ensemble, env_val)` and log it (`log_result` with a one-row DataFrame). If it is steadier than the single agents, it is a principled way to build the final agent without picking a seed.

```python
class EnsembleAgent:
    def __init__(self, agents):
        self.agents = agents
    def choose_action_eval(self, state):
        x = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            q = torch.stack([a.q_network(x) for a in self.agents]).mean(dim=0)
        return int(torch.argmax(q).item())
```

After the experiments: one comparison table (all experiments + buy & hold + random), one plot of the validation excess return during training (mean of 3 seeds), and a written conclusion.

## 8. Step 7: final agent and the official CSV

1. Fix the final settings from the validation results only (the latest reference, plus the ensemble if B5 helped). Write them down in the notebook **before** touching the evaluation period.
2. Retrain with those settings on `splits["train_full"]` (train + validation, so the agent also learns from the two most recent months), once per seed, without `val_env`. Save the models in `models/` (not committed).
3. Build the final agent (ensemble of the 3 seeds, or the agent chosen beforehand).
4. Run the instructions' evaluation **once**:

```python
EVAL_DIR.mkdir(exist_ok=True)
env_eval = make_env(splits["evaluation"], positions=FINAL_POSITIONS)   # default reward, as in the instructions
df_results = evaluate_agent(final_agent, env_eval, num_episodes=10, render=True,
                            csv_path=EVAL_DIR / "evaluation_results.csv",
                            renderer_logs_dir=EVAL_DIR / "render_logs")
```

5. Report the result next to buy & hold on the same period, whatever it is, and do not re-run with other settings afterwards.

The CSV (`eval/evaluation_results.csv`) is committed; render logs and models are not.

## 9. What B presents (about 5 minutes)

B's experiments (for each: what we observed, what we changed, the result, why it worked or not), the final agent against buy & hold and the random agent on the evaluation period, and the conclusions and limits (3 seeds, one bearish training year, one month of evaluation). Everyone must be able to answer questions on the whole project: target network, replay buffer, Double DQN, `terminated` vs `truncated`, why averaging over starting positions, why no tuning on the evaluation period.
