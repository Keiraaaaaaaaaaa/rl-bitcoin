"""DQN and Double DQN agents, taken from the TD3 solution and adapted to trading.

Every difference with TD3 is marked "CHANGE vs TD3", so we can explain each one.
Owner: A. B imports `DoubleDQNAgent` and `train_agent` for the final agent.
"""

import random
from collections import deque
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from common import evaluate_over_starts


class DQNetwork(nn.Module):
    """Q-network from TD3: state -> one Q-value per action (2 hidden layers)."""

    def __init__(self, state_size, n_actions, hidden_size=64):
        super().__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, n_actions)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class DQNAgent:
    """DQN with a target network and experience replay (TD3, session 2)."""

    def __init__(self, state_size, n_actions, lr=0.0001, gamma=0.99, epsilon=1.0, epsilon_decay=0.99,
                 epsilon_min=0.01, batch_size=64, target_update_freq=250, replay_buffer_size=50000,
                 hidden_size=64):
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.state_size = state_size
        self.n_actions = n_actions

        # CHANGE vs TD3: always CPU. The network is tiny, so a GPU would not be faster.
        self.device = torch.device("cpu")

        self.q_network = DQNetwork(state_size, n_actions, hidden_size).to(self.device)
        self.target_q_network = deepcopy(self.q_network).to(self.device).eval()
        self.step_count = 0
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.lr)
        self.criterion = nn.MSELoss()
        self.replay_buffer = deque(maxlen=replay_buffer_size)

    def choose_action(self, state):
        """Epsilon-greedy action, used during training."""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return self.choose_action_eval(state)

    def choose_action_eval(self, state):
        """Greedy action (no exploration), required by the instructions' `evaluate_agent`.

        CHANGE vs TD3: this method replaces the greedy part of TD3's test_agent.
        """
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        return torch.argmax(q_values).item()

    def store_experience(self, state, action, reward, next_state, done):
        self.replay_buffer.append((state, action, reward, next_state, done))

    def sample_experiences(self):
        """Random mini-batch from the replay buffer.

        CHANGE vs TD3: TD3 copied the whole buffer into a list at every step
        (random.sample(list(buffer), ...)). We have ~7,300 steps per episode instead of
        a few hundred, so we pick random indices instead: same result, much faster.
        """
        indices = np.random.randint(len(self.replay_buffer), size=self.batch_size)
        batch = [self.replay_buffer[i] for i in indices]
        states, actions, rewards, next_states, dones = zip(*batch)
        return np.array(states), np.array(actions), np.array(rewards), np.array(next_states), np.array(dones)

    def _tensors(self):
        states, actions, rewards, next_states, dones = self.sample_experiences()
        return (torch.tensor(states, dtype=torch.float32, device=self.device),
                torch.tensor(actions, dtype=torch.long, device=self.device),
                torch.tensor(rewards, dtype=torch.float32, device=self.device),
                torch.tensor(next_states, dtype=torch.float32, device=self.device),
                torch.tensor(dones, dtype=torch.float32, device=self.device))

    def target_values(self, reward_tensor, next_state_tensor, done_tensor):
        """DQN target: r + gamma * max_a' Q_target(s', a'). The target network both picks and rates a'."""
        with torch.no_grad():
            max_next_q = self.target_q_network(next_state_tensor).max(dim=1).values
            return reward_tensor + (1.0 - done_tensor) * self.gamma * max_next_q

    def train_step(self):
        """One update from the replay buffer (same steps as TD3's train_step)."""
        if len(self.replay_buffer) < self.batch_size:
            return None
        state_tensor, action_tensor, reward_tensor, next_state_tensor, done_tensor = self._tensors()

        current_q = self.q_network(state_tensor).gather(1, action_tensor.unsqueeze(1)).squeeze(-1)
        target_q = self.target_values(reward_tensor, next_state_tensor, done_tensor)

        loss = self.criterion(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Copy the online network into the target network every `target_update_freq` updates
        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.target_q_network.load_state_dict(self.q_network.state_dict())
        return loss.item()

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save_model(self, filepath):
        torch.save({"model_state_dict": self.q_network.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "epsilon": self.epsilon}, filepath)

    def load_model(self, filepath):
        checkpoint = torch.load(filepath)
        self.q_network.load_state_dict(checkpoint["model_state_dict"])
        self.target_q_network.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.epsilon = checkpoint["epsilon"]


class DoubleDQNAgent(DQNAgent):
    """Double DQN (TD3): only the target changes.

    DQN overestimates Q-values: taking the max over noisy estimates favours the ones
    with positive noise. Double DQN separates the two jobs:
    (A) the ONLINE network picks the best next action,
    (B) the TARGET network rates that action.
    """

    def target_values(self, reward_tensor, next_state_tensor, done_tensor):
        with torch.no_grad():
            next_actions = torch.argmax(self.q_network(next_state_tensor), dim=1, keepdim=True)          # (A)
            next_q_target = self.target_q_network(next_state_tensor).gather(1, next_actions).squeeze(-1)  # (B)
            return reward_tensor + (1.0 - done_tensor) * self.gamma * next_q_target


def train_agent(AgentClass, env, episodes=20, explore_fraction=0.5, val_env=None, verbose=True, **agent_kwargs):
    """Train an agent on `env` (same loop as TD3's train_agent).

    CHANGE vs TD3 (exploration): TD3 lowered epsilon once per episode, over 1,000 short
    CartPole episodes. Here one episode is a whole period (~7,300 hours) and we only
    run a few, so epsilon decreases at every step instead: from 1 to `epsilon_min`
    over the first `explore_fraction` of all training steps, then stays there.

    CHANGE vs TD3 (monitoring): if `val_env` is given, the greedy agent is run on the
    validation period after each episode. It shows whether the agent improves on
    data it does not train on, or only learns the training period by heart.

    Returns (agent, history dict with one value per episode).
    """
    state_size = env.observation_space.shape[0]
    n_actions = env.action_space.n
    agent = AgentClass(state_size=state_size, n_actions=n_actions, **agent_kwargs)

    steps_per_episode = len(env.unwrapped.df) - 1
    decay_steps = max(1, int(explore_fraction * episodes * steps_per_episode))
    agent.epsilon_decay = (agent.epsilon_min / agent.epsilon) ** (1 / decay_steps)

    history = {"train_reward": [], "loss": [], "epsilon": [], "val_return": [], "val_excess": [], "val_trades": []}
    for episode in range(episodes):
        state, _ = env.reset()
        total_reward, losses = 0.0, []
        terminated = truncated = False
        while not (terminated or truncated):
            action = agent.choose_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            # Only a real end (bankruptcy) stops bootstrapping; the end of the data is a time limit.
            agent.store_experience(state, action, reward, next_state, done=terminated)
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)
            agent.decay_epsilon()
            state = next_state
            total_reward += reward

        history["train_reward"].append(total_reward)
        history["loss"].append(float(np.mean(losses)) if losses else 0.0)
        history["epsilon"].append(agent.epsilon)
        if val_env is not None:
            metrics, _ = evaluate_over_starts(agent, val_env)
            history["val_return"].append(metrics["portfolio_return"])
            history["val_excess"].append(metrics["excess_return"])
            history["val_trades"].append(metrics["n_trades"])
        if verbose:
            line = (f"episode {episode + 1:>2}/{episodes}  train reward {total_reward:+.3f}  "
                    f"loss {history['loss'][-1]:.2e}  epsilon {agent.epsilon:.3f}")
            if val_env is not None:
                line += f"  | validation return {history['val_return'][-1]:+.2%}, trades {history['val_trades'][-1]}"
            print(line)
    return agent, history
