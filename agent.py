import os
import random
from collections import deque

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except ImportError:
    torch = None


BOARD_SIZE = 4
ACTION_SIZE = 4


def valid_action_mask(state):
    """Return a boolean mask for moves that change this encoded 2048 board."""
    board = [list(state[row * BOARD_SIZE:(row + 1) * BOARD_SIZE]) for row in range(BOARD_SIZE)]
    mask = [False] * ACTION_SIZE

    for action in range(ACTION_SIZE):
        candidate = [row[:] for row in board]
        for line_index in range(BOARD_SIZE):
            if action in (0, 1):  # left, right
                coords = [(line_index, col) for col in range(BOARD_SIZE)]
            else:  # up, down
                coords = [(row, line_index) for row in range(BOARD_SIZE)]

            line = [candidate[row][col] for row, col in coords]
            if action in (1, 3):
                line.reverse()

            compact = [value for value in line if value != 0]
            merged = []
            index = 0
            while index < len(compact):
                if index + 1 < len(compact) and compact[index] == compact[index + 1]:
                    # Board states encode tile values as their bit_length; a merge
                    # therefore increments the encoded value by one.
                    merged.append(compact[index] + 1)
                    index += 2
                else:
                    merged.append(compact[index])
                    index += 1
            new_line = merged + [0] * (BOARD_SIZE - len(merged))
            if action in (1, 3):
                new_line.reverse()

            for (row, col), value in zip(coords, new_line):
                candidate[row][col] = value

        mask[action] = candidate != board

    return mask


class ReplayBuffer:
    def __init__(self, capacity=50000):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def push(self, state, next_state, action, reward, done):
        self.buffer.append((state, next_state, action, reward, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, next_states, actions, rewards, dones = zip(*batch)
        return states, next_states, actions, rewards, dones

    def __len__(self):
        return len(self.buffer)


if torch is not None:
    class QNetwork(nn.Module):
        def __init__(self, state_size, action_size):
            super().__init__()
            self.model = nn.Sequential(
                nn.Linear(state_size, 30),
                nn.ReLU(),
                nn.Linear(30, 30),
                nn.ReLU(),
                nn.Linear(30, action_size),
            )

        def forward(self, x):
            return self.model(x)

        def visualization_snapshot(self, state):
            """Return copied weights, biases and live activations for the network viewer."""
            x = torch.tensor([state], dtype=torch.float32, device=next(self.parameters()).device)
            activations = [x[0].detach().cpu().numpy().copy()]
            weights = []
            biases = []
            linear_layers = [layer for layer in self.model if isinstance(layer, nn.Linear)]
            linear_index = 0
            for layer in self.model:
                if isinstance(layer, nn.Linear):
                    weights.append(layer.weight.detach().cpu().numpy().T.copy())
                    biases.append(layer.bias.detach().cpu().numpy().copy())
                    x = layer(x)
                    if linear_index < len(linear_layers) - 1:
                        x = torch.relu(x)
                    activations.append(x[0].detach().cpu().numpy().copy())
                    linear_index += 1
            return {"weights": weights, "biases": biases, "activations": activations}

        def get_positive_weight_snapshot(self):
            values = []
            for layer in self.model:
                if isinstance(layer, nn.Linear):
                    weights = layer.weight.detach().cpu().numpy()
                    positive = np.abs(weights).mean(axis=tuple(range(1, weights.ndim)))
                    values.append(positive[:16].tolist())
            return (values[0], values[1]) if len(values) >= 2 else ([], [])
else:
    class QNetwork:
        def __init__(self, state_size, action_size):
            pass

        def visualization_snapshot(self, state):
            raise RuntimeError("PyTorch is required to visualize the network")

        def get_positive_weight_snapshot(self):
            return ([], [])


class DQNAgent:
    def __init__(self, state_size, action_size, seed=42):
        random.seed(seed)
        np.random.seed(seed)
        self.state_size = state_size
        self.action_size = action_size
        self.epsilon = 1.0
        self.epsilon_min = 0.02
        self.epsilon_decay = 0.995
        self.gamma = 0.99
        self.batch_size = 64
        self.train_steps = 0
        self.episode = 0
        self.replay_buffer = ReplayBuffer()

        if torch is None:
            raise RuntimeError("PyTorch is required. Install dependencies from requirements.txt")

        torch.manual_seed(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network = QNetwork(state_size, action_size).to(self.device)
        self.target_network = QNetwork(state_size, action_size).to(self.device)
        self.target_network.load_state_dict(self.network.state_dict())
        self.optimizer = optim.Adam(self.network.parameters(), lr=1e-3)
        self.loss_fn = nn.MSELoss()

        if os.path.exists("2048_ai.pt"):
            self.load()

    def act(self, state):
        legal_actions = [
            action for action, is_valid in enumerate(valid_action_mask(state))
            if is_valid and action < self.action_size
        ]
        if not legal_actions:
            return 0  # Terminal state; callers normally reset before requesting an action.

        if random.random() < self.epsilon:
            return random.choice(legal_actions)
        state_tensor = torch.tensor([state], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            values = self.network(state_tensor)[0]
            invalid_actions = [action for action in range(self.action_size) if action not in legal_actions]
            if invalid_actions:
                values[invalid_actions] = -torch.inf
        return int(torch.argmax(values).item())

    def remember(self, state, next_state, action, reward, done):
        self.replay_buffer.push(state, next_state, action, reward, done)

    def train(self):
        if len(self.replay_buffer) < self.batch_size:
            return

        states, next_states, actions, rewards, dones = self.replay_buffer.sample(self.batch_size)
        states = torch.tensor(states, dtype=torch.float32, device=self.device)
        next_states = torch.tensor(next_states, dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device)

        predicted = self.network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_values = self.target_network(next_states)
            next_masks = torch.tensor(
                [valid_action_mask(state) for state in next_states.tolist()],
                dtype=torch.bool,
                device=self.device,
            )
            # Exclude impossible moves from the Bellman bootstrap as well as action selection.
            next_values = next_values.masked_fill(~next_masks, -1e9)
            next_values = next_values.max(1)[0]
            target = rewards + self.gamma * next_values * (1 - dones)

        loss = self.loss_fn(predicted, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), 10)
        self.optimizer.step()
        self.train_steps += 1

        if self.train_steps % 200 == 0:
            self.target_network.load_state_dict(self.network.state_dict())
            self.save()

    def finish_episode(self, reward):
        self.episode += 1
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self):
        torch.save({
            "network": self.network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "episode": self.episode,
            "train_steps": self.train_steps,
        }, "2048_ai.pt")

    def load(self):
        try:
            checkpoint = torch.load("2048_ai.pt", map_location=self.device)
            self.network.load_state_dict(checkpoint["network"])
            self.target_network.load_state_dict(checkpoint["target_network"])
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.epsilon = checkpoint.get("epsilon", self.epsilon)
            self.episode = checkpoint.get("episode", 0)
            self.train_steps = checkpoint.get("train_steps", 0)
        except (RuntimeError, KeyError) as error:
            print("Сохранённая модель имеет другую архитектуру. Обучение начато заново.")
