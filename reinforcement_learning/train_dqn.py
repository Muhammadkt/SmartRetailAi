"""import torch
import torch.optim as optim
from inventory_env import InventoryEnv
from dqn_agent import DQN
import numpy as np

env = InventoryEnv()
model = DQN(state_dim=3, action_dim=51)
optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_fn = torch.nn.MSELoss()

for episode in range(300):
    state = torch.tensor(env.reset(), dtype=torch.float32)
    total_reward = 0

    while True:
        q_values = model(state)
        action = torch.argmax(q_values).item()

        next_state, reward, done, _ = env.step(action)
        next_state = torch.tensor(next_state, dtype=torch.float32)

        target = reward + 0.95 * torch.max(model(next_state))
        loss = loss_fn(q_values[action], target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        state = next_state
        total_reward += reward

        if done:
            break

    print(f"DQN Episode {episode}, Reward: {total_reward}")"""""

import torch
import torch.optim as optim
from reinforcement_learning.inventory_env import InventoryEnv
from reinforcement_learning.dqn_agent import DQN


def train_dqn(episodes=300):

    env = InventoryEnv()

    model = DQN(
        state_dim=3,
        action_dim=51
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    loss_fn = torch.nn.MSELoss()

    for episode in range(episodes):

        state = torch.tensor(
            env.reset(),
            dtype=torch.float32
        )

        total_reward = 0

        while True:

            q_values = model(state)

            action = torch.argmax(
                q_values
            ).item()

            next_state, reward, done, _ = env.step(action)

            next_state = torch.tensor(
                next_state,
                dtype=torch.float32
            )

            target = reward + 0.95 * torch.max(
                model(next_state)
            )

            loss = loss_fn(
                q_values[action],
                target
            )

            optimizer.zero_grad()
            loss.backward()

            total_reward += reward

            if done:
                break

        print(
            f"DQN Episode {episode}, Reward: {total_reward}"
        )

    return model


if __name__ == "__main__":
    train_dqn()
