"""from inventory_env import InventoryEnv
from q_learning_agent import QLearningAgent
import numpy as np

env = InventoryEnv()
agent = QLearningAgent(state_size=500, action_size=51)

for episode in range(500):
    state = int(sum(env.reset()))
    total_reward = 0

    while True:
        action = agent.choose_action(state)
        next_state, reward, done, _ = env.step(action)
        next_state = int(sum(next_state))

        agent.learn(state, action, reward, next_state)

        state = next_state
        total_reward += reward

        if done:
            break

    agent.epsilon *= agent.epsilon_decay
    print(f"Episode {episode}, Reward: {total_reward}")"""
from reinforcement_learning.inventory_env import InventoryEnv
from reinforcement_learning.q_learning_agent import QLearningAgent


def train_q_learning(
    episodes=500
):

    env = InventoryEnv()

    agent = QLearningAgent(
        state_size=500,
        action_size=51
    )

    for episode in range(episodes):

        state = int(sum(env.reset()))

        total_reward = 0

        while True:

            action = agent.choose_action(
                state
            )

            next_state, reward, done, _ = env.step(
                action
            )

            next_state = int(
                sum(next_state)
            )

            agent.learn(
                state,
                action,
                reward,
                next_state
            )

            state = next_state

            total_reward += reward

            if done:
                break

        agent.epsilon *= (
            agent.epsilon_decay
        )

    return agent


if __name__ == "__main__":
    train_q_learning()