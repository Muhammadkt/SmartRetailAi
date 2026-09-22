"""from reinforcement_learning.q_learning_agent import QLearningAgent

def test_q_agent():
    agent = QLearningAgent()

    assert agent is not None"""
import numpy as np

from reinforcement_learning.q_learning_agent import QLearningAgent


def test_q_agent_creation():

    agent = QLearningAgent(
        state_size=10,
        action_size=4
    )

    assert agent.q_table.shape == (10, 4)
    assert agent.lr == 0.1
    assert agent.gamma == 0.95


def test_choose_action():

    agent = QLearningAgent(
        state_size=5,
        action_size=3
    )

    action = agent.choose_action(0)

    assert action in [0, 1, 2]


def test_learning_updates_qtable():

    agent = QLearningAgent(
        state_size=5,
        action_size=3
    )

    old_value = agent.q_table[0, 1]

    agent.learn(
        state=0,
        action=1,
        reward=10,
        next_state=1
    )

    new_value = agent.q_table[0, 1]

    assert new_value != old_value
    assert new_value > old_value