import torch

from reinforcement_learning.dqn_agent import DQN


def test_dqn_creation():

    model = DQN(
        state_dim=4,
        action_dim=2
    )

    assert model is not None


def test_dqn_forward():

    model = DQN(
        state_dim=4,
        action_dim=2
    )

    x = torch.randn(1, 4)

    y = model(x)

    assert y.shape == (1, 2)


def test_dqn_output_tensor():

    model = DQN(
        state_dim=4,
        action_dim=2
    )

    x = torch.randn(5, 4)

    output = model(x)

    assert isinstance(output, torch.Tensor)

    assert output.shape[0] == 5
    assert output.shape[1] == 2