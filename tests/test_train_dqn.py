from reinforcement_learning.train_dqn import train_dqn


def test_train_dqn_exists():

    assert callable(
        train_dqn
    )