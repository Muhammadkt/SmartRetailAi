from reinforcement_learning.train_ppo import train_ppo


def test_train_ppo_exists():

    assert callable(
        train_ppo
    )