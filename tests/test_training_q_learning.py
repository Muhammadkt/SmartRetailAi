from reinforcement_learning.training_q_learning import (
    train_q_learning
)


def test_train_q_learning_exists():

    assert callable(
        train_q_learning
    )