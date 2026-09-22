from reinforcement_learning.inventory_env import InventoryEnv

def test_environment_reset():

    env = InventoryEnv()

    state = env.reset()

    assert state is not None


def test_environment_step():

    env = InventoryEnv()

    state = env.reset()

    next_state, reward, done, info = env.step(1)

    assert reward is not None