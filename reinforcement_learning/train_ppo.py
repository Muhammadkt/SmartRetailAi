"""import sys
import os
# Add parent directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO
from reinforcement_learning.inventory_env import InventoryEnv

env = InventoryEnv()

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=3e-4,
    gamma=0.99
)

model.learn(total_timesteps=50_000)

model.save("reinforcement_learning/ppo_inventory")
print("PPO model trained & saved")"""
from stable_baselines3 import PPO
from reinforcement_learning.inventory_env import InventoryEnv


def train_ppo():

    env = InventoryEnv()

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4
    )

    model.learn(
        total_timesteps=50_000
    )

    model.save(
        "reinforcement_learning/ppo_inventory"
    )

    return model


if __name__ == "__main__":
    train_ppo()
