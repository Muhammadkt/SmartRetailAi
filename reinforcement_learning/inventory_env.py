import gym
import numpy as np
from gym import spaces

class InventoryEnv(gym.Env):
    def __init__(self):
        super().__init__()

        self.max_stock = 200
        self.max_order = 50
        self.holding_cost = 1
        self.stockout_penalty = 10
        self.price = 20

        self.action_space = spaces.Discrete(self.max_order + 1)
        self.observation_space = spaces.Box(
            low=0, high=500, shape=(3,), dtype=np.float32
        )

        self.reset()

    def reset(self):
        self.stock = 100
        self.day = 0
        self.done = False
        self.demand = np.random.randint(10, 40)
        return self._get_state()

    def _get_state(self):
        return np.array([self.stock, self.demand, self.day])

    def step(self, action):
        self.stock += action

        sales = min(self.stock, self.demand)
        self.stock -= sales

        profit = sales * self.price
        cost = self.stock * self.holding_cost
        penalty = (self.demand - sales) * self.stockout_penalty

        reward = profit - cost - penalty

        self.day += 1
        self.demand = np.random.randint(10, 40)

        if self.day >= 30:
            self.done = True

        return self._get_state(), reward, self.done, {}