import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(2, 32), nn.ReLU(),
            nn.Linear(32, 4)
        )

    def forward(self, x):
        return self.fc(x)

class DQNAgent:
    def __init__(self, env):
        self.env = env
        self.model = QNetwork()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion = nn.MSELoss()
        self.memory = deque(maxlen=1000)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.1

    def act(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, 3)
        state_tensor = torch.FloatTensor(state)
        with torch.no_grad():
            q_values = self.model(state_tensor)
        return torch.argmax(q_values).item()

    def remember(self, s, a, r, s_, done):
        self.memory.append((s, a, r, s_, done))

    def learn(self):
        if len(self.memory) < 32:
            return
        batch = random.sample(self.memory, 32)
        for s, a, r, s_, done in batch:
            s_tensor = torch.FloatTensor(s)
            s_next = torch.FloatTensor(s_)
            q_values = self.model(s_tensor)
            q_next = self.model(s_next)
            q_target = q_values.clone().detach()
            q_target[a] = r if done else r + self.gamma * torch.max(q_next)
            loss = self.criterion(q_values[a], q_target[a])
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)
