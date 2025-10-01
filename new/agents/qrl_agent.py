import pennylane as qml
import numpy as np
import random

class QRLAgent:
    def __init__(self, env):
        self.env = env
        self.n_actions = 4
        self.dev = qml.device("default.qubit", wires=2)
        
        # ✅ Use NumPy arrays instead of torch
        self.weights = np.random.randn(self.n_actions, 2, 3)  # shape: (actions, wires, params)
        
        self.memory = []
        self.gamma = 0.95
        self.batch_size = 32
        self.opt = qml.GradientDescentOptimizer(0.01)

    def circuit(self, x, w):
        for i in range(len(x)):
            qml.RX(x[i], wires=i)
            qml.RY(w[i][0], wires=i)
            qml.RZ(w[i][1], wires=i)
        return [qml.expval(qml.PauliZ(i)) for i in range(len(x))]

    def act(self, state):
        x = np.array(state) * np.pi
        scores = []
        for w in self.weights:
            qnode = qml.QNode(self.circuit, self.dev)
            scores.append(sum(qnode(x, w)))
        return int(np.argmax(scores))

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def replay(self):
        if len(self.memory) < self.batch_size:
            return

        minibatch = random.sample(self.memory, self.batch_size)

        for state, action, reward, next_state, done in minibatch:
            x = np.array(state) * np.pi
            y = reward
            if not done:
                next_x = np.array(next_state) * np.pi
                next_scores = [sum(qml.QNode(self.circuit, self.dev)(next_x, w)) for w in self.weights]
                y += self.gamma * np.max(next_scores)

            def cost_fn(w):
                return (sum(qml.QNode(self.circuit, self.dev)(x, w)) - y) ** 2

            self.weights[action] = self.opt.step(cost_fn, self.weights[action])