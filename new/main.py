import tkinter as tk
from environment.maze_env import MazeEnv
from agents.dqn_agent import DQNAgent
from agents.qrl_agent import QRLAgent
import torch
import pennylane as qml

# Constants
EPISODES = 10

# Initialize Tkinter window
root = tk.Tk()
root.title("Maze RL and QRL")
canvas = tk.Canvas(root, width=600, height=300)
canvas.pack()

# Maze setup
maze_layout = [
    [1,1,1,1,1,1,1,1,1,1,1,1,1],
    [1,0,1,0,0,0,0,0,1,0,0,0,1], 
    [1,0,1,0,1,1,1,0,1,0,1,0,1],
    [1,0,0,0,1,0,0,0,0,0,1,0,1],
    [1,0,1,1,1,0,1,1,1,1,1,0,1],
    [1,0,0,0,0,0,0,0,0,0,0,0,1],
    [1,1,1,1,1,1,1,1,1,1,1,0,1], 
    [1,1,1,1,1,1,1,1,1,1,1,1,1]
]
start = (5, 11)
end = (1, 1)

env = MazeEnv(canvas, maze_layout, start, end)

dqn_agent = DQNAgent(env)
qrl_agent = QRLAgent(env)

for episode in range(EPISODES):
    state = env.reset()
    done = False
    total_reward = 0

    while not done:
        action = dqn_agent.act(state)  # Replace with qrl_agent.act(state) for QRL
        next_state, reward, done = env.step(action)
        dqn_agent.remember(state, action, reward, next_state, done)
        dqn_agent.learn()
        state = next_state
        total_reward += reward

    print(f"Episode {episode + 1}: Reward = {total_reward}")

    

root.mainloop()
