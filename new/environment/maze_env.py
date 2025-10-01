import numpy as np

class MazeEnv:
    def __init__(self, canvas, maze, start, goal):
        self.canvas = canvas
        self.maze = maze
        self.start = start
        self.goal = goal
        self.reset()

    def reset(self):
        self.pos = self.start
        return self._get_state()

    def _get_state(self):
        return np.array(self.pos, dtype=np.float32) / np.array([len(self.maze), len(self.maze[0])])

    def step(self, action):
        r, c = self.pos
        if action == 0: r -= 1  # up
        elif action == 1: r += 1  # down
        elif action == 2: c -= 1  # left
        elif action == 3: c += 1  # right
        
        if 0 <= r < len(self.maze) and 0 <= c < len(self.maze[0]) and self.maze[r][c] == 0:
            self.pos = (r, c)

        done = self.pos == self.goal
        reward = 1.0 if done else -0.01
        return self._get_state(), reward, done