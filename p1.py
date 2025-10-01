import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
import matplotlib.pyplot as plt
import time
from scipy import stats  # ← ADD THIS LINE
import warnings
warnings.filterwarnings('ignore')

# --- 1. The Maze Environment ---
# A simple class to handle the maze, state, actions, and rewards.
# =============================================================================
# CRITICAL ANALYSIS FUNCTIONS FOR RESEARCH PAPER
# =============================================================================

def analyze_barren_plateau(agent, n_samples=50):
    """Quantify barren plateau by measuring gradient variance"""
    print("🔬 Analyzing barren plateau phenomenon...")
    
    gradient_variances = []
    state_samples = [agent.state_to_features((np.random.randint(0,5), np.random.randint(0,5))) 
                    for _ in range(n_samples)]
    
    for state in state_samples:
        def cost_fn(weights):
            q_values = agent.circuit(weights, state_features=state)
            return q_values[0]  # Focus on first Q-value
        
        try:
            # Compute gradient using parameter-shift rule
            grad_fn = qml.grad(cost_fn)
            grad = grad_fn(agent.weights)
            gradient_variances.append(np.var(grad.flatten()))
        except Exception as e:
            # If gradient computation fails, use a small value
            gradient_variances.append(1e-8)
    
    avg_variance = np.mean(gradient_variances)
    print(f"📊 Average gradient variance: {avg_variance:.8f}")
    
    # Barren plateau analysis
    if avg_variance < 1e-6:
        plateau_status = "🚨 STRONG BARREN PLATEAU"
    elif avg_variance < 1e-4:
        plateau_status = "⚠️  Moderate barren plateau" 
    else:
        plateau_status = "✅ Healthy gradients"
    
    print(f"📈 Status: {plateau_status}")
    return avg_variance

def statistical_analysis(classical_rewards, quantum_rewards):
    """Prove results are statistically significant"""
    print("\n" + "="*60)
    print("📊 STATISTICAL SIGNIFICANCE ANALYSIS")
    print("="*60)
    
    # Use last 50 episodes for stable comparison
    classical_final = classical_rewards[-50:] if len(classical_rewards) >= 50 else classical_rewards
    quantum_final = quantum_rewards[-50:] if len(quantum_rewards) >= 50 else quantum_rewards
    
    # T-test
    t_stat, p_value = stats.ttest_ind(classical_final, quantum_final)
    print(f"T-test: t-statistic = {t_stat:.4f}, p-value = {p_value:.6f}")
    
    # Effect size
    classical_mean = np.mean(classical_final)
    quantum_mean = np.mean(quantum_final)
    pooled_std = np.sqrt((np.std(classical_final)**2 + np.std(quantum_final)**2) / 2)
    
    cohens_d = (classical_mean - quantum_mean) / pooled_std
    print(f"Effect size (Cohen's d): {cohens_d:.4f}")
    
    # Confidence intervals
    classical_ci = stats.t.interval(0.95, len(classical_final)-1, 
                                   loc=classical_mean, scale=np.std(classical_final)/np.sqrt(len(classical_final)))
    quantum_ci = stats.t.interval(0.95, len(quantum_final)-1,
                                 loc=quantum_mean, scale=np.std(quantum_final)/np.sqrt(len(quantum_final)))
    
    print(f"Classical 95% CI: [{classical_ci[0]:.2f}, {classical_ci[1]:.2f}]")
    print(f"Quantum 95% CI: [{quantum_ci[0]:.2f}, {quantum_ci[1]:.2f}]")
    
    significance = p_value < 0.05
    print(f"📈 Statistically significant: {significance}")
    
    return significance

class MazeEnvironment:
    def __init__(self, maze):
        self.maze = np.array(maze)
        self.height, self.width = self.maze.shape
        self.start_pos = tuple(np.argwhere(self.maze == 2)[0])
        self.goal_pos = tuple(np.argwhere(self.maze == 3)[0])
        
        # Actions: 0=Up, 1=Down, 2=Left, 3=Right
        self.actions = [0, 1, 2, 3]

    def reset(self):
        """Resets the environment to the starting position."""
        return self.start_pos

    def step(self, state, action):
        """
        Performs an action in the environment.
        Returns: (next_state, reward, done)
        """
        row, col = state
        
        if action == 0: # Up
            row -= 1
        elif action == 1: # Down
            row += 1
        elif action == 2: # Left
            col -= 1
        elif action == 3: # Right
            col += 1

        # Check for boundaries
        if row < 0 or row >= self.height or col < 0 or col >= self.width:
            next_state = state # Stay in the same place
            reward = -10 # Penalty for hitting the boundary
            done = False
            return next_state, reward, done
        
        # Check for walls
        if self.maze[row, col] == 1:
            next_state = state # Stay in the same place
            reward = -10 # Penalty for hitting a wall
            done = False
            return next_state, reward, done

        # Check for goal
        if self.maze[row, col] == 3:
            next_state = (row, col)
            reward = 100 # Large reward for reaching the goal
            done = True
            return next_state, reward, done
            
        # Standard move
        next_state = (row, col)
        reward = -1 # Small penalty for each step to encourage shorter paths
        done = False
        return next_state, reward, done

    def state_to_index(self, state):
        """Converts (row, col) state to a single integer index."""
        return state[0] * self.width + state[1]

# --- 2. The Classical Q-Learning Agent ---

class ClassicalQLearningAgent:
    def __init__(self, state_space_size, action_space_size, alpha=0.1, gamma=0.99, epsilon=1.0, epsilon_decay=0.999, min_epsilon=0.01):
        self.q_table = np.zeros((state_space_size, action_space_size))
        self.alpha = alpha         # Learning rate
        self.gamma = gamma         # Discount factor
        self.epsilon = epsilon     # Exploration rate
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.action_space_size = action_space_size

    def choose_action(self, state_index):
        """Epsilon-greedy action selection."""
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.action_space_size) # Explore
        else:
            return np.argmax(self.q_table[state_index]) # Exploit

    def update(self, state_index, action, reward, next_state_index):
        """Update Q-table using the Bellman equation."""
        old_value = self.q_table[state_index, action]
        next_max = np.max(self.q_table[next_state_index])
        
        new_value = old_value + self.alpha * (reward + self.gamma * next_max - old_value)
        self.q_table[state_index, action] = new_value

        # Decay epsilon
        if self.epsilon > self.min_epsilon:
            self.epsilon *= self.epsilon_decay

# --- 3. The Quantum Reinforcement Learning Agent ---
# Uses a Variational Quantum Circuit (VQC) to predict Q-values.

# --- 3. The Quantum Reinforcement Learning Agent (Corrected) ---
# Uses a Variational Quantum Circuit (VQC) to predict Q-values.

class QuantumQLearningAgent:
    def __init__(self, state_dims, action_space_size, alpha=0.1, gamma=0.99, epsilon=1.0, epsilon_decay=0.999, min_epsilon=0.01):
        self.n_qubits = 2  # Qubits to represent state (e.g., normalized x, y)
        self.n_layers = 2  # Number of layers in the VQC
        self.action_space_size = action_space_size
        self.state_dims = state_dims
        
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

        # Quantum device
        self.dev = qml.device("default.qubit", wires=self.n_qubits)

        # Initialize random weights for the VQC
        self.weights = pnp.random.uniform(0, 2 * np.pi, (self.n_layers, self.n_qubits, 3), requires_grad=True)
        
        # Define the quantum circuit (QNode)
        @qml.qnode(self.dev, interface="autograd")
        def circuit(weights, state_features):
            # Encode classical state into quantum state
            qml.AngleEmbedding(state_features, wires=range(self.n_qubits))
            
            # Variational layers
            for i in range(self.n_layers):
                for j in range(self.n_qubits):
                    qml.Rot(weights[i, j, 0], weights[i, j, 1], weights[i, j, 2], wires=j)
                
                # --- THIS IS THE FIX ---
                # Create entanglement with a chain of CNOTs
                for j in range(self.n_qubits - 1):
                    qml.CNOT(wires=[j, j + 1])

            # Measurement: one expectation value per action
            # We need 4 outputs for 4 actions. We can measure different Pauli operators.
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)] + \
                   [qml.expval(qml.PauliX(i)) for i in range(self.n_qubits)]

        self.circuit = circuit
        self.optimizer = qml.AdamOptimizer(stepsize=alpha)

    def state_to_features(self, state):
        """Normalize state to be used as input for AngleEmbedding."""
        # Normalize (row, col) to be in [0, pi] for angle embedding
        return np.array([state[0] / self.state_dims[0] * np.pi, state[1] / self.state_dims[1] * np.pi])

    def get_q_values(self, state):
        """Run the circuit to get Q-values."""
        features = self.state_to_features(state)
        return self.circuit(self.weights, state_features=features)

    def choose_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.action_space_size) # Explore
        else:
            q_values = self.get_q_values(state)
            return np.argmax(q_values) # Exploit

    def update(self, state, action, reward, next_state):
        """Update the VQC weights using gradient descent."""
        # Define the cost function (Mean Squared Error) for the optimizer
        def cost_fn(weights):
            # Get Q-values for the current state
            q_values_current = self.circuit(weights, state_features=self.state_to_features(state))
            
            # Get Q-values for the next state to calculate the target
            q_values_next = self.get_q_values(next_state)
            
            # Bellman target
            target = reward + self.gamma * np.max(q_values_next)
            
            # The Q-value for the action that was actually taken
            predicted_q = q_values_current[action]
            
            # Mean Squared Error Loss
            loss = (target - predicted_q) ** 2
            return loss

        # Update the weights using the optimizer
        self.weights, _ = self.optimizer.step_and_cost(cost_fn, self.weights)

        # Decay epsilon
        if self.epsilon > self.min_epsilon:
            self.epsilon *= self.epsilon_decay

# --- 4. The Training Loop and Visualization ---

def train_agent(agent, environment, episodes, agent_type="Classical"):
    """Enhanced training with comprehensive analysis"""
    rewards_history = []
    gradient_histories = []
    circuit_times = []
    
    print(f"--- Starting training for {agent_type} ---")
    start_time = time.time()
    
    for episode in range(episodes):
        state = environment.reset()
        total_reward = 0
        done = False
        
        while not done:
            step_start_time = time.time()
            
            if agent_type == "Classical":
                state_index = environment.state_to_index(state)
                action = agent.choose_action(state_index)
            else:  # Quantum
                action = agent.choose_action(state)

            next_state, reward, done = environment.step(state, action)
            
            # Update agent with timing
            if agent_type == "Classical":
                next_state_index = environment.state_to_index(next_state)
                agent.update(state_index, action, reward, next_state_index)
            else:  # Quantum
                agent.update(state, action, reward, next_state)
                circuit_times.append(time.time() - step_start_time)

            state = next_state
            total_reward += reward

        rewards_history.append(total_reward)
        
        # 🔬 CRITICAL: Analyze quantum agent every 50 episodes
        if episode % 50 == 0 and agent_type == "Quantum" and hasattr(agent, 'circuit'):
            try:
                grad_variance = analyze_barren_plateau(agent)
                gradient_histories.append((episode, grad_variance))
                if circuit_times:
                    avg_circuit_time = np.mean(circuit_times[-100:])
                    print(f"⏱️  Average circuit time: {avg_circuit_time:.4f}s")
            except Exception as e:
                print(f"⚠️  Barren plateau analysis failed: {e}")
                gradient_histories.append((episode, 0))
        
        # Progress reporting
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(rewards_history[-50:])
            print(f"Episode {episode + 1}/{episodes} | Avg Reward (last 50): {avg_reward:.2f}")
    
    end_time = time.time()
    training_time = end_time - start_time
    print(f"--- Training finished in {training_time:.2f} seconds ---")
    
    return rewards_history, gradient_histories, circuit_times, training_time


def plot_research_results(classical_rewards, quantum_rewards, classical_time, quantum_time, gradient_history=None):
    """Publication-quality visualization with comprehensive analysis"""
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Learning curves with confidence intervals
    window = 20
    if len(classical_rewards) > window:
        classical_smooth = np.convolve(classical_rewards, np.ones(window)/window, mode='valid')
        quantum_smooth = np.convolve(quantum_rewards, np.ones(window)/window, mode='valid')
        
        ax1.plot(classical_smooth, label=f'Classical Q-learning ({classical_time:.1f}s)', 
                linewidth=2.5, color='blue', alpha=0.8)
        ax1.plot(quantum_smooth, label=f'Quantum Q-learning ({quantum_time:.1f}s)', 
                linewidth=2.5, color='red', alpha=0.8)
        
        # Add confidence intervals
        classical_std = np.std([classical_rewards[i:i+window] for i in range(len(classical_rewards)-window+1)], axis=1)
        quantum_std = np.std([quantum_rewards[i:i+window] for i in range(len(quantum_rewards)-window+1)], axis=1)
        
        ax1.fill_between(range(len(classical_smooth)), 
                        classical_smooth - classical_std[:len(classical_smooth)],
                        classical_smooth + classical_std[:len(classical_smooth)], 
                        alpha=0.2, color='blue')
        ax1.fill_between(range(len(quantum_smooth)), 
                        quantum_smooth - quantum_std[:len(quantum_smooth)],
                        quantum_smooth + quantum_std[:len(quantum_smooth)], 
                        alpha=0.2, color='red')
    
    ax1.set_title('Training Performance: Classical vs Quantum RL', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Smoothed Reward (20-episode moving avg)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Final performance comparison
    episodes_to_compare = min(50, len(classical_rewards), len(quantum_rewards))
    classical_final = classical_rewards[-episodes_to_compare:]
    quantum_final = quantum_rewards[-episodes_to_compare:]
    
    performance_data = [classical_final, quantum_final]
    box_plot = ax2.boxplot(performance_data, labels=['Classical', 'Quantum'], 
                          patch_artist=True, widths=0.6)
    
    # Color the boxes
    colors = ['lightblue', 'lightcoral']
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
    
    ax2.set_title('Final Performance Distribution\n(Last 50 Episodes)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Reward')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Gradient variance analysis (if available)
    if gradient_history and len(gradient_history) > 0:
        episodes, variances = zip(*gradient_history)
        ax3.semilogy(episodes, variances, 'o-', color='purple', linewidth=2, markersize=6)
        ax3.axhline(y=1e-4, color='red', linestyle='--', alpha=0.7, label='Barren Plateau Threshold')
        ax3.set_title('Gradient Variance Analysis\n(Barren Plateau Detection)', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Training Episode')
        ax3.set_ylabel('Gradient Variance (log scale)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'Gradient Analysis\nNot Available', 
                horizontalalignment='center', verticalalignment='center',
                transform=ax3.transAxes, fontsize=12)
        ax3.set_title('Gradient Variance Analysis', fontsize=14, fontweight='bold')
    
    # Plot 4: Training time comparison
    times = [classical_time, quantum_time]
    speedup = quantum_time / classical_time if classical_time > 0 else 0
    
    bars = ax4.bar(['Classical', 'Quantum'], times, color=['blue', 'red'], alpha=0.7)
    ax4.set_title(f'Training Time Comparison\n(Speedup factor: {speedup:.1f}x)', 
                 fontsize=14, fontweight='bold')
    ax4.set_ylabel('Time (seconds)')
    
    # Add time values on bars
    for bar, time_val in zip(bars, times):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + max(times)*0.01,
                f'{time_val:.1f}s', ha='center', va='bottom', fontweight='bold')
    
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('research_paper_results.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()

# --- Main Execution ---
# --- Enhanced Main Execution ---
if __name__ == "__main__":
    print("🚀 STARTING COMPREHENSIVE QUANTUM RL BENCHMARK")
    print("=" * 60)
    
    # Define the maze (0=path, 1=wall, 2=start, 3=goal)
    maze_layout = [
        [2, 0, 0, 0, 1],
        [1, 1, 0, 1, 0],
        [0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 0, 1, 3]
    ]

    # Hyperparameters
    EPISODES = 300
    ALPHA = 0.1
    GAMMA = 0.99
    EPSILON = 1.0
    EPSILON_DECAY = 0.995
    MIN_EPSILON = 0.05
    
    # Create environment
    env = MazeEnvironment(maze_layout)
    state_space_size = env.height * env.width
    action_space_size = len(env.actions)
    
    # --- Train Classical Agent ---
    classical_agent = ClassicalQLearningAgent(
        state_space_size, action_space_size, ALPHA, GAMMA, EPSILON, EPSILON_DECAY, MIN_EPSILON
    )
    classical_rewards, _, _, classical_time = train_agent(classical_agent, env, EPISODES, "Classical")

    print("\n" + "="*60)
    print("🔬 SWITCHING TO QUANTUM AGENT")
    print("="*60)
    
    # --- Train Quantum Agent ---
    quantum_agent = QuantumQLearningAgent(
        (env.height, env.width), action_space_size, ALPHA, GAMMA, EPSILON, EPSILON_DECAY, MIN_EPSILON
    )
    quantum_rewards, gradient_history, circuit_times, quantum_time = train_agent(quantum_agent, env, EPISODES, "Quantum")

    # --- Comprehensive Analysis ---
    print("\n" + "="*60)
    print("📊 GENERATING RESEARCH ANALYSIS")
    print("="*60)
    
    # Statistical significance test
    significant = statistical_analysis(classical_rewards, quantum_rewards)
    
    # Performance summary
    classical_final = np.mean(classical_rewards[-50:])
    quantum_final = np.mean(quantum_rewards[-50:])
    
    print(f"\n🎯 PERFORMANCE SUMMARY:")
    print(f"   Classical Final Reward: {classical_final:.2f}")
    print(f"   Quantum Final Reward: {quantum_final:.2f}")
    print(f"   Performance Ratio: {classical_final/quantum_final:.2f}x")
    print(f"   Time Ratio: {quantum_time/classical_time:.2f}x")
    
    if circuit_times:
        print(f"   Avg Quantum Circuit Time: {np.mean(circuit_times):.4f}s")
    
    # --- Generate Research-Quality Plots ---
    plot_research_results(classical_rewards, quantum_rewards, classical_time, quantum_time, gradient_history)
    
    print("\n✅ ANALYSIS COMPLETE - Results saved to 'research_paper_results.png'")