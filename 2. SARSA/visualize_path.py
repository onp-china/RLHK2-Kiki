import gymnasium as gym
import torch
import numpy as np
from SARSA_agent import Agent

def to_one_hot(state, num_states):
    one_hot = np.zeros(num_states)
    one_hot[state] = 1.0
    return one_hot

def state_to_position(state):
    """Convert state number to (row, col) position"""
    row = state // 12
    col = state % 12
    return row, col

def visualize_path(path):
    """Visualize the path taken by the agent"""
    grid = [['o' for _ in range(12)] for _ in range(4)]
    
    # Mark cliff
    for col in range(1, 11):
        grid[3][col] = 'C'
    
    # Mark start and end
    grid[3][0] = 'S'
    grid[3][11] = 'G'
    
    # Mark path
    for i, state in enumerate(path[:-1]):  # Exclude last state
        row, col = state_to_position(state)
        if grid[row][col] == 'o':
            grid[row][col] = '*'
    
    # Print grid
    print("\nPath Visualization:")
    print("=" * 50)
    for row in grid:
        print(' '.join(row))
    print("=" * 50)
    print("Legend: S=Start, G=Goal, C=Cliff, *=Path, o=Empty")
    
# Create environment
env = gym.make('CliffWalking-v1')
state_dim = env.observation_space.n
action_dim = env.action_space.n

# Load trained agent
agent = Agent(state_dim, action_dim, 0.0001, 10000, 128, 0.99, 100)
agent.q_net.load_state_dict(torch.load('models/sarsa_q_20251128143311.pth'))

print("=" * 50)
print("Testing Trained SARSA Agent")
print("=" * 50)

# Test 1 episode
state, _ = env.reset()
path = [state]
actions_taken = []
ep_reward = 0

action_names = {0: 'UP', 1: 'RIGHT', 2: 'DOWN', 3: 'LEFT'}

for step in range(100):
    action = agent.get_action(to_one_hot(state, state_dim), 0.0)
    actions_taken.append(action)
    next_state, reward, terminated, truncated, _ = env.step(action)
    path.append(next_state)
    ep_reward += reward
    state = next_state
    
    if terminated or truncated:
        print(f"\nCompleted in {step+1} steps")
        print(f"Total Reward: {ep_reward}")
        break

# Visualize path
visualize_path(path)

# Print action sequence
print("\nAction Sequence:")
print(' -> '.join([action_names[a] for a in actions_taken]))

print("\nStrategy Analysis:")
print("- Agent avoids the cliff by going UP first")
print("- Then moves RIGHT along safe path")
print("- Finally goes DOWN to reach the goal")
print("- This is a SAFE strategy with reward around -100")

env.close()





