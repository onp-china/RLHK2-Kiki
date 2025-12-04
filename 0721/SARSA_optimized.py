import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import os
import time
import argparse
import matplotlib.pyplot as plt
from collections import deque

class Q_net(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Q_net, self).__init__()
        self.f1 = nn.Linear(input_dim, 128)
        self.f2 = nn.Linear(128, 128)
        self.f3 = nn.Linear(128, output_dim)

    def forward(self, x):
        x = torch.relu(self.f1(x))
        x = torch.relu(self.f2(x))
        return self.f3(x)

class Agent:
    def __init__(self, state_dim, action_dim, lr, buffer_size, batch_size, gamma, update_interval):
        self.q_net = Q_net(state_dim, action_dim)
        self.target_q_net = Q_net(state_dim, action_dim)
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.q_net_optimizer = optim.AdamW(self.q_net.parameters(), lr=lr, amsgrad=True)

        self.batch_size = batch_size
        self.gamma = gamma
        self.update_interval = update_interval
        self.update_count = 0
        self.action_dim = action_dim

    def get_action(self, state, epsilon):
        random_sample = random.random()
        if random_sample <= epsilon:
            return random.randint(0, self.action_dim - 1)
        else:
            with torch.no_grad():
                return self.q_net(torch.FloatTensor(state)).max(0).indices.item()

    def update_step(self, state, action, reward, next_state, next_action, done):
        s = torch.FloatTensor(state).unsqueeze(0)
        ns = torch.FloatTensor(next_state).unsqueeze(0)
        a = torch.tensor([[action]])
        na = torch.tensor([[next_action]])
        r = torch.FloatTensor([[reward]])
        d = torch.FloatTensor([[1.0 if done else 0.0]])

        q = self.q_net(s).gather(1, a)
        with torch.no_grad():
            next_q = self.target_q_net(ns).gather(1, na)
            target_q = r + (1 - d) * self.gamma * next_q

        loss = nn.MSELoss()(q, target_q)
        self.q_net_optimizer.zero_grad()
        loss.backward()
        self.q_net_optimizer.step()

        self.update_count += 1
        if self.update_count % self.update_interval == 0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())

def compute_stats(data, window_size=30):
    """Calculate moving average and standard deviation using sliding window"""
    moving_avg, moving_std = [], []
    for i in range(len(data)):
        start_idx = max(0, i - window_size + 1)
        window_data = data[start_idx:i + 1]
        moving_avg.append(np.mean(window_data))
        moving_std.append(np.std(window_data))
    return np.array(moving_avg), np.array(moving_std)

def plot_reward(reward_list, window_size=30, env_name=None):
    """Plot reward curve with moving average and standard deviation"""
    current_path = os.path.dirname(os.path.realpath(__file__))
    plot_path = os.path.join(current_path, 'reward_plot')
    os.makedirs(plot_path, exist_ok=True)
    
    moving_avg, moving_std = compute_stats(reward_list, window_size)
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(moving_avg)), moving_avg, color='b', label='Moving Average')
    plt.fill_between(range(len(moving_avg)), 
                     moving_avg - moving_std, 
                     moving_avg + moving_std,
                     color='b', alpha=0.2, label='Standard Deviation')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title(f'SARSA Training Rewards - {env_name}' if env_name else 'SARSA Training Rewards')
    plt.legend()
    plt.grid(True)
    
    timestamp = time.strftime("%Y%m%d%H%M%S")
    plot_filename = os.path.join(plot_path, f'sarsa_rewards_{timestamp}.png')
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"Reward curve saved to: {plot_filename}")
    
    data_filename = os.path.join(plot_path, f'sarsa_reward_data_{timestamp}.txt')
    with open(data_filename, 'w') as f:
        f.write("Episode,Reward,MovingAverage,StdDev\n")
        for i, (reward, avg, std) in enumerate(zip(reward_list, moving_avg, moving_std)):
            f.write(f"{i+1},{reward},{avg},{std}\n")
    print(f"Reward data saved to: {data_filename}")
    plt.show()

def to_one_hot(state, num_states):
    """Convert discrete state to one-hot vector"""
    one_hot = np.zeros(num_states)
    one_hot[state] = 1.0
    return one_hot

def init_parameters():
    """Initialize parameters with argparse"""
    parser = argparse.ArgumentParser(description="SARSA Hyperparameters")
    parser.add_argument("--env_name", type=str, default="CliffWalking-v1", help="Environment name")
    parser.add_argument("--episode_length", type=int, default=1200, help="Maximum episodes")
    parser.add_argument("--step_length", type=int, default=100, help="Maximum steps per episode")
    parser.add_argument("--epsilon_start", type=float, default=1.0, help="Initial epsilon")
    parser.add_argument("--epsilon_end", type=float, default=0.01, help="Final epsilon")
    parser.add_argument("--lr", type=float, default=0.0005, help="Learning rate")
    parser.add_argument("--buffer_size", type=int, default=10000, help="Replay buffer size (not used in SARSA but kept for compatibility)")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size (not used in online SARSA)")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--interval", type=int, default=10, help="Target network update interval")
    args = parser.parse_args()
    print(args)
    return args

def run(args):
    env = gym.make(args.env_name)
    
    # Check environment type
    if hasattr(env.observation_space, 'n'):  # Discrete
        state_dim = env.observation_space.n
        is_discrete = True
    else:  # Continuous
        state_dim = env.observation_space.shape[0]
        is_discrete = False
    
    action_dim = env.action_space.n
    agent = Agent(state_dim, action_dim, args.lr, args.buffer_size, args.batch_size, args.gamma, args.interval)
    
    reward_list = []
    
    total_steps = 0
    for episode_i in range(args.episode_length):
        try:
            raw_state, info = env.reset()
        except ValueError:
            raw_state = env.reset()
        
        state = to_one_hot(raw_state, state_dim) if is_discrete else raw_state
        episode_reward = 0
        
        # Calculate epsilon for first action of episode
        epsilon = np.interp(x=total_steps, 
                          xp=[0, args.episode_length * args.step_length * 0.7],
                          fp=[args.epsilon_start, args.epsilon_end])
        
        action = agent.get_action(state, epsilon)

        for step_i in range(args.step_length):
            try:
                raw_next_state, reward, terminated, truncated, info_ = env.step(action)
                done = terminated or truncated
            except ValueError:
                raw_next_state, reward, done, info_ = env.step(action)
            
            total_steps += 1
            
            # Update epsilon for each step (slower decay for better exploration)
            epsilon = np.interp(x=total_steps, 
                              xp=[0, args.episode_length * args.step_length * 0.7],
                              fp=[args.epsilon_start, args.epsilon_end])
            
            next_state = to_one_hot(raw_next_state, state_dim) if is_discrete else raw_next_state
            next_action = agent.get_action(next_state, epsilon)

            agent.update_step(state, action, reward, next_state, next_action, done)

            state = next_state
            action = next_action
            episode_reward += reward
            
            if done:
                break

        print(f"Episode {episode_i+1}/{args.episode_length}, Reward: {round(episode_reward, 3)}, Epsilon: {epsilon:.4f}")
        reward_list.append(episode_reward)

    # Save model
    model_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'models')
    os.makedirs(model_path, exist_ok=True)
    timestamp = time.strftime("%Y%m%d%H%M%S")
    torch.save(agent.q_net.state_dict(), os.path.join(model_path, f'sarsa_q_{timestamp}.pth'))
    
    # Plot rewards
    plot_reward(reward_list, 30, args.env_name)
    print("SARSA training completed!")

    # Test
    try:
        test_env = gym.make(args.env_name, render_mode="human")
    except Exception:
        test_env = gym.make(args.env_name)
    
    for i in range(3):
        try:
            raw_state, _ = test_env.reset()
        except Exception:
            raw_state = test_env.reset()
            
        state = to_one_hot(raw_state, state_dim) if is_discrete else raw_state
        ep_reward = 0.0
        action = agent.get_action(state, 0.0)
        
        for _ in range(args.step_length):
            try:
                raw_next_state, reward, terminated, truncated, _ = test_env.step(action)
                done = terminated or truncated
            except Exception:
                raw_next_state, reward, done, _ = test_env.step(action)
                
            next_state = to_one_hot(raw_next_state, state_dim) if is_discrete else raw_next_state
            next_action = agent.get_action(next_state, 0.0)
            
            state = next_state
            action = next_action
            ep_reward += reward
            
            try:
                test_env.render()
            except Exception:
                pass
            if done:
                break
        print(f"Test Episode {i+1}/3, Reward: {round(ep_reward, 3)}")
    test_env.close()

if __name__ == '__main__':
    args = init_parameters()
    run(args)

