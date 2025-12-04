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
    def __init__(self, s_dim, a_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(s_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, a_dim)
        )
    def forward(self, x): return self.net(x)

class Agent:
    def __init__(self, s_dim, a_dim, lr=1e-4, cap=10000, batch=128, gamma=0.99, interval=100):
        self.q, self.t_q = Q_net(s_dim, a_dim), Q_net(s_dim, a_dim)
        self.t_q.load_state_dict(self.q.state_dict())
        self.opt = optim.AdamW(self.q.parameters(), lr=lr, amsgrad=True)
        self.mem, self.batch, self.gamma, self.interval, self.cnt = deque(maxlen=cap), batch, gamma, interval, 0

    def act(self, s):
        with torch.no_grad():
            return self.q(torch.FloatTensor(s).unsqueeze(0)).argmax().item()

    def update(self):
        if len(self.mem) < self.batch: return
        s, a, ns, r, d = zip(*random.sample(self.mem, self.batch))
        s, a, r, ns, d = map(lambda x: torch.tensor(x, dtype=torch.float32), 
                            [np.array(s), a, r, np.array(ns), d])
        q = self.q(s).gather(1, a.long().unsqueeze(1))
        with torch.no_grad():
            t_q = r.unsqueeze(1) + (1 - d.unsqueeze(1)) * self.gamma * self.t_q(ns).max(1)[0].unsqueeze(1)
        self.opt.zero_grad()
        nn.MSELoss()(q, t_q).backward()
        self.opt.step()
        self.cnt += 1
        if self.cnt % self.interval == 0:
            self.t_q.load_state_dict(self.q.state_dict())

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
    plt.title(f'DQN Training Rewards - {env_name}' if env_name else 'DQN Training Rewards')
    plt.legend()
    plt.grid(True)
    
    timestamp = time.strftime("%Y%m%d%H%M%S")
    plot_filename = os.path.join(plot_path, f'dqn_rewards_{timestamp}.png')
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"Reward curve saved to: {plot_filename}")
    
    data_filename = os.path.join(plot_path, f'dqn_reward_data_{timestamp}.txt')
    with open(data_filename, 'w') as f:
        f.write("Episode,Reward,MovingAverage,StdDev\n")
        for i, (reward, avg, std) in enumerate(zip(reward_list, moving_avg, moving_std)):
            f.write(f"{i+1},{reward},{avg},{std}\n")
    print(f"Reward data saved to: {data_filename}")
    plt.show()

def init_parameters():
    """Initialize parameters with argparse"""
    parser = argparse.ArgumentParser(description="DQN Hyperparameters")
    parser.add_argument("--env_name", type=str, default="CliffWalking-v1", help="Environment name")
    parser.add_argument("--episode_length", type=int, default=500, help="Maximum episodes")
    parser.add_argument("--step_length", type=int, default=100, help="Maximum steps per episode")
    parser.add_argument("--epsilon_start", type=float, default=1.0, help="Initial epsilon")
    parser.add_argument("--epsilon_end", type=float, default=0.01, help="Final epsilon")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--buffer_size", type=int, default=10000, help="Replay buffer size")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--interval", type=int, default=10, help="Target network update interval")
    args = parser.parse_args()
    print(args)
    return args

def run(args):
    """Main training loop"""
    env = gym.make(args.env_name)
    s_dim, a_dim = env.observation_space.n, env.action_space.n
    agent = Agent(s_dim, a_dim, args.lr, args.buffer_size, args.batch_size, args.gamma, args.interval)
    rewards = []
    
    to_one_hot = lambda s: np.eye(s_dim)[s]

    for ep in range(args.episode_length):
        s, _ = env.reset()
        s = to_one_hot(s)
        ep_r = 0
        for st in range(args.step_length):
            eps_val = np.interp(ep * args.step_length + st, 
                              [0, args.episode_length * args.step_length / 2],
                              [args.epsilon_start, args.epsilon_end])
            a = env.action_space.sample() if random.random() <= eps_val else agent.act(s)
            ns_raw, r, term, trunc, _ = env.step(a)
            ns = to_one_hot(ns_raw)
            agent.mem.append((s, a, ns, r, term or trunc))
            agent.update()
            s, ep_r = ns, ep_r + r
            if term or trunc: break
        print(f"Episode {ep+1}/{args.episode_length}, Reward: {round(ep_r, 3)}")
        rewards.append(ep_r)

    # Save model
    model_path = os.path.join(os.path.dirname(__file__), 'models')
    os.makedirs(model_path, exist_ok=True)
    torch.save(agent.q.state_dict(), 
               os.path.join(model_path, f"dqn_q_{time.strftime('%Y%m%d%H%M%S')}.pth"))
    
    # Plot rewards
    plot_reward(rewards, 30, args.env_name)
    print(f"Training completed! Final rewards: {rewards[-5:]}")
    
    # Test
    try:
        test_env = gym.make(args.env_name, render_mode="human")
    except Exception:
        test_env = gym.make(args.env_name)
    
    for i in range(3):
        s, _ = test_env.reset()
        s = to_one_hot(s)
        ep_r = 0.0
        done = False
        while not done:
            a = agent.act(s)
            ns, r, term, trunc, _ = test_env.step(a)
            s, done = to_one_hot(ns), term or trunc
            ep_r += r
            try:
                test_env.render()
            except Exception:
                pass
        print(f"Test Episode {i+1}/3, Reward: {round(ep_r, 3)}")
    test_env.close()

if __name__ == '__main__':
    args = init_parameters()
    run(args)

