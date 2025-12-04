import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
from collections import deque
import os
import time
import argparse
import matplotlib.pyplot as plt

class ActorNet(nn.Module):
    """Actor网络：输出离散动作的概率分布"""
    def __init__(self, state_dim, action_dim):
        super(ActorNet, self).__init__()
        self.f1 = nn.Linear(state_dim, 128)
        self.f2 = nn.Linear(128, 128)
        self.action_head = nn.Linear(128, action_dim)

    def forward(self, state):
        x = F.relu(self.f1(state))
        x = F.relu(self.f2(x))
        probs = F.softmax(self.action_head(x), dim=-1)
        return probs

class CriticNet(nn.Module):
    """Critic网络：估计状态价值函数V(s)"""
    def __init__(self, state_dim):
        super(CriticNet, self).__init__()
        self.f1 = nn.Linear(state_dim, 128)
        self.f2 = nn.Linear(128, 128)
        self.value_head = nn.Linear(128, 1)

    def forward(self, state):
        x = F.relu(self.f1(state))
        x = F.relu(self.f2(x))
        value = self.value_head(x)
        return value

class Memory:
    """经验回放缓冲区"""
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def __len__(self):
        return len(self.memory)

    def store_transition(self, state, action, next_state, reward, done):
        self.memory.append((state, action, next_state, reward, done))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

class A2CAgent:
    def __init__(self, state_dim, action_dim, actor_lr=1e-3, critic_lr=1e-3, 
                 gamma=0.99, entropy_coef=0.01):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.entropy_coef = entropy_coef

        self.actor = ActorNet(state_dim, action_dim)
        self.critic = CriticNet(state_dim)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.actor.to(self.device)
        self.critic.to(self.device)

    def get_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = self.actor(state)
            dist = Categorical(probs)
            action = dist.sample()
        return action.item()

    def update(self, state, action, reward, next_state, done):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        next_state = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
        action = torch.tensor([action]).to(self.device)
        reward = torch.tensor([reward], dtype=torch.float32).to(self.device)
        done = torch.tensor([done], dtype=torch.float32).to(self.device)

        # Critic update
        value = self.critic(state)
        with torch.no_grad():
            next_value = self.critic(next_state)
            target = reward + self.gamma * next_value * (1 - done)
        
        critic_loss = F.mse_loss(value, target)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_optimizer.step()

        # Actor update (use updated critic for advantage)
        with torch.no_grad():
            value_new = self.critic(state)
            advantage = (target - value_new)
        
        probs = self.actor(state)
        dist = Categorical(probs)
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        
        actor_loss = -(log_prob * advantage) - self.entropy_coef * entropy
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        self.actor_optimizer.step()

        return actor_loss.item(), critic_loss.item()

    def save_model(self, filepath):
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
        }, filepath)

def compute_stats(data, window_size=30):
    moving_avg, moving_std = [], []
    for i in range(len(data)):
        start_idx = max(0, i - window_size + 1)
        window_data = data[start_idx:i + 1]
        moving_avg.append(np.mean(window_data))
        moving_std.append(np.std(window_data))
    return np.array(moving_avg), np.array(moving_std)

def plot_training_results(episode_rewards, env_name):
    timestamp = time.strftime("%Y%m%d%H%M%S")
    current_path = os.path.dirname(os.path.realpath(__file__))
    reward_plot_dir = os.path.join(current_path, 'reward_plot')
    os.makedirs(reward_plot_dir, exist_ok=True)

    moving_rewards, std_rewards = compute_stats(episode_rewards, window_size=30)
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(moving_rewards)), moving_rewards, color='b', label='Moving Average')
    plt.fill_between(range(len(moving_rewards)), 
                     moving_rewards - std_rewards, 
                     moving_rewards + std_rewards,
                     color='b', alpha=0.2, label='Standard Deviation')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title(f'A2C Training Rewards - {env_name}')
    plt.legend()
    plt.grid(True)
    
    plot_path = os.path.join(reward_plot_dir, f'a2c_rewards_{timestamp}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Training plot saved: {plot_path}")
    plt.show()

def to_one_hot(state, num_states):
    """Convert discrete state to one-hot vector"""
    one_hot = np.zeros(num_states)
    one_hot[state] = 1.0
    return one_hot

def init_parameters():
    parser = argparse.ArgumentParser(description="A2C Hyperparameters")
    parser.add_argument("--env_name", type=str, default="CliffWalking-v1", help="Environment name")
    parser.add_argument("--episodes", type=int, default=1000, help="Maximum training episodes")
    parser.add_argument("--max_steps", type=int, default=100, help="Maximum steps per episode")
    parser.add_argument("--actor_lr", type=float, default=0.001, help="Actor learning rate")
    parser.add_argument("--critic_lr", type=float, default=0.002, help="Critic learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--entropy_coef", type=float, default=0.05, help="Entropy coefficient")
    parser.add_argument("--save_freq", type=int, default=100, help="Save frequency")
    return parser.parse_args()

def run():
    args = init_parameters()
    env = gym.make(args.env_name)
    
    # Check if environment is discrete
    is_discrete_obs = isinstance(env.observation_space, gym.spaces.Discrete)
    if is_discrete_obs:
        state_dim = env.observation_space.n
    else:
        state_dim = env.observation_space.shape[0]
        
    action_dim = env.action_space.n
    
    agent = A2CAgent(state_dim, action_dim, args.actor_lr, args.critic_lr, 
                     args.gamma, args.entropy_coef)
    
    episode_rewards = []
    best_reward = -np.inf
    
    print(f"Starting A2C training on {args.env_name}...")
    
    for episode in range(args.episodes):
        raw_state, _ = env.reset()
        state = to_one_hot(raw_state, state_dim) if is_discrete_obs else raw_state
        episode_reward = 0
        
        for step in range(args.max_steps):
            action = agent.get_action(state)
            raw_next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Clip reward to prevent extreme values
            reward = np.clip(reward, -1000, 100)
            
            next_state = to_one_hot(raw_next_state, state_dim) if is_discrete_obs else raw_next_state
            
            agent.update(state, action, reward, next_state, done)
            
            state = next_state
            episode_reward += reward
            if done: break
        
        episode_rewards.append(episode_reward)
        
        if episode_reward > best_reward:
            best_reward = episode_reward
            
        print(f"Episode {episode + 1}/{args.episodes}, Reward: {episode_reward:.2f}")
        
        if (episode + 1) % args.save_freq == 0:
            timestamp = time.strftime("%Y%m%d%H%M%S")
            model_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'models')
            os.makedirs(model_path, exist_ok=True)
            agent.save_model(os.path.join(model_path, f'a2c_model_{timestamp}.pth'))

    print(f"\nTraining completed! Best Reward: {best_reward:.2f}")
    
    plot_training_results(episode_rewards, args.env_name)
    
    # Test
    try:
        test_env = gym.make(args.env_name, render_mode="human")
    except Exception:
        test_env = gym.make(args.env_name)
        
    for i in range(3):
        raw_state, _ = test_env.reset()
        state = to_one_hot(raw_state, state_dim) if is_discrete_obs else raw_state
        ep_reward = 0.0
        for _ in range(args.max_steps):
            action = agent.get_action(state)
            raw_next_state, reward, terminated, truncated, _ = test_env.step(action)
            ep_reward += reward
            state = to_one_hot(raw_next_state, state_dim) if is_discrete_obs else raw_next_state
            try:
                test_env.render()
            except Exception:
                pass
            if terminated or truncated: break
        print(f"Test Episode {i+1}/3, Reward: {ep_reward:.2f}")
    test_env.close()

if __name__ == '__main__':
    import random
    run()
