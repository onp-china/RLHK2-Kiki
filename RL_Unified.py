import os
import sys
import io

# 解决Windows控制台乱码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import time
import random
import argparse
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
from collections import deque


# ======================== Helper Functions ========================
def set_seed(seed=42):
    """设置随机种子以确保可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_one_hot(state, state_dim):
    """将离散状态转换为one-hot编码"""
    one_hot = np.zeros(state_dim)
    one_hot[state] = 1
    return one_hot


def moving_average(data, window_size=30):
    """计算滑动窗口平均值"""
    averaged_data = []
    for i in range(len(data)):
        start_idx = max(0, i - window_size + 1)
        window_data = data[start_idx:i + 1]
        averaged_data.append(np.mean(window_data))
    return np.array(averaged_data)


def compute_std(data, window_size=30):
    """计算滑动窗口标准差"""
    stds = []
    for i in range(len(data)):
        start_idx = max(0, i - window_size + 1)
        window_data = data[start_idx:i + 1]
        stds.append(np.std(window_data))
    return np.array(stds)


def plot_reward(reward_list, algo_name, env_name, window_size=30):
    """绘制奖励曲线"""
    moving_rewards = moving_average(reward_list, window_size)
    std_rewards = compute_std(reward_list, window_size)
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(moving_rewards)), moving_rewards, color='b', label='Moving Average')
    plt.fill_between(range(len(moving_rewards)), 
                     moving_rewards - std_rewards, 
                     moving_rewards + std_rewards,
                     color='b', alpha=0.2, label='Standard Deviation')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title(f'{algo_name.upper()} Training Rewards - {env_name}')
    plt.legend()
    plt.grid(True)
    
    # 保存图像
    plot_dir = os.path.join(os.path.dirname(__file__), 'reward_plot')
    os.makedirs(plot_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d%H%M%S")
    plot_path = os.path.join(plot_dir, f'{algo_name}_rewards_{timestamp}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"奖励曲线已保存: {plot_path}")
    plt.show()


def save_model(model, algo_name):
    """保存模型"""
    model_dir = os.path.join(os.path.dirname(__file__), 'models')
    os.makedirs(model_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d%H%M%S")
    model_path = os.path.join(model_dir, f'{algo_name}_model_{timestamp}.pth')
    torch.save(model, model_path)
    print(f"模型已保存: {model_path}")


# ======================== Network Classes ========================
class Q_net(nn.Module):
    """Q网络 (用于DQN和SARSA)"""
    def __init__(self, state_dim, action_dim):
        super(Q_net, self).__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, action_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


class ActorNet(nn.Module):
    """Actor网络 (用于A2C)"""
    def __init__(self, state_dim, action_dim, max_action):
        super(ActorNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.mean = nn.Linear(256, action_dim)
        self.log_std = nn.Parameter(torch.zeros(1, action_dim))
        self.max_action = max_action

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        mean = torch.tanh(self.mean(x)) * self.max_action
        return mean

    def get_dist(self, state):
        mean = self.forward(state)
        std = torch.exp(self.log_std).expand_as(mean)
        return Normal(mean, std)


class CriticNet(nn.Module):
    """Critic网络 (用于A2C)"""
    def __init__(self, state_dim):
        super(CriticNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 1)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# ======================== Replay Buffer ========================
class ReplayBuffer:
    """经验回放缓冲区"""
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def __len__(self):
        return len(self.memory)

    def store(self, *transition):
        self.memory.append(transition)

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)


# ======================== Agent Classes ========================
class DQNAgent:
    """DQN智能体"""
    def __init__(self, state_dim, action_dim, lr, buffer_size, batch_size, gamma, update_interval):
        self.q_net = Q_net(state_dim, action_dim)
        self.target_q_net = Q_net(state_dim, action_dim)
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.AdamW(self.q_net.parameters(), lr=lr, amsgrad=True)
        self.memory = ReplayBuffer(buffer_size)
        self.batch_size = batch_size
        self.gamma = gamma
        self.update_interval = update_interval
        self.update_count = 0

    def get_action(self, state, epsilon=0.0):
        if random.random() <= epsilon:
            return random.randint(0, self.q_net.fc3.out_features - 1)
        with torch.no_grad():
            if len(state.shape) == 1:
                state = np.expand_dims(state, axis=0)
            return self.q_net(torch.FloatTensor(state)).max(1).indices.item()

    def update(self):
        if len(self.memory) < self.batch_size:
            return
        
        batch = self.memory.sample(self.batch_size)
        states, actions, next_states, rewards, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states))
        actions = torch.tensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards).unsqueeze(1)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones).unsqueeze(1)

        q = self.q_net(states).gather(1, actions)
        with torch.no_grad():
            max_target_q = self.target_q_net(next_states).max(1).values.unsqueeze(1)
            target_q = rewards + (1 - dones) * self.gamma * max_target_q

        loss = nn.MSELoss()(q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.update_count += 1
        if self.update_count % self.update_interval == 0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())


class SARSAAgent:
    """SARSA智能体"""
    def __init__(self, state_dim, action_dim, lr, gamma, update_interval):
        self.q_net = Q_net(state_dim, action_dim)
        self.target_q_net = Q_net(state_dim, action_dim)
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.AdamW(self.q_net.parameters(), lr=lr, amsgrad=True)
        self.gamma = gamma
        self.update_interval = update_interval
        self.update_count = 0
        self.action_dim = action_dim

    def get_action(self, state, epsilon=0.0):
        if random.random() <= epsilon:
            return random.randint(0, self.action_dim - 1)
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
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.update_count += 1
        if self.update_count % self.update_interval == 0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())


class A2CAgent:
    """A2C智能体"""
    def __init__(self, state_dim, action_dim, max_action, actor_lr, critic_lr, gamma, buffer_size, batch_size, entropy_coef):
        self.actor = ActorNet(state_dim, action_dim, max_action)
        self.critic = CriticNet(state_dim)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.memory = ReplayBuffer(buffer_size)
        self.batch_size = batch_size
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.actor.to(self.device)
        self.critic.to(self.device)

    def get_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            dist = self.actor.get_dist(state)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
        return action.cpu().numpy().flatten(), log_prob.cpu().numpy().item()

    def update(self):
        if len(self.memory) < self.batch_size:
            return None, None
        
        batch = self.memory.sample(self.batch_size)
        states, actions, log_probs, next_states, rewards, dones = zip(*batch)

        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.FloatTensor(np.array(actions)).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        values = self.critic(states).squeeze()
        next_values = self.critic(next_states).squeeze()

        with torch.no_grad():
            td_targets = rewards + self.gamma * next_values * (1 - dones)
            advantages = td_targets - values

        critic_loss = F.mse_loss(values, td_targets)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        dist = self.actor.get_dist(states)
        new_log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1).mean()

        actor_loss = -(new_log_probs * advantages.detach()).mean() - self.entropy_coef * entropy
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        return actor_loss.item(), critic_loss.item()


# ======================== Training Functions ========================
def train_dqn(args):
    """训练DQN"""
    env = gym.make(args.env_name)
    state_dim = env.observation_space.n
    action_dim = env.action_space.n
    is_discrete = True
    
    agent = DQNAgent(state_dim, action_dim, args.lr, args.buffer_size, 
                     args.batch_size, args.gamma, args.interval)
    
    reward_list = []
    for episode in range(args.episodes):
        state_raw, _ = env.reset()
        state = to_one_hot(state_raw, state_dim)
        episode_reward = 0
        
        epsilon = np.interp(episode * args.max_steps, 
                           [0, args.episodes * args.max_steps / 2],
                           [args.epsilon_start, args.epsilon_end])
        
        for step in range(args.max_steps):
            action = agent.get_action(state, epsilon)
            next_state_raw, reward, terminated, truncated, _ = env.step(action)
            next_state = to_one_hot(next_state_raw, state_dim)
            done = terminated or truncated
            
            agent.memory.store(state, action, next_state, reward, done)
            agent.update()
            
            state = next_state
            episode_reward += reward
            if done:
                break
        
        # 实时打印进度 (单行刷新)
        print(f"\rEpisode {episode+1}/{args.episodes} | Reward: {episode_reward:.2f} | Epsilon: {epsilon:.4f}", end="", flush=True)
        reward_list.append(episode_reward)
    
    print() # 换行
    save_model(agent.q_net.state_dict(), 'dqn')
    plot_reward(reward_list, 'dqn', args.env_name)
    
    return agent, state_dim, action_dim, is_discrete


def train_sarsa(args):
    """训练SARSA"""
    env = gym.make(args.env_name)
    state_dim = env.observation_space.n
    action_dim = env.action_space.n
    is_discrete = True
    
    agent = SARSAAgent(state_dim, action_dim, args.lr, args.gamma, args.interval)
    
    reward_list = []
    for episode in range(args.episodes):
        state_raw, _ = env.reset()
        state = to_one_hot(state_raw, state_dim)
        episode_reward = 0
        
        epsilon = np.interp(episode * args.max_steps, 
                           [0, args.episodes * args.max_steps / 2],
                           [args.epsilon_start, args.epsilon_end])
        
        action = agent.get_action(state, epsilon)
        
        for step in range(args.max_steps):
            next_state_raw, reward, terminated, truncated, _ = env.step(action)
            next_state = to_one_hot(next_state_raw, state_dim)
            done = terminated or truncated
            
            next_action = agent.get_action(next_state, epsilon)
            agent.update_step(state, action, reward, next_state, next_action, done)
            
            state = next_state
            action = next_action
            episode_reward += reward
            if done:
                break
        
        # 实时打印进度 (单行刷新)
        print(f"\rEpisode {episode+1}/{args.episodes} | Reward: {episode_reward:.2f} | Epsilon: {epsilon:.4f}", end="", flush=True)
        reward_list.append(episode_reward)
    
    print() # 换行
    save_model(agent.q_net.state_dict(), 'sarsa')
    plot_reward(reward_list, 'sarsa', args.env_name)
    
    return agent, state_dim, action_dim, is_discrete


def train_a2c(args):
    """训练A2C"""
    env = gym.make(args.env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])
    is_discrete = False
    
    agent = A2CAgent(state_dim, action_dim, max_action, args.actor_lr, 
                     args.critic_lr, args.gamma, args.buffer_size, 
                     args.batch_size, args.entropy_coef)
    
    reward_list = []
    for episode in range(args.episodes):
        state, _ = env.reset()
        episode_reward = 0
        
        for step in range(args.max_steps):
            action, log_prob = agent.get_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.memory.store(state, action, log_prob, next_state, reward, done)
            
            if len(agent.memory) >= args.batch_size and step % args.update_freq == 0:
                agent.update()
            
            state = next_state
            episode_reward += reward
            if done:
                break
        
        # 实时打印进度 (单行刷新)
        print(f"\rEpisode {episode+1}/{args.episodes} | Reward: {episode_reward:.2f}", end="", flush=True)
        reward_list.append(episode_reward)
    
    print() # 换行
    save_model({'actor': agent.actor.state_dict(), 'critic': agent.critic.state_dict()}, 'a2c')
    plot_reward(reward_list, 'a2c', args.env_name)
    
    return agent, state_dim, action_dim, is_discrete


def test_agent(agent, args, state_dim, action_dim, is_discrete, algo):
    """测试智能体"""
    try:
        env = gym.make(args.env_name, render_mode="human")
    except:
        env = gym.make(args.env_name)
    
    for episode in range(3):
        state_raw, _ = env.reset()
        if is_discrete:
            state = to_one_hot(state_raw, state_dim)
        else:
            state = state_raw
        
        ep_reward = 0.0
        
        if algo == 'sarsa':
            action = agent.get_action(state, 0.0)
        
        for _ in range(args.max_steps):
            if algo == 'dqn':
                action = agent.get_action(state, 0.0)
                next_state_raw, reward, terminated, truncated, _ = env.step(action)
            elif algo == 'sarsa':
                next_state_raw, reward, terminated, truncated, _ = env.step(action)
            else:  # a2c
                action, _ = agent.get_action(state)
                next_state_raw, reward, terminated, truncated, _ = env.step(action)
            
            done = terminated or truncated
            ep_reward += reward
            
            if is_discrete:
                state = to_one_hot(next_state_raw, state_dim)
            else:
                state = next_state_raw
            
            if algo == 'sarsa':
                action = agent.get_action(state, 0.0)
            
            try:
                env.render()
            except:
                pass
            
            if done:
                break
        
        print(f"Test Episode {episode+1}/3, Reward: {ep_reward:.2f}")
    
    env.close()


# ======================== Main Entry Point ========================
def init_parameters():
    """初始化参数"""
    parser = argparse.ArgumentParser(description="RL Unified: DQN, SARSA, A2C")
    parser.add_argument("--algo", type=str, default="dqn", choices=["dqn", "sarsa", "a2c"],
                       help="选择算法: dqn, sarsa, a2c")
    parser.add_argument("--env_name", type=str, default=None,
                       help="环境名称")
    parser.add_argument("--episodes", type=int, default=200,
                       help="训练回合数")
    parser.add_argument("--max_steps", type=int, default=100,
                       help="每回合最大步数")
    parser.add_argument("--lr", type=float, default=1e-4,
                       help="学习率")
    parser.add_argument("--gamma", type=float, default=0.99,
                       help="折扣因子")
    parser.add_argument("--epsilon_start", type=float, default=1.0,
                       help="初始epsilon")
    parser.add_argument("--epsilon_end", type=float, default=0.02,
                       help="最终epsilon")
    parser.add_argument("--buffer_size", type=int, default=10000,
                       help="回放缓冲区大小")
    parser.add_argument("--batch_size", type=int, default=128,
                       help="批大小")
    parser.add_argument("--interval", type=int, default=100,
                       help="目标网络更新间隔")
    # A2C专用参数
    parser.add_argument("--actor_lr", type=float, default=3e-4,
                       help="Actor学习率 (仅A2C)")
    parser.add_argument("--critic_lr", type=float, default=1e-3,
                       help="Critic学习率 (仅A2C)")
    parser.add_argument("--entropy_coef", type=float, default=0.01,
                       help="熵系数 (仅A2C)")
    parser.add_argument("--update_freq", type=int, default=10,
                       help="更新频率 (仅A2C)")
    
    args = parser.parse_args()
    
    # 设置默认环境
    if args.env_name is None:
        if args.algo in ['dqn', 'sarsa']:
            args.env_name = 'CliffWalking-v1'
        else:  # a2c
            args.env_name = 'LunarLanderContinuous-v3'
            args.episodes = 300
    
    print(f"\n{'='*60}")
    print(f"算法: {args.algo.upper()}")
    print(f"环境: {args.env_name}")
    print(f"回合数: {args.episodes}")
    print(f"{'='*60}\n")
    
    return args


if __name__ == '__main__':
    set_seed(42)
    args = init_parameters()
    
    # 训练
    if args.algo == 'dqn':
        agent, state_dim, action_dim, is_discrete = train_dqn(args)
    elif args.algo == 'sarsa':
        agent, state_dim, action_dim, is_discrete = train_sarsa(args)
    else:  # a2c
        agent, state_dim, action_dim, is_discrete = train_a2c(args)
    
    print(f"\n训练完成！开始测试...\n")
    
    # 测试
    test_agent(agent, args, state_dim, action_dim, is_discrete, args.algo)
    
    print(f"\n{'='*60}")
    print("所有任务完成！")
    print(f"{'='*60}\n")

