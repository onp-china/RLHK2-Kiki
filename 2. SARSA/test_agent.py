import gymnasium as gym
import torch
import numpy as np
from SARSA_agent import Agent

def to_one_hot(state, num_states):
    one_hot = np.zeros(num_states)
    one_hot[state] = 1.0
    return one_hot

# 创建环境
env = gym.make('CliffWalking-v1', render_mode='ansi')
state_dim = env.observation_space.n
action_dim = env.action_space.n

# 加载训练好的智能体
agent = Agent(state_dim, action_dim, 0.0001, 10000, 128, 0.99, 100)
agent.q_net.load_state_dict(torch.load('models/sarsa_q_20251128143311.pth'))

print("="*60)
print("开始测试训练好的 SARSA 智能体玩悬崖行走游戏")
print("="*60)

# 运行3次测试
for episode in range(3):
    state, _ = env.reset()
    print(f"\n【测试回合 {episode+1}】")
    print(env.render())
    
    ep_reward = 0
    actions_taken = []
    
    for step in range(100):
        action = agent.get_action(to_one_hot(state, state_dim), 0.0)
        actions_taken.append(action)
        next_state, reward, terminated, truncated, _ = env.step(action)
        ep_reward += reward
        state = next_state
        
        if terminated or truncated:
            print(f"\n完成! 步数: {step+1}, 总奖励: {ep_reward}")
            print(env.render())
            break
    
    # 显示动作序列
    action_names = {0: '上', 1: '右', 2: '下', 3: '左'}
    action_str = ' -> '.join([action_names[a] for a in actions_taken])
    print(f"动作序列: {action_str}")

print("\n" + "="*60)
print("测试完成!")
print("="*60)

env.close()





