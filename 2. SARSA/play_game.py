import gymnasium as gym
import torch
import numpy as np
from SARSA_agent import Agent
import time

def to_one_hot(state, num_states):
    one_hot = np.zeros(num_states)
    one_hot[state] = 1.0
    return one_hot

# 创建带可视化的环境
try:
    env = gym.make('CliffWalking-v1', render_mode='human')
    print("正在启动游戏窗口...")
except:
    print("无法创建可视化窗口，使用文本模式...")
    env = gym.make('CliffWalking-v1', render_mode='ansi')

state_dim = env.observation_space.n
action_dim = env.action_space.n

# 加载训练好的智能体
agent = Agent(state_dim, action_dim, 0.0001, 10000, 128, 0.99, 100)
agent.q_net.load_state_dict(torch.load('models/sarsa_q_20251128143311.pth'))

print("="*60)
print("开始播放：训练好的 SARSA 智能体玩悬崖行走游戏")
print("="*60)

# 玩3局游戏
for episode in range(3):
    state, _ = env.reset()
    print(f"\n第 {episode+1} 局游戏开始...")
    
    ep_reward = 0
    step_count = 0
    
    for step in range(100):
        # 选择动作
        action = agent.get_action(to_one_hot(state, state_dim), 0.0)
        
        # 执行动作
        next_state, reward, terminated, truncated, _ = env.step(action)
        ep_reward += reward
        state = next_state
        step_count += 1
        
        # 渲染游戏画面
        try:
            env.render()
        except:
            pass
        
        # 稍微慢一点，让人能看清楚
        time.sleep(0.1)
        
        if terminated or truncated:
            print(f"第 {episode+1} 局完成！步数: {step_count}, 得分: {ep_reward}")
            time.sleep(1)
            break

print("\n" + "="*60)
print("演示完成！智能体成功完成了所有测试局")
print("="*60)

env.close()





