import gymnasium as gym
import torch
import numpy as np
from agent import Agent

def to_one_hot(state, num_states):
    one_hot = np.zeros(num_states)
    one_hot[state] = 1.0
    return one_hot

# 创建环境
try:
    test_env = gym.make('CliffWalking-v1', render_mode="human")
    print("游戏窗口已打开！")
except Exception as e:
    print(f"无法创建可视化: {e}")
    test_env = gym.make('CliffWalking-v1')

state_dim = test_env.observation_space.n
action_dim = test_env.action_space.n

# 加载DQN训练好的智能体
agent = Agent(state_dim, action_dim, 0.0001, 10000, 128, 0.99, 100)
agent.q_net.load_state_dict(torch.load('models/dqn_q_20251128113815.pth'))

print("\n使用 DQN 训练好的智能体")
print("观察智能体如何避开悬崖\n")

test_episodes = 5

for episode_i in range(test_episodes):
    try:
        raw_state, _ = test_env.reset()
    except:
        raw_state = test_env.reset()
    
    state = to_one_hot(raw_state, state_dim)
    ep_reward = 0.0
    steps = 0
    
    print(f"第 {episode_i+1}/{test_episodes} 局...")
    
    for _ in range(100):
        action = agent.get_action(state)  # 直接用最优动作
        
        try:
            raw_next_state, reward, terminated, truncated, _ = test_env.step(action)
            done = terminated or truncated
        except:
            raw_next_state, reward, done, _ = test_env.step(action)
        
        next_state = to_one_hot(raw_next_state, state_dim)
        state = next_state
        ep_reward += reward
        steps += 1
        
        try:
            test_env.render()
        except:
            pass
        
        if done:
            break
    
    print(f"  完成! 步数: {steps}, 得分: {round(ep_reward, 3)}")
    
    if ep_reward >= -13:
        print("  -> 太棒了！走的是最优路线（沿着悬崖边）")
    elif ep_reward == -100:
        print("  -> 很好！走的是安全路线")
    else:
        print("  -> 掉悬崖了...")
    print()

test_env.close()
print("测试完成！")





