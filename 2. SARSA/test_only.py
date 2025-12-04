import gymnasium as gym
import torch
import numpy as np
from SARSA_agent import Agent

def to_one_hot(state, num_states):
    one_hot = np.zeros(num_states)
    one_hot[state] = 1.0
    return one_hot

# 创建环境
try:
    test_env = gym.make('CliffWalking-v1', render_mode="human")
    print("成功创建游戏窗口！")
except Exception as e:
    print(f"创建可视化窗口失败: {e}")
    test_env = gym.make('CliffWalking-v1')

state_dim = test_env.observation_space.n
action_dim = test_env.action_space.n
is_discrete = True

# 加载训练好的智能体
agent = Agent(state_dim, action_dim, 0.0001, 10000, 128, 0.99, 100)
agent.q_net.load_state_dict(torch.load('models/sarsa_q_20251128143311.pth'))

print("\n开始测试训练好的 SARSA 智能体...")
print("观察蓝色圆点（智能体）如何避开悬崖到达终点\n")

test_episodes = 5
step_length = 100

for episode_i in range(test_episodes):
    try:
        raw_state, _ = test_env.reset()
    except Exception:
        raw_state = test_env.reset()
    
    if is_discrete:
        state = to_one_hot(raw_state, state_dim)
    else:
        state = raw_state
    
    ep_reward = 0.0
    action = agent.get_action(state, 0.0)  # epsilon=0, 不探索，只利用
    
    print(f"第 {episode_i+1}/{test_episodes} 局开始...")
    
    for step in range(step_length):
        try:
            raw_next_state, reward, terminated, truncated, _ = test_env.step(action)
            done = terminated or truncated
        except Exception:
            raw_next_state, reward, done, _ = test_env.step(action)
        
        if is_discrete:
            next_state = to_one_hot(raw_next_state, state_dim)
        else:
            next_state = raw_next_state
        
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
    
    print(f"第 {episode_i+1} 局完成，得分: {round(ep_reward, 3)}")
    
    if ep_reward == -100:
        print("  -> 完美！走的是安全路线，没有掉悬崖")
    elif ep_reward < -100:
        print("  -> 掉进悬崖了！")
    print()

test_env.close()
print("测试完成！")





