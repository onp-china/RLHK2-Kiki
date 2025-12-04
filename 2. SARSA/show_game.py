import gymnasium as gym
import torch
import numpy as np
from SARSA_agent import Agent
import time
import os

def to_one_hot(state, num_states):
    one_hot = np.zeros(num_states)
    one_hot[state] = 1.0
    return one_hot

def state_to_position(state):
    """Convert state number to (row, col) position"""
    row = state // 12
    col = state % 12
    return row, col

def clear_screen():
    """Clear the console screen"""
    os.system('cls' if os.name == 'nt' else 'clear')

def draw_game(current_state, path_history):
    """Draw the game grid with agent position"""
    grid = [['·' for _ in range(12)] for _ in range(4)]
    
    # Mark cliff
    for col in range(1, 11):
        grid[3][col] = 'X'
    
    # Mark start and end
    grid[3][0] = 'S'
    grid[3][11] = 'G'
    
    # Mark path history
    for state in path_history:
        row, col = state_to_position(state)
        if grid[row][col] == '·':
            grid[row][col] = '░'
    
    # Mark current position
    row, col = state_to_position(current_state)
    grid[row][col] = '●'
    
    # Print grid with border
    print("\n" + "="*60)
    print("            悬崖行走游戏 - CliffWalking")
    print("="*60)
    print()
    
    for i, row_data in enumerate(grid):
        print(f"  {'  '.join(row_data)}")
    
    print()
    print("图例: S=起点  G=终点  X=悬崖  ●=智能体  ░=走过的路")
    print("="*60)

# 创建环境
env = gym.make('CliffWalking-v1')
state_dim = env.observation_space.n
action_dim = env.action_space.n

# 加载训练好的智能体
agent = Agent(state_dim, action_dim, 0.0001, 10000, 128, 0.99, 100)
agent.q_net.load_state_dict(torch.load('models/sarsa_q_20251128143311.pth'))

action_names = {0: '向上↑', 1: '向右→', 2: '向下↓', 3: '向左←'}

print("\n" + "="*60)
print("         >> 开始演示训练好的智能体玩游戏 <<")
print("="*60)
print("\n游戏开始...")
time.sleep(1)

# 玩游戏
for episode in range(3):
    state, _ = env.reset()
    path_history = []
    ep_reward = 0
    step_count = 0
    
    clear_screen()
    print(f"\n>> 第 {episode+1}/3 局游戏")
    
    for step in range(100):
        # 绘制当前状态
        draw_game(state, path_history)
        
        # 选择动作
        action = agent.get_action(to_one_hot(state, state_dim), 0.0)
        
        print(f"\n步骤 {step+1}: 智能体选择 {action_names[action]}")
        print(f"当前累计得分: {ep_reward}")
        
        # 执行动作
        next_state, reward, terminated, truncated, _ = env.step(action)
        path_history.append(state)
        ep_reward += reward
        state = next_state
        step_count += 1
        
        time.sleep(0.3)  # 慢速播放，方便观看
        clear_screen()
        
        if terminated or truncated:
            # 显示最终状态
            draw_game(state, path_history)
            print(f"\n[OK] 第 {episode+1} 局完成！")
            print(f"总步数: {step_count}")
            print(f"总得分: {ep_reward}")
            
            if ep_reward >= -100:
                print("表现: [*****] 完美！没有掉进悬崖！")
            elif ep_reward >= -200:
                print("表现: [****] 很好！")
            else:
                print("表现: [***] 还不错！")
            
            if episode < 2:
                print("\n继续下一局...")
                time.sleep(2)
            break

print("\n" + "="*60)
print("         *** 所有游戏演示完成！ ***")
print("="*60)
print("\n智能体成功学会了安全路线，避开悬崖到达终点！\n")

env.close()

