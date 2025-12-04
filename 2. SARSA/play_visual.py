import gymnasium as gym
import torch
import numpy as np
from SARSA_agent import Agent
import time
import pygame

def to_one_hot(state, num_states):
    one_hot = np.zeros(num_states)
    one_hot[state] = 1.0
    return one_hot

# Initialize Pygame
pygame.init()
screen = pygame.display.set_mode((800, 400))
pygame.display.set_caption('CliffWalking Game - SARSA Agent')
clock = pygame.time.Clock()

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 100, 255)
GRAY = (200, 200, 200)
YELLOW = (255, 255, 0)

# Grid settings
GRID_WIDTH = 12
GRID_HEIGHT = 4
CELL_SIZE = 60
OFFSET_X = 50
OFFSET_Y = 50

# Load agent
env = gym.make('CliffWalking-v1')
state_dim = env.observation_space.n
action_dim = env.action_space.n

agent = Agent(state_dim, action_dim, 0.0001, 10000, 128, 0.99, 100)
agent.q_net.load_state_dict(torch.load('models/sarsa_q_20251128143311.pth'))

def state_to_position(state):
    row = state // 12
    col = state % 12
    return row, col

def draw_grid(screen, current_state, path_history, score, steps):
    screen.fill(WHITE)
    
    # Draw title
    font_large = pygame.font.Font(None, 48)
    title = font_large.render('CliffWalking Game', True, BLACK)
    screen.blit(title, (200, 10))
    
    # Draw score and steps
    font_small = pygame.font.Font(None, 32)
    score_text = font_small.render(f'Score: {score}', True, BLACK)
    steps_text = font_small.render(f'Steps: {steps}', True, BLACK)
    screen.blit(score_text, (600, 70))
    screen.blit(steps_text, (600, 110))
    
    # Draw grid
    for row in range(GRID_HEIGHT):
        for col in range(GRID_WIDTH):
            x = OFFSET_X + col * CELL_SIZE
            y = OFFSET_Y + row * CELL_SIZE
            
            # Determine cell color
            state = row * 12 + col
            if state == 36:  # Start
                color = GREEN
            elif state == 47:  # Goal
                color = YELLOW
            elif row == 3 and 1 <= col <= 10:  # Cliff
                color = RED
            elif state in path_history:  # Path
                color = GRAY
            else:  # Empty
                color = WHITE
            
            # Draw cell
            pygame.draw.rect(screen, color, (x, y, CELL_SIZE, CELL_SIZE))
            pygame.draw.rect(screen, BLACK, (x, y, CELL_SIZE, CELL_SIZE), 2)
            
            # Draw agent
            if state == current_state:
                pygame.draw.circle(screen, BLUE, (x + CELL_SIZE//2, y + CELL_SIZE//2), CELL_SIZE//3)
    
    # Draw legend
    font_tiny = pygame.font.Font(None, 24)
    legend_y = 350
    pygame.draw.circle(screen, BLUE, (60, legend_y), 10)
    screen.blit(font_tiny.render('Agent', True, BLACK), (80, legend_y-10))
    
    pygame.draw.rect(screen, GREEN, (150, legend_y-10, 20, 20))
    screen.blit(font_tiny.render('Start', True, BLACK), (180, legend_y-10))
    
    pygame.draw.rect(screen, YELLOW, (250, legend_y-10, 20, 20))
    screen.blit(font_tiny.render('Goal', True, BLACK), (280, legend_y-10))
    
    pygame.draw.rect(screen, RED, (350, legend_y-10, 20, 20))
    screen.blit(font_tiny.render('Cliff', True, BLACK), (380, legend_y-10))
    
    pygame.display.flip()

# Game loop
running = True
episode = 0
max_episodes = 3

state, _ = env.reset()
path_history = []
score = 0
steps = 0
game_over = False
wait_time = 0

print("CliffWalking game window opened!")
print("Watch the blue agent navigate to the yellow goal!")

while running and episode < max_episodes:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
    
    if not game_over:
        # Draw current state
        draw_grid(screen, state, path_history, score, steps)
        clock.tick(5)  # 5 FPS for slower animation
        
        # Agent takes action
        action = agent.get_action(to_one_hot(state, state_dim), 0.0)
        next_state, reward, terminated, truncated, _ = env.step(action)
        
        path_history.append(state)
        score += reward
        steps += 1
        state = next_state
        
        if terminated or truncated:
            game_over = True
            draw_grid(screen, state, path_history, score, steps)
            print(f"Episode {episode+1} completed! Steps: {steps}, Score: {score}")
            wait_time = pygame.time.get_ticks()
    else:
        # Wait 2 seconds before next episode
        if pygame.time.get_ticks() - wait_time > 2000:
            episode += 1
            if episode < max_episodes:
                state, _ = env.reset()
                path_history = []
                score = 0
                steps = 0
                game_over = False
                print(f"\nStarting episode {episode+1}...")

# Show final screen
if running:
    font_large = pygame.font.Font(None, 64)
    final_text = font_large.render('Game Complete!', True, GREEN)
    screen.blit(final_text, (150, 180))
    pygame.display.flip()
    time.sleep(3)

pygame.quit()
env.close()
print("\nGame window closed. All episodes completed!")





