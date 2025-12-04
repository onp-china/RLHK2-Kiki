@echo off
echo ==================================================
echo Starting DQN Training...
echo ==================================================
.\venv\Scripts\python.exe RL_Unified.py --algo dqn --episodes 500

echo.
echo ==================================================
echo Starting SARSA Training...
echo ==================================================
.\venv\Scripts\python.exe RL_Unified.py --algo sarsa --episodes 1000

echo.
echo ==================================================
echo Starting A2C Training...
echo ==================================================
.\venv\Scripts\python.exe RL_Unified.py --algo a2c --episodes 1500

echo.
echo ==================================================
echo All training tasks completed!
echo ==================================================
pause

