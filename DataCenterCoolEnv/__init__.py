"""
DataCenterCoolEnv - OpenEnv data center cooling optimization environment.

A real-world RL environment for data center cooling optimization.
Used to train AI agents to minimize energy costs while maintaining safe temperatures.
"""

from env import EnhancedDataCenterCoolEnv, CoolingAction, CoolObservation, CoolState
from simulator import EnhancedDataCenterSimulator, TimeOfDay
from reward import compute_reward, compute_pue, compute_episode_summary
from grader import grade_task, grade_baseline_results, GradedTask, Grader
from baseline import run_easy_task, run_medium_task, run_hard_task, TaskResult, BaselineAgent, AdaptiveAgent

__version__ = "1.0.0"

__all__ = [
    # Main environment
    "EnhancedDataCenterCoolEnv",
    "CoolingAction",
    "CoolObservation",
    "CoolState",
    # Simulator
    "EnhancedDataCenterSimulator",
    "TimeOfDay",
    # Reward
    "compute_reward",
    "compute_pue",
    "compute_episode_summary",
    # Grader
    "GradedTask",
    "Grader",
    "grade_task",
    "grade_baseline_results",
    # Baseline
    "run_easy_task",
    "run_medium_task",
    "run_hard_task",
    "TaskResult",
    "BaselineAgent",
    "AdaptiveAgent",
]
