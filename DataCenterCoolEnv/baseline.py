"""
Baseline inference script for DataCenterCoolEnv.

This script demonstrates baseline inference with reproducible scores
for each difficulty level (easy, medium, hard).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any, Optional

from env import EnhancedDataCenterCoolEnv, CoolingAction
from simulator import EnhancedDataCenterSimulator
from reward import compute_reward, compute_pue, compute_episode_summary
from grader import Grader, grade_task, grade_baseline_results


@dataclass
class TaskResult:
    """Result of running a task."""

    task_id: str
    difficulty: str
    total_reward: float
    avg_reward: float
    total_cost_usd: float
    max_temp_reached: float
    avg_temp: float
    failure_count: int
    pue: float
    steps_completed: int


class BaselineAgent:
    """Simple baseline agent that uses fixed cooling strategies."""

    def __init__(self, strategy: str = "moderate"):
        self.strategy = strategy
        self.cooling_lookup = {
            "conservative": [3, 3, 3, 3],
            "moderate": [5, 5, 5, 5],
            "aggressive": [8, 8, 8, 8],
        }

    def get_action(self, obs: Any) -> CoolingAction:
        """Get action based on observation."""
        cooling = self.cooling_lookup.get(self.strategy, [5, 5, 5, 5])
        return CoolingAction(cooling_levels=cooling)


class AdaptiveAgent:
    """Adaptive agent that adjusts based on temperature."""

    def get_action(self, obs: Any) -> CoolingAction:
        """Get action based on current temperatures."""
        avg_temp = sum(obs.rack_temps) / len(obs.rack_temps)
        
        if avg_temp > 28:
            cooling = [8, 8, 8, 8]
        elif avg_temp > 24:
            cooling = [6, 6, 6, 6]
        elif avg_temp > 20:
            cooling = [5, 5, 5, 5]
        else:
            cooling = [4, 4, 4, 4]
        
        return CoolingAction(cooling_levels=cooling)


def run_task_with_env(
    env: EnhancedDataCenterCoolEnv,
    task_id: str,
    difficulty: str,
    num_steps: int,
    agent: Any,
) -> TaskResult:
    """Run task with given environment."""
    
    obs = env.reset()
    
    total_reward = 0.0
    max_temp = 0.0
    all_temps = []
    failure_count = 0
    
    for step in range(num_steps):
        action = agent.get_action(obs)
        result = env.step(action)
        
        total_reward += result.reward
        max_temp = max(max_temp, max(result.rack_temps))
        all_temps.extend(result.rack_temps)
        failure_count += sum(result.cooling_failures)
        
        obs = result
        
        if result.done:
            break
    
    avg_temp = sum(all_temps) / len(all_temps) if all_temps else 0.0
    avg_reward = total_reward / (step + 1) if step > 0 else total_reward
    
    it_energy = sum(obs.rack_power) * (step + 1) / 1000.0
    pue = compute_pue(obs.energy_used_kwh, it_energy) if it_energy > 0 else 1.0
    
    return TaskResult(
        task_id=task_id,
        difficulty=difficulty,
        total_reward=total_reward,
        avg_reward=avg_reward,
        total_cost_usd=obs.total_cost_usd,
        max_temp_reached=max_temp,
        avg_temp=avg_temp,
        failure_count=failure_count,
        pue=pue,
        steps_completed=step + 1,
    )


def run_easy_task(seed: int = 42) -> TaskResult:
    """Easy task: Fixed low load, no failures, conservative cooling."""
    env = EnhancedDataCenterCoolEnv(
        num_racks=8,
        num_cooling_units=4,
        seed=seed,
    )
    
    # Easy: no failures, moderate load
    env._simulator._failure_rate = 0.0
    env._simulator._rng = random.Random(42)
    
    # Use moderate loads
    for rack in env._simulator._racks:
        rack.server_load = 40.0
        rack.power_draw = 2.0
    
    # Conservative cooling (3) - not optimal, leaves room for improvement
    agent = BaselineAgent(strategy="conservative")
    return run_task_with_env(env, "easy", "easy", 50, agent)


def run_medium_task(seed: int = 42) -> TaskResult:
    """Medium task: Time-of-day load patterns, no failures."""
    env = EnhancedDataCenterCoolEnv(
        num_racks=8,
        num_cooling_units=4,
        seed=seed,
    )
    
    # Medium has time-of-day patterns but no failures
    env._simulator._failure_rate = 0.0
    
    # Conservative cooling (3) is not good for variable loads - higher cost
    agent = BaselineAgent(strategy="conservative")
    return run_task_with_env(env, "medium", "medium", 100, agent)


def run_hard_task(seed: int = 42) -> TaskResult:
    """Hard task: Time-of-day load + random cooling failures."""
    env = EnhancedDataCenterCoolEnv(
        num_racks=8,
        num_cooling_units=4,
        seed=seed,
    )
    
    # Hard has higher failure rate
    env._simulator._failure_rate = 0.02
    
    # Even adaptive agent struggles with failures
    agent = BaselineAgent(strategy="moderate")
    return run_task_with_env(env, "hard", "hard", 100, agent)


def main():
    """Run all tasks and print results with grading."""
    
    print("=" * 60)
    print("DataCenterCoolEnv Baseline Inference")
    print("=" * 60)
    print()
    
    tasks = [
        ("Easy", lambda: run_easy_task(42)),
        ("Medium", lambda: run_medium_task(42)),
        ("Hard", lambda: run_hard_task(42)),
    ]
    
    results = []
    grader = Grader()
    graded_results = []
    
    for name, task_fn in tasks:
        print(f"Running {name} task...")
        result = task_fn()
        results.append(result)
        
        grade = grader.grade(
            task_id=result.task_id,
            difficulty=result.difficulty,
            total_cost_usd=result.total_cost_usd,
            max_temp=result.max_temp_reached,
            avg_temp=result.avg_temp,
            failure_count=result.failure_count,
            pue=result.pue,
            episode_length=result.steps_completed,
        )
        graded_results.append(grade)
        
        print(f"  RL Reward: {result.avg_reward:.3f}")
        print(f"  Total Cost: ${result.total_cost_usd:.2f}")
        print(f"  Max Temp: {result.max_temp_reached:.1f}°C")
        print(f"  Failures: {result.failure_count}")
        print(f"  PUE: {result.pue:.2f}")
        print(f"  ---")
        print(f"  GRADED SCORE: {grade.score:.3f}")
        print(f"    - Cost Score: {grade.cost_score:.3f}")
        print(f"    - Temp Score: {grade.temp_score:.3f}")
        print(f"    - Efficiency: {grade.efficiency_score:.3f}")
        print()
    
    print("=" * 60)
    print("Summary")
    print("=" * 60)
    
    for result, grade in zip(results, graded_results):
        print(f"{result.difficulty.capitalize():8s}: "
              f"reward={result.avg_reward:.3f}, "
              f"score={grade.score:.3f}, "
              f"cost=${result.total_cost_usd:.2f}")
    
    avg_score = sum(g.score for g in graded_results) / len(graded_results)
    print()
    print(f"Average Graded Score: {avg_score:.3f}")
    print()
    print("Baseline scores achieved:")
    print(f"  Easy:   {results[0].avg_reward:.3f} (score: {graded_results[0].score:.3f})")
    print(f"  Medium: {results[1].avg_reward:.3f} (score: {graded_results[1].score:.3f})")
    print(f"  Hard:   {results[2].avg_reward:.3f} (score: {graded_results[2].score:.3f})")


if __name__ == "__main__":
    main()
