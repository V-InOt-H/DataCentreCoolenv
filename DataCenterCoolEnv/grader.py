"""
Grader module for DataCenterCoolEnv.

Provides task grading based on multiple metrics with scores 0.0-1.0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class GradedTask:
    """Result of grading a task."""

    task_id: str
    difficulty: str
    score: float
    cost_score: float
    temp_score: float
    efficiency_score: float
    details: dict


def grade_task(
    task_id: str,
    difficulty: str,
    total_cost_usd: float,
    max_temp: float,
    avg_temp: float,
    failure_count: int,
    pue: float,
    episode_length: int,
    baseline_cost_easy: float = 0.5,
    baseline_cost_medium: float = 1.0,
    baseline_cost_hard: float = 1.5,
) -> GradedTask:
    """
    Grade a task based on multiple metrics.
    
    Returns a score between 0.0 and 1.0 based on:
    - Cost efficiency (lower cost = better)
    - Temperature compliance (all temps < threshold)
    - Reliability (fewer failures = better)
    - PUE efficiency (lower = better)
    
    Args:
        task_id: Task identifier
        difficulty: easy/medium/hard
        total_cost_usd: Total electricity cost
        max_temp: Maximum temperature reached
        avg_temp: Average temperature
        failure_count: Number of cooling failures
        pue: Power Usage Effectiveness
        episode_length: Number of steps
    
    Returns:
        GradedTask with scores
    """
    baseline_costs = {
        "easy": baseline_cost_easy,
        "medium": baseline_cost_medium,
        "hard": baseline_cost_hard,
    }
    
    baseline = baseline_costs.get(difficulty, 1.0)
    
    # Easy: prioritize temp, harder for medium/hard
    # Medium: moderate weights
    # Hard: prioritize cost and reliability (failures)
    if difficulty == "easy":
        cost_weight, temp_weight, reliability_weight = 0.2, 0.6, 0.2
    elif difficulty == "medium":
        cost_weight, temp_weight, reliability_weight = 0.4, 0.3, 0.3
    else:  # hard
        cost_weight, temp_weight, reliability_weight = 0.5, 0.2, 0.3
    
    # Cost score: how well did we minimize cost relative to baseline
    cost_ratio = total_cost_usd / baseline
    if difficulty == "easy":
        if cost_ratio < 0.5:
            cost_score = 1.0
        elif cost_ratio < 1.0:
            cost_score = 0.8
        elif cost_ratio < 1.5:
            cost_score = 0.5
        elif cost_ratio < 2.0:
            cost_score = 0.3
        else:
            cost_score = 0.1
    elif difficulty == "medium":
        if cost_ratio < 0.5:
            cost_score = 1.0
        elif cost_ratio < 1.0:
            cost_score = 0.7
        elif cost_ratio < 1.5:
            cost_score = 0.4
        elif cost_ratio < 2.0:
            cost_score = 0.2
        else:
            cost_score = 0.0
    else:  # hard
        if cost_ratio < 0.3:
            cost_score = 1.0
        elif cost_ratio < 0.6:
            cost_score = 0.7
        elif cost_ratio < 1.0:
            cost_score = 0.4
        elif cost_ratio < 1.5:
            cost_score = 0.2
        else:
            cost_score = 0.0
    
    if max_temp > 35.0:
        temp_score = 0.0
    elif max_temp > 30.0:
        temp_score = 0.3
    elif max_temp > 28.0:
        temp_score = 0.6
    elif max_temp > 24.0:
        temp_score = 0.8
    else:
        temp_score = 1.0
    
    max_allowed_failures = {
        "easy": 0,
        "medium": 0,
        "hard": 5,
    }
    
    max_failures = max_allowed_failures.get(difficulty, 10)
    reliability_score = max(0.0, 1.0 - (failure_count / (max_failures + 1)))
    
    if pue < 1.2:
        efficiency_score = 1.0
    elif pue < 1.5:
        efficiency_score = 0.8
    elif pue < 2.0:
        efficiency_score = 0.6
    elif pue < 3.0:
        efficiency_score = 0.4
    else:
        efficiency_score = 0.2
    
    overall_score = (
        cost_score * cost_weight +
        temp_score * temp_weight +
        reliability_score * reliability_weight +
        efficiency_score * 0.1
    )
    
    return GradedTask(
        task_id=task_id,
        difficulty=difficulty,
        score=overall_score,
        cost_score=cost_score,
        temp_score=temp_score,
        efficiency_score=efficiency_score,
        details={
            "total_cost_usd": total_cost_usd,
            "max_temp": max_temp,
            "avg_temp": avg_temp,
            "failure_count": failure_count,
            "pue": pue,
            "episode_length": episode_length,
        },
    )


def grade_baseline_results(results: list) -> dict:
    """Grade multiple baseline task results."""
    graded = []
    
    for result in results:
        grade = grade_task(
            task_id=result.task_id,
            difficulty=result.difficulty,
            total_cost_usd=result.total_cost_usd,
            max_temp=result.max_temp_reached,
            avg_temp=result.avg_temp,
            failure_count=result.failure_count,
            pue=result.pue,
            episode_length=result.steps_completed,
        )
        graded.append(grade)
    
    return {
        "tasks": [
            {
                "task_id": g.task_id,
                "difficulty": g.difficulty,
                "score": g.score,
                "cost_score": g.cost_score,
                "temp_score": g.temp_score,
                "efficiency_score": g.efficiency_score,
            }
            for g in graded
        ],
        "average_score": sum(g.score for g in graded) / len(graded),
    }


class Grader:
    """Programmatic grader for DataCenterCoolEnv tasks."""
    
    def __init__(
        self,
        baseline_cost_easy: float = 0.5,
        baseline_cost_medium: float = 1.0,
        baseline_cost_hard: float = 1.5,
    ):
        self.baseline_cost_easy = baseline_cost_easy
        self.baseline_cost_medium = baseline_cost_medium
        self.baseline_cost_hard = baseline_cost_hard
    
    def grade(
        self,
        task_id: str,
        difficulty: str,
        total_cost_usd: float,
        max_temp: float,
        avg_temp: float,
        failure_count: int,
        pue: float,
        episode_length: int,
    ) -> 'GradedTask':
        return grade_task(
            task_id=task_id,
            difficulty=difficulty,
            total_cost_usd=total_cost_usd,
            max_temp=max_temp,
            avg_temp=avg_temp,
            failure_count=failure_count,
            pue=pue,
            episode_length=episode_length,
            baseline_cost_easy=self.baseline_cost_easy,
            baseline_cost_medium=self.baseline_cost_medium,
            baseline_cost_hard=self.baseline_cost_hard,
        )


__all__ = [
    "GradedTask",
    "Grader",
    "grade_task",
    "grade_baseline_results",
]
