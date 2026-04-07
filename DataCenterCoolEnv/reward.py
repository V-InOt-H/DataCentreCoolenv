"""
Reward calculation for Enhanced DataCenterCoolEnv.

Features:
- Energy cost optimization (electricity costs)
- Temperature threshold violations
- Cooling unit failure handling
- PUE (Power Usage Effectiveness) metric
- SLA compliance bonus
"""

from __future__ import annotations


def compute_reward(
    step_energy_kwh: float,
    step_cost_usd: float,
    rack_temps: list[float],
    cooling_failures: list[bool],
    max_temp_threshold: float = 30.0,
    critical_temp_threshold: float = 35.0,
    baseline_cost_per_step: float = 1.0,
) -> tuple[float, dict]:
    """
    Compute reward for the enhanced data center cooling task.

    Reward structure:
    - Cost efficiency: negative cost per step
    - Temperature penalty: for violations
    - Failure penalty: for cooling unit failures
    - SLA bonus: bonus for keeping all temps in safe range
    - PUE tracking: overall efficiency metric

    Args:
        step_energy_kwh: Energy used this step (kWh)
        step_cost_usd: Cost this step (USD)
        rack_temps: List of rack temperatures
        cooling_failures: List of cooling unit failure status
        max_temp_threshold: Safe operating temperature (°C)
        critical_temp_threshold: Critical temperature (°C)
        baseline_cost_per_step: Baseline cost for normalization

    Returns:
        Tuple of (reward, info_dict)
    """
    cost_penalty = step_cost_usd / baseline_cost_per_step
    
    temp_violations = 0
    critical_violations = 0
    optimal_count = 0
    
    for temp in rack_temps:
        if temp > critical_temp_threshold:
            critical_violations += 1
            temp_violations += 3
        elif temp > max_temp_threshold:
            temp_violations += 1
        elif 18.0 <= temp <= 26.0:
            optimal_count += 1
    
    num_failures = sum(cooling_failures)
    
    temp_penalty = temp_violations * 0.15
    critical_penalty = critical_violations * 0.5
    failure_penalty = num_failures * 0.5
    optimal_bonus = optimal_count * 0.08
    
    # Cost has bigger impact on reward
    reward = optimal_bonus - (cost_penalty * 2) - temp_penalty - critical_penalty - failure_penalty
    
    reward = max(-1.0, min(1.0, reward))
    
    info = {
        "step_energy_kwh": step_energy_kwh,
        "step_cost_usd": step_cost_usd,
        "cost_penalty": cost_penalty,
        "temp_violations": temp_violations,
        "critical_violations": critical_violations,
        "cooling_failures": num_failures,
        "optimal_count": optimal_count,
        "temp_penalty": temp_penalty,
        "critical_penalty": critical_penalty,
        "failure_penalty": failure_penalty,
        "optimal_bonus": optimal_bonus,
    }
    
    return reward, info


def compute_pue(
    total_facility_energy_kwh: float,
    total_it_energy_kwh: float,
) -> float:
    """
    Compute Power Usage Effectiveness (PUE).
    
    PUE = Total Facility Energy / IT Equipment Energy
    Ideal PUE = 1.0 (all energy goes to computing)
    Typical PUE = 1.5 - 2.0
    
    Args:
        total_facility_energy_kwh: Total energy to facility
        total_it_energy_kwh: Energy to IT equipment
    
    Returns:
        PUE value
    """
    if total_it_energy_kwh <= 0:
        return 1.0
    
    return total_facility_energy_kwh / total_it_energy_kwh


def compute_episode_summary(
    total_cost: float,
    total_energy_kwh: float,
    max_temp_reached: float,
    avg_temp: float,
    failure_count: int,
    episode_length: int,
) -> tuple[float, dict]:
    """
    Compute episode summary metrics.
    
    Args:
        total_cost: Total USD cost
        total_energy_kwh: Total energy used
        max_temp_reached: Maximum temperature
        avg_temp: Average temperature
        failure_count: Number of failures
        episode_length: Steps in episode
    
    Returns:
        Tuple of (episode_score, info_dict)
    """
    cost_score = -total_cost / episode_length
    
    temp_score = 0.0
    if max_temp_reached > 35.0:
        temp_score = -1.0
    elif max_temp_reached > 30.0:
        temp_score = -0.5
    
    if avg_temp >= 20.0 and avg_temp <= 24.0:
        temp_score += 0.3
    
    failure_penalty = failure_count * 0.2
    
    score = cost_score + temp_score - failure_penalty
    
    info = {
        "total_cost_usd": total_cost,
        "total_energy_kwh": total_energy_kwh,
        "max_temp_reached": max_temp_reached,
        "avg_temp": avg_temp,
        "failure_count": failure_count,
        "episode_length": episode_length,
        "cost_score": cost_score,
        "temp_score": temp_score,
        "failure_penalty": failure_penalty,
    }
    
    return score, info
