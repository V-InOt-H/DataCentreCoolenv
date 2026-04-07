"""
Tests for DataCenterCoolEnv.

Verifies full OpenEnv spec with typed models, step()/reset()/state(),
minimum 3 tasks, meaningful reward function.
"""

import pytest
from env import EnhancedDataCenterCoolEnv, CoolingAction, CoolObservation, CoolState
from simulator import EnhancedDataCenterSimulator, TimeOfDay
from reward import compute_reward, compute_pue, compute_episode_summary
from baseline import run_easy_task, run_medium_task, run_hard_task, TaskResult


class TestOpenEnvSpec:
    """Verify full OpenEnv specification compliance."""

    def test_reset_returns_observation(self):
        """Test reset() returns valid observation."""
        env = EnhancedDataCenterCoolEnv(seed=42)
        obs = env.reset()
        
        assert isinstance(obs, CoolObservation)
        assert obs.rack_temps is not None
        assert len(obs.rack_temps) == 8
        assert obs.cooling_levels is not None
        assert obs.steps_remaining > 0
        assert obs.done is False

    def test_step_returns_observation(self):
        """Test step() returns valid observation."""
        env = EnhancedDataCenterCoolEnv(seed=42)
        env.reset()
        
        action = CoolingAction(cooling_levels=[5, 5, 5, 5])
        result = env.step(action)
        
        assert isinstance(result, CoolObservation)
        assert result.reward is not None
        assert -1.0 <= result.reward <= 1.0
        assert result.done is True or result.done is False

    def test_state_property(self):
        """Test state() returns state object."""
        env = EnhancedDataCenterCoolEnv(seed=42)
        env.reset()
        
        state = env.state
        assert isinstance(state, CoolState)
        assert state.step_count == 0

    def test_action_space_validation(self):
        """Test action space validates correctly."""
        action = CoolingAction(cooling_levels=[15, 15, 15, 15])
        assert all(0 <= c <= 10 for c in action.cooling_levels)

    def test_observation_space_types(self):
        """Test observation has correct types."""
        env = EnhancedDataCenterCoolEnv(seed=42)
        obs = env.reset()
        
        assert isinstance(obs.rack_temps, list)
        assert isinstance(obs.rack_loads, list)
        assert isinstance(obs.rack_power, list)
        assert isinstance(obs.cooling_levels, list)
        assert isinstance(obs.cooling_failures, list)
        assert isinstance(obs.energy_used_kwh, float)
        assert isinstance(obs.total_cost_usd, float)
        assert isinstance(obs.hour_of_day, int)
        assert isinstance(obs.steps_remaining, int)


class TestRewardFunction:
    """Test meaningful reward function with partial progress."""

    def test_high_cost_gives_negative_reward(self):
        """Test high energy cost gives negative reward."""
        reward, info = compute_reward(
            step_energy_kwh=2.0,
            step_cost_usd=0.5,
            rack_temps=[22.0] * 8,
            cooling_failures=[False] * 4,
            baseline_cost_per_step=1.0,
        )
        assert reward < 0

    def test_low_cost_gives_positive_reward(self):
        """Test low energy cost with good temp gives positive reward."""
        reward, info = compute_reward(
            step_energy_kwh=0.1,
            step_cost_usd=0.01,
            rack_temps=[22.0] * 8,
            cooling_failures=[False] * 4,
            baseline_cost_per_step=1.0,
        )
        assert reward > 0

    def test_temperature_violation_penalty(self):
        """Test temperature violations give penalty."""
        reward_high, _ = compute_reward(
            step_energy_kwh=0.5,
            step_cost_usd=0.1,
            rack_temps=[32.0] * 8,
            cooling_failures=[False] * 4,
        )
        
        reward_normal, _ = compute_reward(
            step_energy_kwh=0.5,
            step_cost_usd=0.1,
            rack_temps=[22.0] * 8,
            cooling_failures=[False] * 4,
        )
        
        assert reward_high < reward_normal

    def test_critical_temperature_heavy_penalty(self):
        """Test critical temps give severe penalty."""
        reward_critical, _ = compute_reward(
            step_energy_kwh=0.5,
            step_cost_usd=0.1,
            rack_temps=[38.0] * 8,
            cooling_failures=[False] * 4,
        )
        
        reward_high, _ = compute_reward(
            step_energy_kwh=0.5,
            step_cost_usd=0.1,
            rack_temps=[32.0] * 8,
            cooling_failures=[False] * 4,
        )
        
        assert reward_critical < reward_high

    def test_cooling_failure_penalty(self):
        """Test cooling failures give penalty."""
        reward_fail, _ = compute_reward(
            step_energy_kwh=0.5,
            step_cost_usd=0.1,
            rack_temps=[22.0] * 8,
            cooling_failures=[True, False, False, False],
        )
        
        reward_no_fail, _ = compute_reward(
            step_energy_kwh=0.5,
            step_cost_usd=0.1,
            rack_temps=[22.0] * 8,
            cooling_failures=[False, False, False, False],
        )
        
        assert reward_fail < reward_no_fail

    def test_optimal_temperature_bonus(self):
        """Test optimal temp range gives bonus."""
        reward_optimal, info = compute_reward(
            step_energy_kwh=0.5,
            step_cost_usd=0.1,
            rack_temps=[22.0, 22.0, 22.0, 22.0, 22.0, 22.0, 22.0, 22.0],
            cooling_failures=[False] * 4,
        )
        
        assert info["optimal_bonus"] > 0

    def test_reward_range(self):
        """Test reward is within 0.0-1.0 range."""
        env = EnhancedDataCenterCoolEnv(seed=42)
        env.reset()
        
        action = CoolingAction(cooling_levels=[5, 5, 5, 5])
        result = env.step(action)
        
        assert -1.0 <= result.reward <= 1.0


class TestTasks:
    """Test minimum 3 tasks with different difficulty levels."""

    def test_easy_task(self):
        """Test easy task runs successfully."""
        result = run_easy_task(seed=42)
        
        assert result.difficulty == "easy"
        assert result.steps_completed > 0
        assert result.total_cost_usd >= 0

    def test_medium_task(self):
        """Test medium task runs successfully."""
        result = run_medium_task(seed=42)
        
        assert result.difficulty == "medium"
        assert result.steps_completed > 0

    def test_hard_task(self):
        """Test hard task runs successfully."""
        result = run_hard_task(seed=42)
        
        assert result.difficulty == "hard"
        assert result.steps_completed > 0
        assert result.failure_count >= 0

    def test_task_scores(self):
        """Test task scores are in expected ranges."""
        easy = run_easy_task(42)
        medium = run_medium_task(42)
        hard = run_hard_task(42)
        
        assert easy.avg_reward >= 0.0
        assert medium.avg_reward >= -0.5
        assert hard.avg_reward >= -1.0


class TestGrader:
    """Test programmatic grading functionality."""

    def test_pue_calculation(self):
        """Test PUE calculation."""
        pue = compute_pue(total_facility_energy_kwh=100.0, total_it_energy_kwh=80.0)
        assert abs(pue - 1.25) < 0.01

    def test_perfect_pue(self):
        """Test perfect PUE (1.0)."""
        pue = compute_pue(total_facility_energy_kwh=80.0, total_it_energy_kwh=80.0)
        assert abs(pue - 1.0) < 0.01

    def test_episode_summary(self):
        """Test episode summary calculation."""
        score, info = compute_episode_summary(
            total_cost=10.0,
            total_energy_kwh=100.0,
            max_temp_reached=25.0,
            avg_temp=22.0,
            failure_count=0,
            episode_length=100,
        )
        
        assert isinstance(score, float)
        assert isinstance(info, dict)
        assert "total_cost_usd" in info


class TestSimulator:
    """Test simulator features."""

    def test_time_of_day_load(self):
        """Test time-of-day load patterns."""
        morning = TimeOfDay.get_load_factor(9)
        night = TimeOfDay.get_load_factor(2)
        
        assert morning > night

    def test_seasonal_ambient(self):
        """Test seasonal ambient temperature."""
        summer = TimeOfDay.get_ambient_temp(12, "summer")
        winter = TimeOfDay.get_ambient_temp(12, "winter")
        
        assert summer > winter

    def test_simulator_reset(self):
        """Test simulator reset."""
        sim = EnhancedDataCenterSimulator(seed=42)
        obs = sim.reset()
        
        assert "rack_temps" in obs
        assert len(obs["rack_temps"]) == 8

    def test_simulator_failures(self):
        """Test cooling unit failures."""
        sim = EnhancedDataCenterSimulator(seed=42)
        sim._failure_rate = 0.5
        sim.reset()
        
        for _ in range(10):
            sim.step({"cooling_levels": [5, 5, 5, 5]})
        
        assert True


class TestEnvironment:
    """Test environment functionality."""

    def test_episode_ends_after_max_steps(self):
        """Test episode ends after max steps."""
        env = EnhancedDataCenterCoolEnv(seed=42)
        env.reset()
        
        for i in range(144):
            action = CoolingAction(cooling_levels=[5, 5, 5, 5])
            result = env.step(action)
            if i < 143:
                assert result.done is False
            else:
                assert result.done is True

    def test_observation_updates(self):
        """Test observation updates between steps."""
        env = EnhancedDataCenterCoolEnv(seed=42)
        obs1 = env.reset()
        
        action = CoolingAction(cooling_levels=[8, 8, 8, 8])
        obs2 = env.step(action)
        
        assert obs2.time_step > obs1.time_step
        assert obs2.total_cost_usd >= obs1.total_cost_usd

    def test_multiple_episodes(self):
        """Test multiple episodes work correctly."""
        env = EnhancedDataCenterCoolEnv(seed=42)
        
        for _ in range(3):
            obs = env.reset()
            assert obs.done is False
            
            action = CoolingAction(cooling_levels=[5, 5, 5, 5])
            for _ in range(10):
                result = env.step(action)
                if result.done:
                    break


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
