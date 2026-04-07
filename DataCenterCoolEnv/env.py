"""
Enhanced DataCenterCoolEnv - OpenEnv-compatible data center cooling optimization.

Features:
- Hot/cold aisle configuration
- Multiple cooling unit types
- Time-of-day load variation
- Cooling unit failure scenarios
- Cost optimization in USD
- PUE tracking
"""

from __future__ import annotations

import uuid
from typing import Any, Optional

from openenv.core.env_server import Action, Observation, State
from pydantic import BaseModel, Field

from simulator import EnhancedDataCenterSimulator
from reward import compute_reward, compute_pue, compute_episode_summary


class CoolingAction(Action):
    """Action for controlling cooling units."""

    cooling_levels: list[int] = Field(
        default_factory=lambda: [5, 5, 5, 5],
        description="Cooling level per unit (0-10)",
    )

    def model_post_init(self, __context: Any) -> None:
        if self.cooling_levels is None:
            self.cooling_levels = [5, 5, 5, 5]
        for i in range(len(self.cooling_levels)):
            self.cooling_levels[i] = max(0, min(10, self.cooling_levels[i]))


class CoolObservation(Observation):
    """Observation from the Enhanced DataCenterCool environment."""

    rack_temps: list[float] = Field(
        default_factory=list,
        description="Temperature per rack (°C)",
    )
    rack_loads: list[float] = Field(
        default_factory=list,
        description="Server load percentage per rack",
    )
    rack_power: list[float] = Field(
        default_factory=list,
        description="Power draw per rack (W)",
    )
    cooling_levels: list[float] = Field(
        default_factory=list,
        description="Current cooling level per unit",
    )
    cooling_capacities: list[float] = Field(
        default_factory=list,
        description="Cooling capacity per unit",
    )
    cooling_failures: list[bool] = Field(
        default_factory=list,
        description="Cooling unit failure status",
    )
    cooling_failure_reasons: list[str | None] = Field(
        default_factory=list,
        description="Reason for failure if any",
    )
    energy_used_kwh: float = Field(
        default=0.0,
        description="Total energy used (kWh)",
    )
    total_cost_usd: float = Field(
        default=0.0,
        description="Total cost (USD)",
    )
    ambient_temp: float = Field(
        default=30.0,
        description="Ambient temperature (°C)",
    )
    hour_of_day: int = Field(
        default=9,
        description="Hour of day (0-23)",
    )
    season: str = Field(
        default="summer",
        description="Current season",
    )
    time_step: int = Field(
        default=0,
        description="Current time step",
    )
    steps_remaining: int = Field(
        default=144,
        description="Steps remaining (144 = 24 hours)",
    )
    episode_id: str = Field(
        default="",
        description="Unique episode identifier",
    )


class CoolState(State):
    """State for the Enhanced DataCenterCool environment."""

    total_energy_kwh: float = Field(
        default=0.0,
        description="Total energy used (kWh)",
    )
    total_cost_usd: float = Field(
        default=0.0,
        description="Total cost (USD)",
    )
    max_temp_reached: float = Field(
        default=20.0,
        description="Maximum temperature reached",
    )
    failure_count: int = Field(
        default=0,
        description="Number of failures",
    )
    temp_history: list[float] = Field(
        default_factory=list,
        description="Temperature history",
    )


class EnhancedDataCenterCoolEnv:
    """
    Enhanced Data Center Cooling Optimization Environment.

    Realistic simulation with:
    - 8 server racks in hot/cold aisle config
    - 4 cooling units (2 CRAC + 2 in-row)
    - Time-of-day load variation
    - Cooling unit failure scenarios
    - Cost optimization in USD
    - PUE tracking

    Observation Space:
        - rack_temps: list[float] - Temperature per rack (°C)
        - rack_loads: list[float] - Server load per rack (%)
        - rack_power: list[float] - Power draw per rack (W)
        - cooling_levels: list[float] - Cooling level per unit
        - cooling_failures: list[bool] - Failure status
        - energy_used_kwh: float - Total kWh used
        - total_cost_usd: float - Total cost in USD
        - ambient_temp: float - Outside temperature
        - hour_of_day: int - Current hour (0-23)
        - season: str - Current season
        - steps_remaining: int - Steps left (144 = 24hr)

    Action Space:
        - cooling_levels: list[int] - Set cooling per unit (0-10)

    Reward Structure:
        - Cost penalty: -cost / baseline
        - Temp penalty: -0.15 per rack >30°C
        - Critical penalty: -0.5 per rack >35°C
        - Failure penalty: -0.3 per failed unit
        - Optimal bonus: +0.05 per rack in 20-24°C
    """

    MAX_STEPS = 144
    BASELINE_COST = 0.02
    MAX_TEMP_THRESHOLD = 30.0
    CRITICAL_TEMP_THRESHOLD = 35.0

    def __init__(
        self,
        num_racks: int = 8,
        num_zones: int = 4,
        num_cooling_units: int = 4,
        seed: Optional[int] = None,
    ):
        self._num_racks = num_racks
        self._num_zones = num_zones
        self._num_cooling_units = num_cooling_units
        
        self._simulator = EnhancedDataCenterSimulator(
            num_racks=num_racks,
            num_zones=num_zones,
            num_cooling_units=num_cooling_units,
            seed=seed,
        )
        
        self._state = CoolState()
        self._reset_count = 0
        self._prev_energy = 0.0
        self._prev_cost = 0.0

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        **kwargs: Any,
    ) -> CoolObservation:
        ep_id = episode_id or str(uuid.uuid4())
        
        obs_dict = self._simulator.reset(seed=seed)
        
        self._state = CoolState(
            episode_id=ep_id,
            step_count=0,
            total_energy_kwh=0.0,
            total_cost_usd=0.0,
            max_temp_reached=max(obs_dict["rack_temps"]),
            failure_count=0,
            temp_history=obs_dict["rack_temps"].copy(),
        )
        
        self._prev_energy = obs_dict["energy_used_kwh"]
        self._prev_cost = obs_dict["total_cost_usd"]
        self._reset_count += 1

        return CoolObservation(
            done=False,
            reward=0.0,
            metadata={},
            rack_temps=obs_dict["rack_temps"],
            rack_loads=obs_dict["rack_loads"],
            rack_power=obs_dict["rack_power"],
            cooling_levels=obs_dict["cooling_levels"],
            cooling_capacities=obs_dict["cooling_capacities"],
            cooling_failures=obs_dict["cooling_failures"],
            cooling_failure_reasons=obs_dict["cooling_failure_reasons"],
            energy_used_kwh=obs_dict["energy_used_kwh"],
            total_cost_usd=obs_dict["total_cost_usd"],
            ambient_temp=obs_dict["ambient_temp"],
            hour_of_day=obs_dict["hour_of_day"],
            season=obs_dict["season"],
            time_step=obs_dict["time_step"],
            steps_remaining=self.MAX_STEPS,
            episode_id=str(ep_id),
        )

    def step(
        self,
        action: Action,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> CoolObservation:
        self._state.step_count += 1

        action_dict = action.model_dump() if hasattr(action, 'model_dump') else dict(action)
        cooling_levels = action_dict.get("cooling_levels", [5] * self._num_cooling_units)

        obs_dict = self._simulator.step({"cooling_levels": cooling_levels})
        
        step_energy = obs_dict["energy_used_kwh"] - self._prev_energy
        step_cost = obs_dict["total_cost_usd"] - self._prev_cost
        
        self._prev_energy = obs_dict["energy_used_kwh"]
        self._prev_cost = obs_dict["total_cost_usd"]
        
        reward, reward_info = compute_reward(
            step_energy_kwh=step_energy,
            step_cost_usd=step_cost,
            rack_temps=obs_dict["rack_temps"],
            cooling_failures=obs_dict["cooling_failures"],
            max_temp_threshold=self.MAX_TEMP_THRESHOLD,
            critical_temp_threshold=self.CRITICAL_TEMP_THRESHOLD,
            baseline_cost_per_step=self.BASELINE_COST,
        )
        
        self._state.total_energy_kwh = obs_dict["energy_used_kwh"]
        self._state.total_cost_usd = obs_dict["total_cost_usd"]
        self._state.max_temp_reached = max(
            self._state.max_temp_reached,
            max(obs_dict["rack_temps"]),
        )
        self._state.temp_history.extend(obs_dict["rack_temps"])
        
        failures_this_step = sum(obs_dict["cooling_failures"])
        self._state.failure_count += failures_this_step

        done = self._state.step_count >= self.MAX_STEPS

        it_energy = sum(obs_dict["rack_power"]) * self._state.step_count / 1000.0
        facility_energy = self._state.total_energy_kwh
        pue_value = compute_pue(facility_energy, it_energy) if it_energy > 0 else 1.0
        
        info = {
            **reward_info,
            "step": self._state.step_count,
            "pue": pue_value,
        }

        return CoolObservation(
            done=done,
            reward=reward,
            metadata=info,
            rack_temps=obs_dict["rack_temps"],
            rack_loads=obs_dict["rack_loads"],
            rack_power=obs_dict["rack_power"],
            cooling_levels=obs_dict["cooling_levels"],
            cooling_capacities=obs_dict["cooling_capacities"],
            cooling_failures=obs_dict["cooling_failures"],
            cooling_failure_reasons=obs_dict["cooling_failure_reasons"],
            energy_used_kwh=obs_dict["energy_used_kwh"],
            total_cost_usd=obs_dict["total_cost_usd"],
            ambient_temp=obs_dict["ambient_temp"],
            hour_of_day=obs_dict["hour_of_day"],
            season=obs_dict["season"],
            time_step=obs_dict["time_step"],
            steps_remaining=self.MAX_STEPS - self._state.step_count,
            episode_id=str(self._state.episode_id or ""),
        )

    def close(self) -> None:
        pass

    @property
    def state(self) -> State:
        return self._state
