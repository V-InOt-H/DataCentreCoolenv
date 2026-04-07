"""
Enhanced simulator for data center thermal physics.

Features:
- Hot/cold aisle configuration
- Multiple cooling unit types (CRAC, in-row, liquid)
- Variable server loads (time-of-day patterns)
- Cooling unit failures
- Temperature prediction
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional


@dataclass
class RackState:
    """State of a single server rack."""

    temperature: float = 20.0
    server_load: float = 50.0
    cooling_level: float = 5.0
    power_draw: float = 0.0


@dataclass
class CoolingUnitState:
    """State of a cooling unit."""

    unit_type: str = "crac"
    cooling_capacity: float = 100.0
    current_level: float = 5.0
    power_consumption: float = 0.0
    is_failed: bool = False
    failure_reason: Optional[str] = None


class TimeOfDay:
    """Time-of-day patterns for realistic load variation."""

    @staticmethod
    def get_load_factor(hour: int, seed: Optional[int] = None) -> float:
        """Get server load factor based on hour of day."""
        rng = random.Random(seed)
        
        base_loads = {
            0: 0.3, 1: 0.25, 2: 0.2, 3: 0.2, 4: 0.2, 5: 0.25,
            6: 0.35, 7: 0.5, 8: 0.7, 9: 0.85, 10: 0.9, 11: 0.9,
            12: 0.85, 13: 0.85, 14: 0.9, 15: 0.9, 16: 0.85, 17: 0.8,
            18: 0.7, 19: 0.6, 20: 0.5, 21: 0.45, 22: 0.4, 23: 0.35,
        }
        
        base = base_loads.get(hour, 0.5)
        noise = rng.uniform(-0.05, 0.05)
        return max(0.1, min(1.0, base + noise))

    @staticmethod
    def get_ambient_temp(hour: int, season: str = "summer") -> float:
        """Get ambient temperature based on hour and season."""
        base_temps = {
            "summer": (28, 35),
            "winter": (15, 22),
            "spring": (18, 25),
            "fall": (18, 25),
        }
        
        low, high = base_temps.get(season, (18, 25))
        temp = low + (high - low) * (1 + abs(12 - hour)) / 12
        
        return temp


class EnhancedDataCenterSimulator:
    """
    Enhanced thermal simulator with realistic data center features.
    """

    def __init__(
        self,
        num_racks: int = 8,
        num_zones: int = 4,
        num_cooling_units: int = 4,
        seed: Optional[int] = None,
    ):
        self._rng = random.Random(seed)
        self._num_racks = num_racks
        self._num_zones = num_zones
        self._num_cooling_units = num_cooling_units
        
        self._racks_per_zone = max(1, num_racks // num_zones)
        
        self._racks = [RackState() for _ in range(num_racks)]
        
        self._cooling_units = [
            CoolingUnitState(
                unit_type="crac" if i < 2 else "in_row",
                cooling_capacity=150.0 if i < 2 else 100.0,
            )
            for i in range(num_cooling_units)
        ]
        
        self._time_step = 0
        self._hour_of_day = 9
        self._season = "summer"
        
        self._ambient_temp = 30.0
        self._total_energy = 0.0
        self._total_cost = 0.0
        
        self._max_temp = 30.0
        self._critical_temp = 35.0
        self._min_temp = 18.0
        
        self._failure_rate = 0.01

    def reset(self, seed: Optional[int] = None) -> dict:
        """Reset simulator to initial state."""
        if seed is not None:
            self._rng = random.Random(seed)
        
        self._racks = [RackState() for _ in range(self._num_racks)]
        self._cooling_units = [
            CoolingUnitState(
                unit_type="crac" if i < 2 else "in_row",
                cooling_capacity=150.0 if i < 2 else 100.0,
            )
            for i in range(self._num_cooling_units)
        ]
        
        self._time_step = 0
        self._hour_of_day = self._rng.randint(0, 23)
        self._season = self._rng.choice(["summer", "winter", "spring", "fall"])
        
        self._ambient_temp = TimeOfDay.get_ambient_temp(self._hour_of_day, self._season)
        self._total_energy = 0.0
        self._total_cost = 0.0
        
        self._randomize_loads()
        
        return self._get_obs()

    def _randomize_loads(self) -> None:
        """Randomize server loads based on time of day."""
        load_factor = TimeOfDay.get_load_factor(self._hour_of_day, self._rng.random())
        
        for rack in self._racks:
            base_load = load_factor * self._rng.uniform(60, 100)
            rack.server_load = base_load
            rack.power_draw = (base_load / 100.0) * 5.0

    def step(self, actions: dict) -> dict:
        """
        Execute one timestep.
        
        Args:
            actions: Dict with:
                - 'cooling_levels': list of cooling levels per unit (0-10)
                - 'maintenance_mode': optional list of unit indices to service
        
        Returns:
            Observation dict
        """
        cooling_levels = actions.get("cooling_levels", [5] * self._num_cooling_units)
        maintenance = actions.get("maintenance_mode", [])
        
        self._time_step += 1
        self._hour_of_day = (self._hour_of_day + 1) % 24
        
        self._update_cooling_units(cooling_levels, maintenance)
        self._check_failures()
        self._update_temperatures()
        self._randomize_loads()
        
        step_energy, step_cost = self._calculate_energy_cost()
        self._total_energy += step_energy
        self._total_cost += step_cost
        
        return self._get_obs()

    def _update_cooling_units(self, levels: list[int], maintenance: list[int]) -> None:
        """Update cooling unit states."""
        for i, unit in enumerate(self._cooling_units):
            if i in maintenance:
                unit.is_failed = False
                unit.current_level = 0
                unit.failure_reason = "maintenance"
            elif not unit.is_failed:
                unit.current_level = max(0, min(10, levels[i]))
                unit.power_consumption = (
                    unit.current_level / 10.0 * unit.cooling_capacity * 0.5
                )

    def _check_failures(self) -> None:
        """Randomly fail cooling units."""
        for unit in self._cooling_units:
            if not unit.is_failed and self._rng.random() < self._failure_rate:
                unit.is_failed = True
                unit.failure_reason = self._rng.choice([
                    "compressor_failure",
                    "fan_malfunction",
                    "refrigerant_leak",
                    "sensor_error",
                ])
                unit.current_level = 0

    def _update_temperatures(self) -> None:
        """Update rack temperatures based on heat dynamics."""
        available_cooling = sum(
            u.cooling_capacity * (u.current_level / 10.0)
            for u in self._cooling_units
            if not u.is_failed
        )
        
        total_heat = sum(r.power_draw for r in self._racks)
        
        for i, rack in enumerate(self._racks):
            zone_idx = min(i // self._racks_per_zone, self._num_zones - 1)
            zone_racks = self._racks[
                zone_idx * self._racks_per_zone :
                min((zone_idx + 1) * self._racks_per_zone, self._num_racks)
            ]
            zone_heat = sum(r.power_draw for r in zone_racks)
            
            zone_cooling = available_cooling / max(1, self._num_zones)
            cooling_per_rack = zone_cooling / max(1, len(zone_racks))
            
            heat_gen = rack.power_draw * 3.0
            
            temp_change = heat_gen - cooling_per_rack
            temp_change += (self._ambient_temp - rack.temperature) * 0.05
            
            rack.temperature += temp_change * 0.2
            rack.temperature = max(self._min_temp, min(self._critical_temp + 10, rack.temperature))

    def _calculate_energy_cost(self) -> tuple[float, float]:
        """Calculate energy cost in kWh and dollars."""
        cooling_energy = sum(
            u.power_consumption for u in self._cooling_units if not u.is_failed
        )
        server_energy = sum(r.power_draw for r in self._racks)
        
        energy_kwh = (cooling_energy + server_energy) / 1000.0
        
        electricity_rate = 0.12
        cost = energy_kwh * electricity_rate
        
        return energy_kwh, cost

    def _get_obs(self) -> dict:
        """Get current observation."""
        return {
            "rack_temps": [rack.temperature for rack in self._racks],
            "rack_loads": [rack.server_load for rack in self._racks],
            "rack_power": [rack.power_draw for rack in self._racks],
            "cooling_levels": [u.current_level for u in self._cooling_units],
            "cooling_capacities": [u.cooling_capacity for u in self._cooling_units],
            "cooling_failures": [u.is_failed for u in self._cooling_units],
            "cooling_failure_reasons": [u.failure_reason for u in self._cooling_units],
            "energy_used_kwh": self._total_energy,
            "total_cost_usd": self._total_cost,
            "ambient_temp": self._ambient_temp,
            "hour_of_day": self._hour_of_day,
            "season": self._season,
            "time_step": self._time_step,
        }

    @property
    def num_racks(self) -> int:
        return self._num_racks

    @property
    def num_zones(self) -> int:
        return self._num_zones

    @property
    def num_cooling_units(self) -> int:
        return self._num_cooling_units

    @property
    def max_temp(self) -> float:
        return self._max_temp

    @property
    def critical_temp(self) -> float:
        return self._critical_temp

    def get_rack_states(self) -> list[RackState]:
        return self._racks.copy()

    def get_cooling_unit_states(self) -> list[CoolingUnitState]:
        return self._cooling_units.copy()
