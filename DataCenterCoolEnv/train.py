"""
Training demo for Enhanced DataCenterCoolEnv.

Features time-of-day load patterns, cooling failures, and cost optimization.
"""

from __future__ import annotations

from env import EnhancedDataCenterCoolEnv, CoolingAction


def run_demo(num_steps: int = 50) -> None:
    """Run a demo episode."""
    
    print("=== Enhanced Data Center Cooling RL Demo ===\n")
    
    env = EnhancedDataCenterCoolEnv(num_racks=8, num_cooling_units=4, seed=42)
    obs = env.reset()
    
    print(f"Initial state:")
    print(f"  Time: hour {obs.hour_of_day}, season {obs.season}")
    print(f"  Rack temps: {[f'{t:.1f}' for t in obs.rack_temps]}")
    print(f"  Server loads: {[f'{l:.0f}%' for l in obs.rack_loads]}")
    print(f"  Cooling levels: {obs.cooling_levels}")
    print(f"  Cooling failures: {obs.cooling_failures}")
    print(f"  Ambient temp: {obs.ambient_temp:.1f}°C")
    print(f"  Total cost: ${obs.total_cost_usd:.2f}")
    print()
    
    total_reward = 0.0
    
    for step in range(num_steps):
        action = CoolingAction(cooling_levels=[6, 6, 6, 6])
        result = env.step(action)
        
        total_reward += result.reward
        
        if step % 10 == 9:
            print(f"Step {step + 1}:")
            print(f"  Temps: {[f'{t:.1f}' for t in result.rack_temps[:4]]}...")
            print(f"  Cost: ${result.total_cost_usd:.2f}, Hour: {result.hour_of_day}")
            print(f"  Reward: {result.reward:.3f}, Failures: {sum(result.cooling_failures)}")
            print(f"  PUE: {result.metadata.get('pue', 'N/A'):.2f}")
            print()
        
        if result.done:
            break
    
    print(f"=== Episode Summary ===")
    print(f"Steps: {num_steps}")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Total cost: ${result.total_cost_usd:.2f}")
    print(f"Max temp: {max(result.rack_temps):.1f}°C")
    print(f"Final PUE: {result.metadata.get('pue', 'N/A'):.2f}")


def compare_strategies() -> None:
    """Compare different cooling strategies."""
    
    print("\n=== Strategy Comparison ===\n")
    
    strategies = {
        "Conservative (3)": [3, 3, 3, 3],
        "Moderate (5)": [5, 5, 5, 5],
        "Aggressive (8)": [8, 8, 8, 8],
        "Mixed [3,5,7,9]": [3, 5, 7, 9],
    }
    
    for name, cooling in strategies.items():
        env = EnhancedDataCenterCoolEnv(num_racks=8, num_cooling_units=4, seed=42)
        obs = env.reset()
        
        total_reward = 0.0
        max_temp = 0.0
        
        for step in range(50):
            action = CoolingAction(cooling_levels=cooling)
            result = env.step(action)
            total_reward += result.reward
            max_temp = max(max_temp, max(result.rack_temps))
            
            if result.done:
                break
        
        avg_temp = sum(result.rack_temps) / len(result.rack_temps)
        
        print(f"{name}:")
        print(f"  Total reward: {total_reward:.2f}")
        print(f"  Final avg temp: {avg_temp:.1f}°C")
        print(f"  Max temp: {max_temp:.1f}°C")
        print(f"  Total cost: ${result.total_cost_usd:.2f}")
        print(f"  Failures: {sum(result.cooling_failures)}")
        print()


def test_with_failures() -> None:
    """Test with cooling unit failures."""
    
    print("\n=== Test with Failures ===\n")
    
    env = EnhancedDataCenterCoolEnv(num_racks=8, num_cooling_units=4, seed=123)
    obs = env.reset()
    
    print("Running with high failure rate...")
    
    for step in range(100):
        action = CoolingAction(cooling_levels=[7, 7, 7, 7])
        result = env.step(action)
        
        if sum(result.cooling_failures) > 0:
            print(f"Step {step + 1}: FAILURE!")
            print(f"  Failed units: {result.cooling_failures}")
            print(f"  Temps: {[f'{t:.1f}' for t in result.rack_temps]}")
            print(f"  Reward: {result.reward:.3f}")
        
        if result.done:
            break
    
    print(f"\nEpisode ended:")
    print(f"  Total cost: ${result.total_cost_usd:.2f}")
    print(f"  Max temp: {max(result.rack_temps):.1f}°C")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Enhanced cooling demo")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--failures", action="store_true")
    
    args = parser.parse_args()
    
    if args.compare:
        compare_strategies()
    elif args.failures:
        test_with_failures()
    else:
        run_demo(args.steps)


if __name__ == "__main__":
    main()
