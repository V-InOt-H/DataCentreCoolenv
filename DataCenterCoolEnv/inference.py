"""
Inference script for DataCenterCoolEnv.

Uses OpenAI client to run a model against the environment.
Reads API credentials from environment variables.
Produces a reproducible baseline score on all 3 tasks.
"""

import asyncio
import os
import textwrap
from typing import List, Optional

from openai import OpenAI

from env import EnhancedDataCenterCoolEnv, CoolingAction


API_KEY = os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"
MAX_STEPS = 50
TEMPERATURE = 0.7
MAX_TOKENS = 150
SUCCESS_SCORE_THRESHOLD = 0.3


SYSTEM_PROMPT = textwrap.dedent(
    """
    You are controlling a data center cooling system.
    
    The data center has 8 server racks and 4 cooling units.
    Your goal is to optimize cooling to minimize energy costs while keeping temperatures safe.
    
    Current observation includes:
    - rack_temps: list of 8 rack temperatures (°C)
    - rack_loads: list of 8 server loads (%)
    - cooling_levels: list of 4 cooling unit levels (0-10)
    - cooling_failures: list of 4 failure statuses
    - energy_used_kwh: total energy used
    - total_cost_usd: total cost in USD
    - hour_of_day: current hour (0-23)
    
    You need to adjust cooling_levels for each of the 4 cooling units.
    - Higher cooling = more energy cost but lower temperatures
    - Lower cooling = less cost but risk of overheating
    
    Safe temperature range: 18-26°C
    Critical temperature: above 35°C will cause failures
    
    Your response should be a JSON object with cooling_levels for 4 units.
    Example: {"cooling_levels": [5, 5, 5, 5]}
    
    Provide ONLY the JSON, no extra text.
    """
).strip()


def log_start(task: str, env_name: str, model: str) -> None:
    print(f"[START] task={task} env={env_name} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)


def build_prompt(obs: any) -> str:
    """Build user prompt from observation."""
    rack_temps_str = ", ".join(f"{t:.1f}" for t in obs.rack_temps[:4])
    cooling_str = ", ".join(f"{int(c)}" for c in obs.cooling_levels)
    failures_str = ", ".join(str(f) for f in obs.cooling_failures)
    
    return textwrap.dedent(f"""
    Current state:
    - Rack temperatures (first 4): [{rack_temps_str}] °C
    - Cooling levels: [{cooling_str}] (0-10)
    - Cooling failures: [{failures_str}]
    - Hour of day: {obs.hour_of_day}
    - Total cost: ${obs.total_cost_usd:.2f}
    - Steps remaining: {obs.steps_remaining}
    
    Respond with JSON for cooling_levels (4 values, each 0-10):
    {{"cooling_levels": [X, X, X, X]}}
    """)


def parse_action(response: str) -> List[int]:
    """Parse JSON response to extract cooling levels."""
    import json
    
    try:
        data = json.loads(response.strip())
        levels = data.get("cooling_levels", [5, 5, 5, 5])
        return [max(0, min(10, int(x))) for x in levels]
    except:
        return [5, 5, 5, 5]


def run_task(client: OpenAI, task_id: str, difficulty: str, max_steps: int = 50) -> dict:
    """Run inference on a single task."""
    
    env = EnhancedDataCenterCoolEnv(
        num_racks=8,
        num_cooling_units=4,
        seed=42,
    )
    
    if difficulty == "easy":
        env._simulator._failure_rate = 0.0
    elif difficulty == "medium":
        env._simulator._failure_rate = 0.0
    else:  # hard
        env._simulator._failure_rate = 0.01
    
    log_start(task_id, "DataCenterCoolEnv", MODEL_NAME)
    
    obs = env.reset()
    rewards = []
    all_actions = []
    
    for step in range(max_steps):
        user_prompt = build_prompt(obs)
        
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
            )
            
            response_text = response.choices[0].message.content
            cooling_levels = parse_action(response_text)
            
        except Exception as e:
            cooling_levels = [5, 5, 5, 5]
        
        action_str = f"cooling({','.join(map(str, cooling_levels))})"
        
        action = CoolingAction(cooling_levels=cooling_levels)
        result = env.step(action)
        
        rewards.append(result.reward)
        all_actions.append(cooling_levels)
        
        log_step(
            step=step + 1,
            action=action_str,
            reward=result.reward,
            done=result.done,
            error=None,
        )
        
        if result.done:
            break
        
        obs = result
    
    from grader import Grader
    grader = Grader()
    
    grade = grader.grade(
        task_id=task_id,
        difficulty=difficulty,
        total_cost_usd=result.total_cost_usd,
        max_temp=max(result.rack_temps),
        avg_temp=sum(result.rack_temps) / len(result.rack_temps),
        failure_count=sum(result.cooling_failures),
        pue=result.metadata.get("pue", 1.5),
        episode_length=len(rewards),
    )
    
    log_end(
        success=grade.score >= SUCCESS_SCORE_THRESHOLD,
        steps=len(rewards),
        score=grade.score,
        rewards=rewards,
    )
    
    return {
        "task_id": task_id,
        "difficulty": difficulty,
        "steps": len(rewards),
        "score": grade.score,
        "total_reward": sum(rewards),
        "rewards": rewards,
    }


async def main():
    """Main inference loop."""
    
    if not API_KEY:
        print("Error: HF_TOKEN or OPENAI_API_KEY not set", flush=True)
        return
    
    client = OpenAI(
        api_key=API_KEY,
        base_url=API_BASE_URL,
    )
    
    tasks = [
        ("task_easy", "easy"),
        ("task_medium", "medium"),
        ("task_hard", "hard"),
    ]
    
    results = []
    
    for task_id, difficulty in tasks:
        print(f"\n{'='*50}")
        print(f"Running {difficulty} task...")
        print(f"{'='*50}\n")
        
        result = run_task(client, task_id, difficulty, MAX_STEPS)
        results.append(result)
        
        await asyncio.sleep(1)
    
    print(f"\n{'='*50}")
    print("FINAL RESULTS")
    print(f"{'='*50}")
    
    for r in results:
        print(f"{r['difficulty']:8s}: score={r['score']:.3f}, steps={r['steps']}")
    
    avg_score = sum(r['score'] for r in results) / len(results)
    print(f"\nAverage score: {avg_score:.3f}")


if __name__ == "__main__":
    asyncio.run(main())
