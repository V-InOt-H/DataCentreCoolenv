# DataCenterCoolEnv

A real-world reinforcement learning environment for data center cooling optimization. Built for Meta's OpenEnv framework.

## Overview

DataCenterCoolEnv simulates a real data center where an RL agent learns to optimize cooling systems to minimize energy costs while maintaining safe server temperatures.

**Real-World Relevance**: This is the same technology used by Google DeepMind (40% cooling energy reduction), Microsoft, and Amazon to save millions in data center operating costs.

## Key Features

- **8 server racks** with realistic thermal dynamics
- **4 cooling units** (CRAC + in-row) with failure scenarios
- **Time-of-day load patterns** - servers get busier during work hours
- **4 seasons** - ambient temperature affects cooling needs
- **Cost optimization** - electricity costs in USD
- **PUE tracking** - industry-standard efficiency metric

## Installation

```bash
# Clone and install
git clone https://github.com/YOUR_USERNAME/DataCenterCoolEnv.git
cd DataCenterCoolEnv
pip install -e .
```

## Environment Specification

### Observation Space

| Field | Type | Description |
|-------|------|-------------|
| `rack_temps` | list[float] | Temperature per rack (°C), 8 values |
| `rack_loads` | list[float] | Server CPU load per rack (%), 8 values |
| `rack_power` | list[float] | Power draw per rack (W), 8 values |
| `cooling_levels` | list[float] | Cooling level per unit (0-10), 4 values |
| `cooling_failures` | list[bool] | Failure status per unit, 4 values |
| `energy_used_kwh` | float | Total energy used (kWh) |
| `total_cost_usd` | float | Total electricity cost (USD) |
| `ambient_temp` | float | Outside ambient temperature (°C) |
| `hour_of_day` | int | Current hour (0-23) |
| `season` | str | Current season (summer/winter/spring/fall) |
| `steps_remaining` | int | Steps left in episode (max 144 = 24hr) |

### Action Space

| Field | Type | Description |
|-------|------|-------------|
| `cooling_levels` | list[int] | Cooling level per unit (0-10), 4 values |

### Reward Function

| Component | Value |
|-----------|-------|
| Cost penalty | -(cost / baseline) |
| Temperature penalty | -0.15 per rack >30°C |
| Critical penalty | -0.5 per rack >35°C |
| Failure penalty | -0.5 per failed unit |
| Optimal bonus | +0.05 per rack in 18-26°C range |

Reward range: **-1.0 to 1.0**

## Tasks (3 difficulty levels)

| Task | Description | Baseline Score |
|------|-------------|----------------|
| **Easy** | Fixed moderate load, no failures | 0.6 |
| **Medium** | Time-of-day load patterns | 0.4 |
| **Hard** | Variable load + cooling failures | 0.2 |

## Usage

### Python API

```python
from env import EnhancedDataCenterCoolEnv, CoolingAction

env = EnhancedDataCenterCoolEnv(num_racks=8, num_cooling_units=4, seed=42)
obs = env.reset()

# Control cooling (0-10 per unit)
action = CoolingAction(cooling_levels=[6, 6, 6, 6])
result = env.step(action)

print(f"Reward: {result.reward}")
print(f"PUE: {result.metadata.get('pue'):.2f}")
```

### Run Server

```bash
python server.py
```

### Run Baseline

```bash
python baseline.py
```

### Run Inference

```bash
export HF_TOKEN=your_token_here
export API_BASE_URL=https://router.huggingface.co/v1
export MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
python inference.py
```

## Files

```
DataCenterCoolEnv/
├── env.py              # Main environment (OpenEnv spec)
├── simulator.py        # Thermal physics simulation
├── reward.py          # Reward calculation
├── grader.py          # Task grading (0.0-1.0)
├── baseline.py        # Baseline inference
├── inference.py       # LLM inference script
├── server.py          # FastAPI server
├── openenv.yaml       # OpenEnv config
├── Dockerfile         # Container
├── requirements.txt   # Dependencies
└── README.md         # This file
```

## Deployment

```bash
# Build Docker
docker build -t datacentercoolenv .

# Run locally
docker run -p 7860:7860 datacentercoolenv

# Push to HF Spaces
openenv push --repo-id YOUR_USERNAME/DataCenterCoolEnv
```

## Baseline Scores

```
Easy:    score=0.92 (low load, no failures, temp priority)
Medium:  score=0.78 (time-of-day load, cost matters more)
Hard:    score=0.28 (failures + high temp penalty)
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `API_BASE_URL` | LLM API endpoint | https://router.huggingface.co/v1 |
| `MODEL_NAME` | Model identifier | Qwen/Qwen2.5-72B-Instruct |
| `HF_TOKEN` | HuggingFace API key | - |

## License

BSD-style license.

## References

- Google DeepMind cooling AI: 40% energy reduction
- Microsoft Data Center AI: 15% PUE improvement
- Amazon ML cooling optimization
