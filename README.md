# Evolutionary Geometric Action Control

This repository provides the official PyTorch implementation for **Evolutionary Geometric Action Control (EGAC)**, a hybrid evolutionary and geometrically constrained actor-critic algorithm for continuous control reinforcement learning.

EGAC was created for the Masters in AI Dissertation project: "Integrating Spherical Evolutionary Guidance into Geometric Action Control" by John Cooke at the University of Bath, 2026.

## Installation

1. **Clone the repository:**
   ```bash
   git clone git@github.com:johncookebp/egac.git
   cd egac
   ```

2. **Create and activate a Conda environment (Python 3.10):**
   ```bash
   conda create -n egac python=3.10 -y
   conda activate egac
   ```

3. **Install PyTorch:**
   * **NVIDIA GPU (CUDA 12.1, matching the benchmark environment):**
     ```bash
     pip install torch==2.4.1 --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)
     ```
   * **CPU-only / macOS:**
     ```bash
     pip install torch==2.4.1
     ```

4. **Install the remaining dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

### Using the Benchmark Runner (Linux)
The `run_benchmark.sh` script automatically loads the environment-specific hyperparameters and configures CPU affinity and process priority. To verify your installation with a single-seed smoke test (6,000 steps, completes in under a minute):

```bash
./run_benchmark.sh egac Ant-v4 --num-seeds 1 --timesteps 6000 --exp-group smoke_test
```

### Direct Python Execution (Cross-Platform)
On macOS, Windows, or systems without `cpupower`/`taskset`, run scripts directly from the repository root with `PYTHONPATH=.` so Python resolves the local `cleanrl_utils` and `utils` modules:

```bash
PYTHONPATH=. python algorithms/egac.py --env-id Ant-v4 --seed 1 --total-timesteps 6000
```

### Supported Environments
EGAC and the baseline algorithms have been evaluated across the following five MuJoCo locomotion benchmarks:
- `Ant-v4`
- `HalfCheetah-v4`
- `Hopper-v4`
- `Humanoid-v4`
- `Walker2d-v4`

## Performance Benchmarks

### Run Baseline Benchmarks
To run 10 seeds over 1 million steps of all baseline algorithms (`SAC`, `GAC`, `TD3`) on `Ant-v4`:

```bash
./run_benchmark.sh baselines Ant-v4
```

### Run EGAC Benchmark
To run 10 seeds over 1 million steps of `EGAC` on `Ant-v4`:

```bash
./run_benchmark.sh egac Ant-v4
```

Optional flags `--timesteps N`, `--num-seeds N`, `--seeds "1 2"`, and `--exp-group NAME` can be appended to override the defaults.

## Delayed Reward Experiments

### Run Baseline Delayed Reward
To run 5 seeds over 1 million steps of the baseline algorithms (`GAC`, `TD3`) on `Ant-v4` under 10- and 20-step reward delays:

```bash
./run_delayed_reward.sh baselines Ant-v4
```

### Run EGAC Delayed Reward
To run 5 seeds over 1 million steps of `EGAC` on `Ant-v4` under 10- and 20-step reward delays:

```bash
./run_delayed_reward.sh egac Ant-v4
```

## EGAC Ablation Experiments

### EGAC Architecture Variants
To evaluate the three alternative EGAC variants on `Ant-v4` (10 seeds over 1 million steps):

```bash
./run_egac_variants.sh all Ant-v4
```

### Component Ablations
To evaluate the EGAC component ablations on `Ant-v4` (10 seeds over 1 million steps):

```bash
./run_ablation.sh all Ant-v4
```

This runs the full component ablation suite:
- No vMF-CEM
- No Advantage-Weighted Distillation
- No Critic Layer Normalisation
- Variable CEM Kappa Update Rule
- No Geometric Target Policy Smoothing
- No Magnitude Penalty

## Post-Experiment Analysis Suite
To generate the summary figures and LaTeX tables from the experiment logs:

```bash
./analysis.sh
```

## Acknowledgements

* Replay buffer utilities (`cleanrl_utils/`) and the SAC/TD3 baseline implementations are adapted from [CleanRL](https://github.com/vwxyzjn/cleanrl) (Huang et al., 2022).
* The Geometric Action Control baseline (`algorithms/gac.py`) is adapted from [Zhihao Lin's GAC implementation](https://github.com/Lin-Zhihao98/GAC) (Lin, 2026).

## License

This project is licensed under the MIT License; see [LICENSE](LICENSE) for details. Third-party attributions and license notices are documented in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
