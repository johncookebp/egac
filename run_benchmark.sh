#!/bin/bash

# Default benchmark configuration
SEEDS=(1 2 3 4 5 6 7 8 9 10)
TIMESTEPS=1000000
EXP_GROUP="benchmark_main"

usage() {
    echo "Usage: $0 <algorithm> <env_id> [options]"
    echo ""
    echo "Arguments:"
    echo "  algorithm       sac | td3 | gac | egac | baselines | all"
    echo "  env_id          Ant-v4 | HalfCheetah-v4 | Hopper-v4 | Humanoid-v4 | Walker2d-v4"
    echo ""
    echo "Optional Flags:"
    echo "  --timesteps N   Override total environment steps (default: 1000000)"
    echo "  --num-seeds N   Run seeds 1 through N (default: 10)"
    echo "  --seeds \"1 2\"   Run a specific space-separated list of seeds"
    echo "  --exp-group G   Override experiment group folder (default: benchmark_main)"
    echo "  -h, --help      Show this help message"
    exit 1
}

# Require the two positional arguments firstAnt-v4
if [ -z "$1" ] || [ -z "$2" ]; then
    usage
fi

TARGET=$1
ENV=$2
shift 2

# Parse optional keyword arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --timesteps)
            TIMESTEPS="$2"
            shift 2
            ;;
        --num-seeds)
            mapfile -t SEEDS < <(seq 1 "$2")
            shift 2
            ;;
        --seeds)
            read -ra SEEDS <<< "$2"
            shift 2
            ;;
        --exp-group)
            EXP_GROUP="$2"
            shift 2
            ;;
        -h|--help)
            usage
            ;;
        *)
            echo "Error: Unknown parameter '$1'"
            usage
            ;;
    esac
done

echo "========================================"
echo " Benchmark Suite"
echo " Target:    $TARGET"
echo " Env:       $ENV"
echo " Timesteps: $TIMESTEPS"
echo " Seeds:     ${SEEDS[*]}"
echo " Group:     $EXP_GROUP"
echo "========================================"

echo "========================================"
echo " System pre-flight checks..."
echo "========================================"

# 1. Check the current CPU governor
CURRENT_GOV=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)

if [ "$CURRENT_GOV" != "performance" ]; then
    echo "Warning: CPU governor is currently set to '$CURRENT_GOV'."
    echo "Requesting sudo access to switch to 'performance' mode..."
    sudo cpupower frequency-set -g performance
    echo "Governor updated."
else
    echo "Hardware Check: CPU governor is already set to 'performance'. Excellent."
fi

# 2. Check for orphaned Python or Deep Learning processes
ZOMBIE_PROCS=$(pgrep -u "$USER" -x python)
if [ -n "$ZOMBIE_PROCS" ]; then
    echo "WARNING: Existing Python processes detected in the background!"
    ps -up "$ZOMBIE_PROCS"
    read -p "Do you want to kill these before starting the benchmark? (y/n): " KILL_ANS
    if [ "$KILL_ANS" == "y" ]; then
        kill -9 "$ZOMBIE_PROCS"
        echo "Zombie processes terminated."
    else
        echo "Proceeding without killing existing processes..."
    fi
else
    echo "Process Check: Clean. No competing Python jobs."
fi

# 3. Check Available RAM
FREE_RAM=$(free -m | awk '/^Mem:/{print $7}')
MIN_RAM_REQUIRED=16384 # Set to 16GB

if [ "$FREE_RAM" -lt "$MIN_RAM_REQUIRED" ]; then
    echo "WARNING: Low RAM detected! Only ${FREE_RAM}MB available."
    echo "Running MuJoCo vector environments may cause swapping and massive slowdowns."
    read -p "Do you want to abort and clear memory/reboot? (y/n): " RAM_ANS
    if [ "$RAM_ANS" == "y" ]; then
        echo "Aborting benchmark launch."
        exit 1
    fi
else
    echo "RAM Check: Healthy. ${FREE_RAM}MB available."
fi

# 4. Check System Load (CPU Thrashing)
LOAD_1M=$(awk '{print $1}' /proc/loadavg)
echo "CPU Load (1m avg): $LOAD_1M"

echo "========================================"
echo "Pre-flight complete."
echo "Starting experimental runs as standard user..."
echo "========================================"

export PYTHONPATH=.
export OMP_NUM_THREADS=4
export OMP_WAIT_POLICY=PASSIVE
export MKL_NUM_THREADS=4
export MKL_DYNAMIC=TRUE
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 5. The Hyperparameter Registry
set_env_hyperparameters() {
    case $1 in
        "Ant-v4")
            GAC_RADIUS=1.0
            EGAC_AWD_TAU=1.5
            EGAC_SPARSITY_LAMBDA=0.01
            ;;
        "Humanoid-v4")
            GAC_RADIUS=2.5
            EGAC_AWD_TAU=1.5
            EGAC_SPARSITY_LAMBDA=0.05
            ;;
        "HalfCheetah-v4")
            GAC_RADIUS=2.5
            EGAC_AWD_TAU=1.5
            EGAC_SPARSITY_LAMBDA=0.01
            ;;
        "Hopper-v4")
            GAC_RADIUS=2.5
            EGAC_AWD_TAU=1.5
            EGAC_SPARSITY_LAMBDA=0.05
            ;;
        "Walker2d-v4")
            GAC_RADIUS=2.5
            EGAC_AWD_TAU=1.5
            EGAC_SPARSITY_LAMBDA=0.01
            ;;
        *)
            echo "Error: Hyperparameters not defined for $1"
            exit 1
            ;;
    esac
}

# 6. Load the parameters for the current run
set_env_hyperparameters "$ENV"

run_sac() {
    for seed in "${SEEDS[@]}"; do
        echo "Running SAC - Seed $seed on $ENV"
        echo "$(date): Starting SAC - Seed $seed on $ENV" >> ~/pipeline_status.log

        nice -n -10 taskset -c 0-3 python algorithms/sac.py \
            --env_id "$ENV" \
            --seed "$seed" \
            --total_timesteps "$TIMESTEPS" \
            --exp_group "$EXP_GROUP"
    done
}

run_td3() {
    for seed in "${SEEDS[@]}"; do
        echo "Running TD3 - Seed $seed on $ENV"
        echo "$(date): Starting TD3 - Seed $seed on $ENV" >> ~/pipeline_status.log

        nice -n -10 taskset -c 0-3 python algorithms/td3.py \
            --env_id "$ENV" \
            --seed "$seed" \
            --total_timesteps "$TIMESTEPS" \
            --exp_group "$EXP_GROUP"
    done
}

run_gac() {
    for seed in "${SEEDS[@]}"; do
        echo "Running GAC - Seed $seed on $ENV"
        echo "$(date): Starting GAC - Seed $seed on $ENV" >> ~/pipeline_status.log

        nice -n -10 taskset -c 0-3 python algorithms/gac.py \
            --env_id "$ENV" \
            --seed "$seed" \
            --total_timesteps "$TIMESTEPS" \
            --exp_group "$EXP_GROUP" \
            --radius "$GAC_RADIUS"
    done
}

run_egac() {
    for seed in "${SEEDS[@]}"; do
        echo "Running EGAC - Seed $seed on $ENV"
        echo "$(date): Starting EGAC - Seed $seed on $ENV" >> ~/pipeline_status.log

        nice -n -10 taskset -c 0-3 python algorithms/egac.py \
            --env_id "$ENV" \
            --seed "$seed" \
            --total_timesteps "$TIMESTEPS" \
            --exp_group "$EXP_GROUP" \
            --awd_tau "$EGAC_AWD_TAU" \
            --sparsity_lambda "$EGAC_SPARSITY_LAMBDA"
    done
}

# 7. Execution Router
case $TARGET in
    "sac")
        run_sac
        ;;
    "td3")
        run_td3
        ;;
    "gac")
        run_gac
        ;;
    "egac")
        run_egac
        ;;
    "baselines")
        run_sac
        run_td3
        run_gac
        ;;
    "all")
        run_sac
        run_td3
        run_gac
        run_egac
        ;;
    *)
        echo "Unknown target: $TARGET"
        usage
        ;;
esac

echo "========================================"
echo "All experimental runs completed"
echo "========================================"
