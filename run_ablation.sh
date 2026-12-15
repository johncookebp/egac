#!/bin/bash

# Default benchmark configuration
SEEDS=(1 2 3 4 5 6 7 8 9 10)
TIMESTEPS=1000000

echo "========================================"
echo " EGAC Ablation Suite"
echo "========================================"

usage() {
    echo "Usage: $0 <target> <env_id> [options]"
    echo ""
    echo "Arguments:"
    echo "  target          no-cem | no-awd | std-critic | cem-kappa-update | no-target-smoothing | no-radius-penalty | all"
    echo "  env_id          Ant-v4 | HalfCheetah-v4 | Hopper-v4 | Humanoid-v4 | Walker2d-v4"
    echo ""
    echo "Optional Flags:"
    echo "  --timesteps N   Override total environment steps (default: 1000000)"
    echo "  --num-seeds N   Run seeds 1 through N (default: 10)"
    echo "  --seeds \"1 2\"   Run a specific space-separated list of seeds"
    echo "  -h, --help      Show this help message"
    exit 1
}

# Require the two positional arguments first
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
echo " Ablation Study"
echo " Target:    $TARGET"
echo " Env:       $ENV"
echo " Timesteps: $TIMESTEPS"
echo " Seeds:     ${SEEDS[*]}"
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
    echo "⚠️ WARNING: Existing Python processes detected in the background!"
    ps -up "$ZOMBIE_PROCS"
    read -p "Do you want to kill these before starting the benchmark? (y/n): " KILL_ANS
    if [ "$KILL_ANS" == "y" ]; then
        kill -9 "$ZOMBIE_PROCS"
        echo "✅ Zombie processes terminated."
    else
        echo "Proceeding without killing existing processes..."
    fi
else
    echo "✅ Process Check: Clean. No competing Python jobs."
fi

# 3. Check Available RAM
FREE_RAM=$(free -m | awk '/^Mem:/{print $7}')
MIN_RAM_REQUIRED=16384 # Set to 16GB

if [ "$FREE_RAM" -lt "$MIN_RAM_REQUIRED" ]; then
    echo "⚠️ WARNING: Low RAM detected! Only ${FREE_RAM}MB available."
    echo "   Running MuJoCo vector environments may cause swapping and massive slowdowns."
    read -p "Do you want to abort and clear memory/reboot? (y/n): " RAM_ANS
    if [ "$RAM_ANS" == "y" ]; then
        echo "Aborting benchmark launch."
        exit 1
    fi
else
    echo "✅ RAM Check: Healthy. ${FREE_RAM}MB available."
fi

# 4. Check System Load (CPU Thrashing)
LOAD_1M=$(awk '{print $1}' /proc/loadavg)
echo "✅ CPU Load (1m avg): $LOAD_1M"

echo "========================================"
echo "Pre-flight complete."
echo "Starting ablation runs as standard user..."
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
            EGAC_AWD_TAU=1.5
            EGAC_SPARSITY_LAMBDA=0.01
            ;;
        "Humanoid-v4")
            EGAC_AWD_TAU=1.5
            EGAC_SPARSITY_LAMBDA=0.05
            ;;
        "HalfCheetah-v4")
            EGAC_AWD_TAU=1.5
            EGAC_SPARSITY_LAMBDA=0.01
            ;;
        "Hopper-v4")
            EGAC_AWD_TAU=1.5
            EGAC_SPARSITY_LAMBDA=0.05
            ;;
        "Walker2d-v4")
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

run_egac_no_cem() {
    for seed in "${SEEDS[@]}"; do
        echo "Running EGAC (No CEM) - Seed $seed on $ENV"
        echo "$(date): Starting EGAC (No CEM) - Seed $seed on $ENV" >> ~/pipeline_status.log

        nice -n -10 taskset -c 0-3 python algorithms/egac_ablation.py \
            --env_id "$ENV" \
            --seed "$seed" \
            --total_timesteps "$TIMESTEPS" \
            --exp_group "ablation_nocem" \
            --no-use_cem_search \
            --awd_tau "$EGAC_AWD_TAU" \
            --sparsity_lambda "$EGAC_SPARSITY_LAMBDA"
    done
}

run_egac_no_awd() {
    for seed in "${SEEDS[@]}"; do
        echo "Running EGAC (No AWD) - Seed $seed on $ENV"
        echo "$(date): Starting EGAC (No AWD) - Seed $seed on $ENV" >> ~/pipeline_status.log

        nice -n -10 taskset -c 0-3 python algorithms/egac_ablation.py \
            --env_id "$ENV" \
            --seed "$seed" \
            --total_timesteps "$TIMESTEPS" \
            --exp_group "ablation_noawd" \
            --no-use_awd \
            --sparsity_lambda "$EGAC_SPARSITY_LAMBDA"
    done
}

run_egac_std_critic() {
    for seed in "${SEEDS[@]}"; do
        echo "Running EGAC (Standard Critic) - Seed $seed on $ENV"
        echo "$(date): Starting EGAC (Standard Critic) - Seed $seed on $ENV" >> ~/pipeline_status.log

        nice -n -10 taskset -c 0-3 python algorithms/egac_ablation.py \
            --env_id "$ENV" \
            --seed "$seed" \
            --total_timesteps "$TIMESTEPS" \
            --exp_group "ablation_stdcritic" \
            --critic_architecture standard \
            --awd_tau "$EGAC_AWD_TAU" \
            --sparsity_lambda "$EGAC_SPARSITY_LAMBDA"
    done
}

run_egac_cem_kappa_update() {
    for seed in "${SEEDS[@]}"; do
        echo "Running EGAC (CEM Kappa Update) - Seed $seed on $ENV"
        echo "$(date): Starting EGAC (CEM Kappa Update) - Seed $seed on $ENV" >> ~/pipeline_status.log

        nice -n -10 taskset -c 0-3 python algorithms/egac_ablation.py \
            --env_id "$ENV" \
            --seed "$seed" \
            --total_timesteps "$TIMESTEPS" \
            --exp_group "ablation_cemkappaupdate" \
            --no-cem_fixed_kappa \
            --awd_tau "$EGAC_AWD_TAU" \
            --sparsity_lambda "$EGAC_SPARSITY_LAMBDA"
    done
}

run_egac_no_target_smoothing() {
    for seed in "${SEEDS[@]}"; do
        echo "Running EGAC (No Target Smoothing) - Seed $seed on $ENV"
        echo "$(date): Starting EGAC (No Target Smoothing) - Seed $seed on $ENV" >> ~/pipeline_status.log

        nice -n -10 taskset -c 0-3 python algorithms/egac_ablation.py \
            --env_id "$ENV" \
            --seed "$seed" \
            --total_timesteps "$TIMESTEPS" \
            --exp_group "ablation_notargetsmoothing" \
            --no-smooth_target \
            --awd_tau "$EGAC_AWD_TAU" \
            --sparsity_lambda "$EGAC_SPARSITY_LAMBDA"
    done
}

run_egac_no_radius_penalty() {
    for seed in "${SEEDS[@]}"; do
        echo "Running EGAC (No Radius Penalty) - Seed $seed on $ENV"
        echo "$(date): Starting EGAC (No Radius Penalty) - Seed $seed on $ENV" >> ~/pipeline_status.log

        nice -n -10 taskset -c 0-3 python algorithms/egac_ablation.py \
            --env_id "$ENV" \
            --seed "$seed" \
            --total_timesteps "$TIMESTEPS" \
            --exp_group "ablation_noradiuspenalty" \
            --radius_penalty_type none \
            --awd_tau "$EGAC_AWD_TAU"
    done
}

# 7. Execution Router
case $TARGET in
    "no-cem")
        run_egac_no_cem
        ;;
    "no-awd")
        run_egac_no_awd
        ;;
    "std-critic")
        run_egac_std_critic
        ;;
    "cem-kappa-update")
        run_egac_cem_kappa_update
        ;;
    "no-target-smoothing")
        run_egac_no_target_smoothing
        ;;
    "no-radius-penalty")
        run_egac_no_radius_penalty
        ;;
    "all")
        run_egac_no_cem
        run_egac_no_awd
        run_egac_std_critic
        run_egac_cem_kappa_update
        run_egac_no_target_smoothing
        run_egac_no_radius_penalty
        ;;
    *)
        echo "Unknown target: $TARGET"
        usage
        ;;
esac

echo "========================================"
echo "All experimental runs completed"
echo "========================================"