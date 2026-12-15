#!/bin/bash
set -e

echo "========================================"
echo " EGAC Analysis Suite"
echo "========================================"

# Ensure a target was provided
if [ -z "$1" ]; then
    echo "Error: Please specify an target to run"
    exit 1
fi
TARGET=$1

export PYTHONPATH=.

extract_performance() {
    echo "Extracting Performance Data"
    python analysis/extract_runs_performance_data.py
}

evaluate_noise_robustness() {
    echo "Calculating natural scale"
    python analysis/calculate_natural_scale.py
    python analysis/evaluate_noise_robustness.py
}

calculate_computable_lipschitz() {
    echo "Calculating computable lipschitz bounds"
    python analysis/evaluate_computable_lipschitz.py
}

extract_telemetry() {
    echo "Extracting telemetry data"
    python analysis/extract_telemetry_metric_data.py
}

render_performance() {
    echo "Rendering Performance Benchmarks"
    python analysis/render_performance_benchmark.py
}

render_delayed_reward() {
    echo "Rendering Delayed Reward"
    python analysis/render_delayed_reward.py
}

render_noise_robustness() {
    echo "Rendering Noise Robustness"
    python analysis/render_noise_robustness_grid.py
    python analysis/render_computable_lipschitz.py
}

render_ablation_studies() {
    echo "Rendering Ablation Studies"
    python analysis/render_ablation_nocem.py
    python analysis/render_ablation_egac_variants.py
    python analysis/render_ablation_components.py
}

render_telemetry() {
    echo "Rendering Telemetry"
    python analysis/render_telemetry.py
}


# Execution Router
case $TARGET in
    "extract")
        extract_performance
        evaluate_noise_robustness
        calculate_computable_lipschitz
        extract_telemetry
        ;;
    "render")
        render_performance
        render_delayed_reward
        render_noise_robustness
        render_ablation_studies
        render_telemetry
        ;;
    "all")
        extract_performance
        evaluate_noise_robustness
        calculate_computable_lipschitz
        extract_telemetry
        render_performance
        render_delayed_reward
        render_noise_robustness
        render_ablation_studies
        render_telemetry
        ;;
    *)
        echo "Unknown target: $TARGET"
        ;;
esac







