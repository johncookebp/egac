#!/bin/bash

TIMESTEPS=20000
SEEDS=2

./run_benchmark.sh all Ant-v4 --timesteps $TIMESTEPS --num-seeds $SEEDS
./run_delayed_reward.sh all Ant-v4 --timesteps $TIMESTEPS --num-seeds $SEEDS
./run_egac_variants.sh all Ant-v4 --timesteps $TIMESTEPS --num-seeds $SEEDS
./run_ablation.sh all Ant-v4 --timesteps $TIMESTEPS --num-seeds $SEEDS


