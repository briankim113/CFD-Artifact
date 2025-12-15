#!/bin/bash

# Check if two arguments are provided
if [ $# -ne 2 ]; then
    echo "Usage: ./dattri.sh <all|4,5,6,7> <all|salary,student,german>"
    exit 1
fi


# Assign arguments to variables and convert them to arrays
all_ablations=(7 4 5 6) # 4 = explicit, 5 = cg, 6 = lissa, 7 = arnoldi, order by speed
all_datasets=("salary" "student" "german")

if [ "$1" = "all" ]; then
    ablations=("${all_ablations[@]}")
else
    IFS=',' read -ra ablations <<< "$1"
    for ablation in "${ablations[@]}"; do
        if [[ ! " ${all_ablations[@]} " =~ " ${ablation} " ]]; then
            echo "Invalid ablation: ${ablation}"
            exit 1
        fi
    done
fi

if [ "$2" = "all" ]; then
    datasets=("${all_datasets[@]}")
else
    IFS=',' read -ra datasets <<< "$2"
    for dataset in "${datasets[@]}"; do
        if [[ ! " ${all_datasets[@]} " =~ " ${dataset} " ]]; then
            echo "Invalid dataset: ${dataset}"
            exit 1
        fi
    done
fi


# for each dataset
for dataset in "${datasets[@]}"; do
    # for each ablation
    for ablation in "${ablations[@]}"; do
        python src/main.py --run_method=ours --dataset="${dataset}" --ablation="${ablation}" --subdirectory="results/${dataset}"
    done
done