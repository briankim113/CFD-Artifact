#!/bin/bash

# Check if one argument is provided
if [ $# -ne 1 ]; then
    echo "Usage: ./l2_distance.sh <all|salary,student,german,compas,default,bank,adult>"
    exit 1
fi


# Assign arguments to variables and convert them to arrays
all_datasets=("salary" "student" "german" "compas" "default" "bank" "adult")

if [ "$1" = "all" ]; then
    datasets=("${all_datasets[@]}")
else
    IFS=',' read -ra datasets <<< "$1"
    for dataset in "${datasets[@]}"; do
        if [[ ! " ${all_datasets[@]} " =~ " ${dataset} " ]]; then
            echo "Invalid dataset: ${dataset}"
            exit 1
        fi
    done
fi


# for each dataset
for dataset in "${datasets[@]}"; do
    # ablation=3 is L2 distance
    python src/main.py --run_method=ours --dataset="${dataset}" --ablation=3 --subdirectory="results/${dataset}"
done