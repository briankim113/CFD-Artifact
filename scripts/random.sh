#!/bin/bash

# Check if one argument is provided
if [ $# -ne 1 ]; then
    echo "Usage: ./random.sh <all|salary,student,german,compas,default,bank,adult>"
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
    python src/main.py --run_method=random --dataset="${dataset}" --subdirectory="results/${dataset}"
done