# Counterfactual Dataset Generation

This repository contains the source code for the datasets, algorithm, and result analysis and figure for the paper **"Analyzing Fairness of Neural Network Predictions via Counterfactual Dataset Generation"**, presented in NLDL 2026 at Tromsø, Norway.

**TL;DR**: Our tool analyzes neural network fairness by generating counterfactual datasets (CFDs) that help identify influential training examples that affect the trained model's predictions.

If you use this code in your research, please cite our [paper](https://openreview.net/forum?id=gVdQBlZ0Cj).


### Authors
* Brian Hyeongseok Kim, University of Southern California (brian.hs.kim@usc.edu)
* Jacqueline L. Mitchell, University of Southern California (jlm41510@usc.edu)
* Chao Wang, University of Southern California (wang626@usc.edu)



## Installation

We recommend installing and using [Anaconda](https://www.anaconda.com/docs/getting-started/anaconda/install) or [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install).

Once installed, use the following commands to install the required dependencies into a new Conda environment:
```sh
conda env create -f environment.yml
conda activate cfd
```


### GPU Acceleration

The code automatically uses GPU acceleration when available. The device selection is managed in `src/constants.py` through the `DEVICE` variable which defaults to CUDA if available, falling back to CPU otherwise.

## How to Run

`src/main.py` contains our main Python code.
You can run `python src/main.py --help` to see all the arguments that our tool accepts.

### Basic Usage

Example with default settings on the Student dataset:

```sh
python src/main.py --run_method=ours --dataset=student
```

### Advanced Options

Example with advanced options on the Student dataset:
```sh
python src/main.py --run_method=ours --dataset=student --verbose --ablation=1
```

The tool supports several advanced options:
- `--verbose`: Enables detailed output for debugging and monitoring
- `--ablation=[0-7]`: Controls which scoring methods to use:
  - `0`: Combined score of `1` and `2` (default)
  - `1`: Linear regression surrogate model only (y_L) [1]
  - `2`: Neuron activation pattern similarity only (y_A)
  - `3`: Input distance only
  - `4-7`: Influence functions (4 = explicit, 5 = cg, 6 = lissa, 7 = arnoldi) [2]

[1]: We adapt the code from [Meyer et al.](https://github.com/annapmeyer/linear-bias-certification)

[2]: We leverage the Python library called [dattri](https://github.com/TRAIS-Lab/dattri).



You can also use the automated scripts in the `scripts/` folder to replicate the experimental results from the paper:
```sh
./ours.sh
```


## Directory Structure
* `src/` contains the core Python files for our tool:
    * `args.py` - Parses and handles command line arguments for experiment configuration.
    * `constants.py` - Contains important constant values including device configuration.
    * `flip.py` - Handles label flipping for counterfactual dataset generation.
    * `main.py` - Entry point for running the tool.
    * `model.py` - Implements neural network models, including training, evaluation, and prediction utilities.
    * `run.py` - Performs the overall procedure based on the chosen run_method.
    * `scoring.py` - Implements three scoring techniques to identify influential training examples:
        * Linear regression surrogate model (yl_scoring)
        * Activation pattern similarity (ya_scoring)
        * Input distance (dist_scoring)
        * You can also leverage influence function methods from [dattri](https://github.com/TRAIS-Lab/dattri) by selecting the appropriate setting options.  Note that they are not scalable and may require a long time.
    * `utils.py` - Contain utility functions for data handling and operations.
    * `linear_bias_certification/` - Contains adapted code from [Meyer et al.](https://github.com/annapmeyer/linear-bias-certification) used in our methodology.
* `scripts/` contains all the automated scripts for running the experiments:
    * `ablation_study.sh` - For running ablation experiments
    * `dattri.sh` - Influence function baselines (not scalable)
    * `ground_truth.sh` - For generating ground truth data for smaller datasets
    * `l2_distance.sh` - Input distance based baseline
    * `ours.sh` - Our method
    * `random.sh` - Random sampling based baseline
* `results/` contains the output data from experiments:
    * `get_results.ipynb` - Jupyter notebook that reads results and formats them for paper tables.
    * `final/` - Contains the final processed experimental results.
* `fig/` contains visualization notebooks and output figures:
    * `ablation_comparison.ipynb` - For visualizing ablation study results comparing scoring methods.
    * `pca_comparison.ipynb` - For visualizing PCA-based analyses of feature spaces.
    * `test_case_comparison.ipynb` - For comparing different test cases across datasets.
    * `yhat_comparison.ipynb` - For comparing model predictions before and after counterfactual training.
    * Subdirectories `ablation/`, `pca/`, `tc/`, and `yhat/` contain the generated figures.
* `data/` contains raw data and preprocessing files for seven fairness datasets:
    * Each dataset folder (`adult/`, `bank/`, `compas/`, `default/`, `german/`, `salary/`, `student/`) contains:
        * Raw data files
        * A preprocessing notebook (`[dataset]-preprocess.ipynb`) that generates the standardized 
          `train.csv`, `val.csv`, and `test.csv` files used by our tool.
        * Documentation about the dataset in `README.txt`.
