import argparse
import numpy as np
import math

from utils import read_data

from constants import (
    SMALL_DATASETS, DATASET_CONFIGS, DEFAULT_SEED,
    LABEL_FLIP_PERCENTAGE, SMALL_DATASET_EPOCHS, LARGE_DATASET_EPOCHS,
    DEFAULT_DECAY, DEFAULT_FILTER
)

# immutable per dataset
class DatasetArgs:
    def __init__(self, exp_args):
        self.dataset_name = exp_args.dataset
        self.neg_class = 0      # by default

        # read data
        self.X_train, self.y_train, self.X_val, self.y_val, self.X_test, self.y_test = read_data(self.dataset_name, returnsNumPy=True)
        assert(self.X_train.dtype == np.float64)
        assert(self.y_train.dtype == np.int64)

        # set up max_label_flips (m)
        if exp_args.single_flip_only:
            self.max_label_flips = 1
        else:
            self.max_label_flips = math.ceil(len(self.y_train) * LABEL_FLIP_PERCENTAGE)
        
        if exp_args.verbose:
            print("max_label_flips", self.max_label_flips)

        # Get dataset-specific configurations
        config = DATASET_CONFIGS[self.dataset_name]
        exp_args.layer_size = config['layer_size']
        exp_args.num_layers = config['num_layers']
        self.PA_column_no = config['PA_column_no']
        self.pos_label = config['pos_label']


# as needed by linear_bias_certification
class LBCArgs:
    def __init__(self, dataset_args):
        self.dataset = dataset_args.dataset_name                # dataset name
        self.max_label_flips = dataset_args.max_label_flips     # budget

        # we provide it separately for these args, not relevant since we can still obtain their ranking
        self.data_train = ""            # complete filepath to train data
        self.data_test = ""             # complete filepath to test data
        self.num_to_run = 1             # number of test points to run
        self.neg_class = 0              # type=int
        self.start = 0                  # test point start index

        # optional args, with default values
        self.label_per = 0             # for regression
        self.robust_rad = 0            # we don't use this
        self.target_index = None       # type=int
        self.target_val = None         # type=float
        self.target_dir = 1            # 1 to change -1 labels to 1, -1 for vice-versa, type=int
        self.demo_phi = None           # type=int
        self.demo_phi_val = None       # type=int
        self.regularization = 1        # type=bool
        self.regression = 0            # type=bool
        self.tolerance = None          # type=float
        self.find_lambda = 0           # type=bool
        self.scale = False             # type=bool


def handle_arguments():
    parser = argparse.ArgumentParser()
    
    # two required exp_args
    parser.add_argument('--run_method',     type=str,       required=True,      
                        choices=['ground', 'ours', 'random'],
                        help='REQUIRED: Name of method to run experiments on')
    parser.add_argument('--dataset',        type=str,       required=True,      
                        choices=['salary', 'student', 'german', 'compas', 'default', 'bank', 'adult'],
                        help='REQUIRED: Name of dataset to run experiments on')

    # other exp_args
    parser.add_argument('--ablation',       type=int,       default=0,          
                        help='Ablation study: 0=default, 1=y_L only, 2=y_A only, 3=distance based, 4-7=dattri based')
    parser.add_argument('--subdirectory',   type=str,  
                        help='Subdirectory to save the results, default to "results/[dataset]"')
    parser.add_argument('--verbose',        action='store_true', 
                        help='Increase output verbosity')

    exp_args = parser.parse_args()
    

    # 0. set subdirectory
    if not exp_args.subdirectory: 
        exp_args.subdirectory = f"results/{exp_args.dataset}"

    # 1. ground method can only be used for small datasets
    if exp_args.run_method == 'ground':
        if not exp_args.dataset in SMALL_DATASETS:
            raise ValueError(f"ground method can only be used for {SMALL_DATASETS} datasets")

    # 2. set single_flip_only and epochs based on whether dataset is small or large
    
    if exp_args.dataset in SMALL_DATASETS:
        exp_args.single_flip_only = True
        if exp_args.verbose: 
            print(f"setting m=1 for {exp_args.dataset} dataset")
        exp_args.epochs = SMALL_DATASET_EPOCHS
        if exp_args.verbose: 
            print(f"setting epochs={SMALL_DATASET_EPOCHS} for {exp_args.dataset} dataset")

    else:
        exp_args.single_flip_only = False
        if exp_args.verbose:
            print(f"setting m={LABEL_FLIP_PERCENTAGE * 100}% for {exp_args.dataset} dataset")
        exp_args.epochs = LARGE_DATASET_EPOCHS
        if exp_args.verbose: 
            print(f"setting epochs={LARGE_DATASET_EPOCHS} for {exp_args.dataset} dataset")

    # 3. only "ours" method should have ablation, reset ablation if given unnecessarily
    if exp_args.run_method != 'ours':
        exp_args.ablation = None
        if exp_args.verbose: 
            print("resetting ablation to None for non-'ours' method")

    # new arguments with default values
    exp_args.filename = f"{exp_args.dataset}_{exp_args.run_method}{"_yl" if exp_args.ablation == 1 else ""}{"_ya" if exp_args.ablation == 2 else ""}{"_dist" if exp_args.ablation == 3 else ""}{"_dattri_4" if exp_args.ablation == 4 else ""}{"_dattri_5" if exp_args.ablation == 5 else ""}{"_dattri_6" if exp_args.ablation == 6 else ""}{"_dattri_7" if exp_args.ablation == 7 else ""}"
    exp_args.seed = DEFAULT_SEED         # default seed to 42: for NN reproducibility
    exp_args.decay = DEFAULT_DECAY       # default flag to True: apply decay on activation scoring
    exp_args.filter = DEFAULT_FILTER     # default flag to True: filter training instances based on psi

    if exp_args.verbose:
        print(vars(exp_args))
    
    return exp_args