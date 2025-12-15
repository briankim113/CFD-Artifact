import csv, os
from datetime import datetime
import torch

import args
from utils import individual_fairness_check, get_allowed_train_indices
from run import run_ground, run_ours_small, run_ours_large, run_random_small, run_random_large
from model import NeuralNetwork, create_and_train_model, predict_single_instance
from constants import DEVICE


def main(exp_args, dataset_args):
    print("=========================================================================================================")
    print(f"Starting main() at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Using {DEVICE} device")
    print(f"\n\n")

    print(f"=====================Starting dataset {exp_args.dataset}====================")

    ##### START Neural Network #####

    # set seed for reproducibility
    torch.manual_seed(exp_args.seed)
    torch.cuda.manual_seed_all(exp_args.seed)
    
    # initial weights as state_dict
    dataset_args.state_dict = NeuralNetwork(exp_args, dataset_args).to(DEVICE).state_dict()

    # original model training using state_dict
    dataset_args.model, _ = create_and_train_model(exp_args, dataset_args)

    # set return nodes for feature extraction in activation scoring
    # option1. (default) for all the layers
    dataset_args.return_nodes = {"linear_relu_stack.linear" : "hidden0"}
    for i in range(1, exp_args.num_layers):
        dataset_args.return_nodes[f"linear_relu_stack.linear_{i}"] = f"hidden{i}"
    # option2. for the last layer only
    # dataset_args.return_nodes = {f"linear_relu_stack.linear_{exp_args.num_layers-1}" : f"hidden{exp_args.num_layers-1}"}

    ##### END Neural Network #####


    ##### START Evaluation #####
    # option1. (default) only keep test case x if f(x) == f(x'), where x' is created by switching the PA value of x
    dataset_args.test_cases = individual_fairness_check(dataset_args)
    print(f"Number of test cases that passed IF check: {len(dataset_args.test_cases)}")

    # option2. specify which ones to debug / examine
    if exp_args.dataset == 'salary':
        dataset_args.test_cases = [4,6,9]
    elif exp_args.dataset == 'student':
        dataset_args.test_cases = [1,11,15,23,25,33,37,38,51,52,57,62,69,78,79,81,86,91,93,111,115,119,121,125]
    elif exp_args.dataset == 'german':
        dataset_args.test_cases = [4,7,10,15,26,34,44,53,60,62,63,64,66,76,77,82,88,91,93,95,99,102,109,110,89,119,121,125,127,132,134,143,146,153,156,169,171,190]

    print(f"Test cases to run: {dataset_args.test_cases}")

    for i in range(len(dataset_args.test_cases)):
        if i >= 200:
            break # only run up to 200 test cases

        test_case = dataset_args.test_cases[i]
        assert(test_case < len(dataset_args.X_test)) # sanity check

        print(f'\n\n---------------test case #{test_case}---------------')

        # predict test case
        x_test = torch.tensor(dataset_args.X_test[test_case], dtype=torch.float).to(DEVICE)
        y_hat, y_hat_label = predict_single_instance(dataset_args.model, x_test, dataset_args.neg_class)

        # filter out the training indices that are not allowed
        if exp_args.filter: 
            allowed_train_indices = get_allowed_train_indices(exp_args, dataset_args, test_case, y_hat_label)
        else: 
            allowed_train_indices = list(range(len(dataset_args.y_train)))

        ##### RUN THE EXPERIMENT #####
        if exp_args.run_method == "ground":
            run_ground(exp_args, dataset_args, x_test, test_case, y_hat_label, allowed_train_indices)
        elif exp_args.run_method == "random":
            if exp_args.single_flip_only:
                run_random_small(exp_args, dataset_args, x_test, test_case, y_hat_label, y_hat, allowed_train_indices)
            else:
                run_random_large(exp_args, dataset_args, x_test, test_case, y_hat_label, y_hat, allowed_train_indices)
        elif exp_args.run_method == "ours":
            if exp_args.single_flip_only:
                run_ours_small(exp_args, dataset_args, x_test, test_case, y_hat_label, y_hat, allowed_train_indices)
            else:
                run_ours_large(exp_args, dataset_args, x_test, test_case, y_hat_label, y_hat, allowed_train_indices)
        else: 
            raise ValueError(f"Invalid run_method: {exp_args.run_method}") # sanity check

    ##### END evaluation #####
    print(f"Ending main() at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    return

# parse arguments and run main
if __name__ == "__main__":
    exp_args = args.handle_arguments()
    dataset_args = args.DatasetArgs(exp_args)

    # create subdirectory and filepath
    if not os.path.exists(exp_args.subdirectory):
        os.makedirs(exp_args.subdirectory)
    exp_args.filepath = os.path.join(exp_args.subdirectory, f"{exp_args.filename}.csv")

    # write the header for the csv file
    if exp_args.run_method == "ground":
        header = ['test_case', 'num_total', 'num_succ', 'num_fail', 'succ_list']
    else:
        header = ['test_case', 'success', 'num_train_idx', 'num_iters', 'num_flips',
                  'total_run_time', 'total_train_time', 'average_run_time',
                  'orig_y_hat', 'orig_y_hat_label', 'prime_y_hat', 'prime_y_hat_label', 'index_queue']
    with open(exp_args.filepath, 'x', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(header)
    
    main(exp_args, dataset_args)