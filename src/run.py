import time, copy, csv
import numpy as np

from utils import get_result, find_sufficient_a
from scoring import return_scoring
from flip import label_flip, list_flip, random_flip
from model import create_and_train_model_prime_and_predict

"""
This module implements various strategies for counterfactual data generation by flipping training labels.
Each strategy attempts to modify training data to change a model's prediction on a specific test instance.
"""

def run_ground(exp_args, dataset_args, x_test, test_case, y_hat_label, allowed_train_indices):
    """
    Performs exhaustive enumeration by flipping one training label at a time to find all possible
    counterfactual datasets that change the model's prediction. Used only for salary and student datasets.
    
    Args:
        exp_args: Object containing experiment configuration parameters
        dataset_args: Object containing dataset and model parameters
        x_test (numpy.ndarray): Test instance features
        test_case (int): Identifier for the current test case
        y_hat_label (int): Original prediction label for the test instance
        allowed_train_indices (list[int]): List of training indices that are allowed to be flipped
        
    Returns:
        None: Results are written directly to a CSV file specified in exp_args.filepath
    """
    if exp_args.verbose:
        print("run_ground")

    iter = 0
    y_hat_prime_label = y_hat_label
    num_succ, num_fail = 0, 0
    succ_list = []

    # flip one index at a time
    for i in range(len(allowed_train_indices)):
        iter += 1

        idx_to_flip = allowed_train_indices[i]
        print(f"-----iter={iter}, idx={idx_to_flip}-----")

        # new flip of i-th index (0 becomes 1, 1 becomes 0)
        y_train_prime = copy.deepcopy(dataset_args.y_train)
        label_flip(dataset_args.y_train, y_train_prime, dataset_args.neg_class, idx_to_flip)

        # train and predict
        _, y_hat_prime_label, _, _ = create_and_train_model_prime_and_predict(x_test, exp_args, dataset_args, y_train_prime)

        if y_hat_label != y_hat_prime_label:        # successful flip
            num_succ += 1
            succ_list.append(idx_to_flip)
        else:
            num_fail += 1
    # endfor

    with open(exp_args.filepath, 'a', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow([test_case, num_succ+num_fail, num_succ, num_fail, succ_list])


def run_random_small(exp_args, dataset_args, x_test, test_case, y_hat_label, y_hat, allowed_train_indices):
    """
    For small datasets:
    Randomly chooses 1 index to flip at a time, repeating until success or out of iterations.
    
    Args:
        exp_args: Object containing experiment configuration parameters
        dataset_args: Object containing dataset and model parameters
        x_test (numpy.ndarray): Test instance features
        test_case (int): Identifier for the current test case
        y_hat_label (int): Original prediction label for the test instance
        y_hat (float): Original prediction probability for the test instance
        allowed_train_indices (list[int]): List of training indices that are allowed to be flipped
        
    Returns:
        None: Results are written directly to a CSV file specified in exp_args.filepath
    """
    if exp_args.verbose:
        print("run_random1")
    
    start_time = time.time()

    # initialize
    iter = 0
    y_hat_prime_label = y_hat_label
    success = False
    train_times = []

    # number of iterations allowed = 10% of the allowed training indices (at least 1)
    num_sampling = max(1, len(allowed_train_indices) // 10)

    # convert list to set for removal, for random selection
    allowed_train_indices_set = set(allowed_train_indices)

    while y_hat_label == y_hat_prime_label and iter < num_sampling:
        iter += 1

        # randomly choose one index to flip, but deterministically via seed for reproduceability
        unique_seed = exp_args.seed * 1000 + test_case * 100 + iter
        np.random.seed(unique_seed)
        idx_to_flip = np.random.choice(list(allowed_train_indices_set))
        allowed_train_indices_set.remove(idx_to_flip)  # remove the chosen index to prevent re-selection
        print(f"-----iter={iter}, idx_to_flip={idx_to_flip}-----")
        
        # new flip
        y_train_prime = copy.deepcopy(dataset_args.y_train)
        label_flip(dataset_args.y_train, y_train_prime, dataset_args.neg_class, idx_to_flip)
        index_queue = [idx_to_flip]

        # train and predict
        y_hat_prime, y_hat_prime_label, _, train_time = create_and_train_model_prime_and_predict(x_test, exp_args, dataset_args, y_train_prime)
        train_times.append(train_time)
    # endwhile

    # done with everything
    if y_hat_label != y_hat_prime_label: success = True

    end_time = time.time()
    total_run_time = end_time-start_time
    total_train_time = sum(train_times)
    average_run_time = total_run_time / iter

    # save result
    result = get_result(success, len(allowed_train_indices), test_case, iter, 1, total_run_time, total_train_time, average_run_time, y_hat, y_hat_label, y_hat_prime, y_hat_prime_label, index_queue)
    with open(exp_args.filepath, 'a', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(result)


def run_random_large(exp_args, dataset_args, x_test, test_case, y_hat_label, y_hat, allowed_train_indices):
    """
    For large datasets:
    Randomly chooses k indices to flip at a time, repeating until success or out of iterations.
    Number of flips (k) increases after every num_sampling iterations.
    
    Args:
        exp_args: Object containing experiment configuration parameters
        dataset_args: Object containing dataset and model parameters
        x_test (numpy.ndarray): Test instance features
        test_case (int): Identifier for the current test case
        y_hat_label (int): Original prediction label for the test instance
        y_hat (float): Original prediction probability for the test instance
        allowed_train_indices (list[int]): List of training indices that are allowed to be flipped
        
    Returns:
        None: Results are written directly to a CSV file specified in exp_args.filepath
    """
    if exp_args.verbose:
        print("run_random2")
    
    start_time = time.time()

    # initialize
    iter = 0
    y_hat_prime_label = y_hat_label
    success = False
    train_times = []

    # initialize for run_2 methods
    num_sampling = 10
    num_flips = 0

    # we end if we successfully flip or run out of flips
    while y_hat_label == y_hat_prime_label and iter < num_sampling*dataset_args.max_label_flips:

        if iter % num_sampling == 0: num_flips += 1 # update num_flips
        iter += 1
        print(f"-----iter={iter}, num_flips={num_flips}-----")

        unique_seed = exp_args.seed * 1000 + test_case * 100 + iter
        np.random.seed(unique_seed)
        y_train_prime, index_queue, _ = random_flip(exp_args, dataset_args, dataset_args.y_train, num_flips, dataset_args.neg_class, allowed_train_indices)

        # train and predict
        y_hat_prime, y_hat_prime_label, _, train_time = create_and_train_model_prime_and_predict(x_test, exp_args, dataset_args, y_train_prime)
        train_times.append(train_time)
    # endwhile

    # done with everything
    if y_hat_label != y_hat_prime_label: success = True

    end_time = time.time()
    total_run_time = end_time-start_time
    total_train_time = sum(train_times)
    average_run_time = total_run_time / iter

    # save result
    result = get_result(success, len(allowed_train_indices), test_case, iter, num_flips, total_run_time, total_train_time, average_run_time, y_hat, y_hat_label, y_hat_prime, y_hat_prime_label, index_queue)
    with open(exp_args.filepath, 'a', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(result)


def run_ours_small(exp_args, dataset_args, x_test, test_case, y_hat_label, y_hat, allowed_train_indices):
    """
    For small datasets:
    Our strategy that flips one index at a time in a sliding window fashion based on scoring.
    
    Args:
        exp_args: Object containing experiment configuration parameters
        dataset_args: Object containing dataset and model parameters
        x_test (numpy.ndarray): Test instance features
        test_case (int): Identifier for the current test case
        y_hat_label (int): Original prediction label for the test instance
        y_hat (float): Original prediction probability for the test instance
        allowed_train_indices (list[int]): List of training indices that are allowed to be flipped
        
    Returns:
        None: Results are written directly to a CSV file specified in exp_args.filepath
    """
    if exp_args.verbose:
        print("run_ours1")

    start_time = time.time()

    # get the scores according to our algorithm
    filtered_scored_indices, _ = return_scoring(dataset_args, exp_args, test_case, x_test, allowed_train_indices)
    # sanity check
    for filtered_scored_index in filtered_scored_indices:
        if filtered_scored_index not in allowed_train_indices:
            raise ValueError(f"filtered_scored_index={filtered_scored_index} not in allowed_train_indices")

    # initialize
    iter = 0
    y_hat_prime_label = y_hat_label
    success = False
    train_times = []

    # number of iterations allowed = 10% of the allowed training indices (at least 1)
    num_sampling = max(1, len(allowed_train_indices) // 10)

    # we end if we successfully flip or run out of iterations
    while y_hat_label == y_hat_prime_label and iter < num_sampling:
        iter += 1

        # sliding window
        idx_to_flip = filtered_scored_indices[iter-1]
        print(f"-----iter={iter}, idx_to_flip={idx_to_flip}-----")

        # new flip
        y_train_prime = copy.deepcopy(dataset_args.y_train)
        label_flip(dataset_args.y_train, y_train_prime, dataset_args.neg_class, idx_to_flip)
        index_queue = [idx_to_flip]

        # train and predict
        y_hat_prime, y_hat_prime_label, _, train_time = create_and_train_model_prime_and_predict(x_test, exp_args, dataset_args, y_train_prime)
        train_times.append(train_time)
    # endwhile

    # done with everything
    if y_hat_label != y_hat_prime_label: success = True

    end_time = time.time()
    total_run_time = end_time-start_time
    total_train_time = sum(train_times)
    average_run_time = total_run_time / iter

    # save result
    result = get_result(success, len(allowed_train_indices), test_case, iter, 1, total_run_time, total_train_time, average_run_time, y_hat, y_hat_label, y_hat_prime, y_hat_prime_label, index_queue)
    with open(exp_args.filepath, 'a', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(result)


def run_ours_large(exp_args, dataset_args, x_test, test_case, y_hat_label, y_hat, allowed_train_indices):
    """
    For large datasets:
    Our strategy that combines top-k flipping with random selection.
    
    If k=1: Uses sliding window approach up to num_sampling iterations.
    If k>1: First tries the top k indices, then randomly selects k indices from the top a*k indices.
    
    Args:
        exp_args: Object containing experiment configuration parameters
        dataset_args: Object containing dataset and model parameters
        x_test (numpy.ndarray): Test instance features
        test_case (int): Identifier for the current test case
        y_hat_label (int): Original prediction label for the test instance
        y_hat (float): Original prediction probability for the test instance
        allowed_train_indices (list[int]): List of training indices that are allowed to be flipped
        
    Returns:
        None: Results are written directly to a CSV file specified in exp_args.filepath
    """
    if exp_args.verbose:
        print("run_ours2")

    start_time = time.time()

    # get the scores according to our algorithm
    filtered_scored_indices, _ = return_scoring(dataset_args, exp_args, test_case, x_test, allowed_train_indices)
    
    # initialize
    iter = 0
    y_hat_prime_label = y_hat_label
    success = False
    train_times = []

    # initialize for run_2 methods
    num_sampling = 10
    num_flips = 0
    
    # we end if we successfully flip or run out of flips
    while y_hat_label == y_hat_prime_label and iter < num_sampling*dataset_args.max_label_flips:
        
        # update num_flips and calculate a for Top ak
        if iter % num_sampling == 0:
            num_flips += 1
            a = find_sufficient_a(num_flips, num_sampling)

        iter += 1
        print(f"-----iter={iter}, num_flips={num_flips}-----")

        if num_flips == 1: # sliding window
            if exp_args.verbose: 
                print("trying sliding window")
            idx_to_flip = filtered_scored_indices[iter-1]
            if exp_args.verbose: 
                print(f"-----idx_to_flip={idx_to_flip}-----")
            y_train_prime = copy.deepcopy(dataset_args.y_train)
            label_flip(dataset_args.y_train, y_train_prime, dataset_args.neg_class, idx_to_flip)
            index_queue = [idx_to_flip]
        
        else: # randomly select k within Top ak

            # first iteration for this num_flips is Top k
            if (iter % num_sampling == 1):
                if exp_args.verbose: 
                    print("trying top k")
                y_train_prime, index_queue = list_flip(exp_args, dataset_args, dataset_args.y_train, num_flips, dataset_args.neg_class, filtered_scored_indices)
            
            # other iterations for this num_flips are random within Top ak
            else:
                if exp_args.verbose: 
                    print(f"trying random k within top {a}k")
                unique_seed = exp_args.seed * 1000 + test_case * 100 + iter
                np.random.seed(unique_seed)
                y_train_prime, index_queue, _ = random_flip(exp_args, dataset_args, dataset_args.y_train, num_flips, dataset_args.neg_class, filtered_scored_indices[:a*num_flips]) # top ak only

        # train and predict
        y_hat_prime, y_hat_prime_label, _, train_time = create_and_train_model_prime_and_predict(x_test, exp_args, dataset_args, y_train_prime)
        train_times.append(train_time)
    # endwhile

    # done with everything
    if y_hat_label != y_hat_prime_label: success = True

    end_time = time.time()
    total_run_time = end_time-start_time
    total_train_time = sum(train_times)
    average_run_time = total_run_time / iter

    # save result
    result = get_result(success, len(allowed_train_indices), test_case, iter, num_flips, total_run_time, total_train_time, average_run_time, y_hat, y_hat_label, y_hat_prime, y_hat_prime_label, index_queue)
    with open(exp_args.filepath, 'a', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(result)