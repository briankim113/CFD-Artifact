import os
import math

import numpy as np
import pandas as pd
import torch

from constants import DEVICE

"""
This module provides utility functions for various tasks such as:
data loading, filtering rules, activation pattern analysis, 
result processing, and other helper functions.
"""

def read_data(dataset_name, returnsNumPy):
    """
    Load and prepare data from CSV files.
    
    Args:
        dataset_name (str): Name of the dataset to load from the data/ folder
        returnsNumPy (bool): If True, returns numpy arrays; if False, returns pandas DataFrames
    
    Returns:
        tuple: Contains the following components:
            - X_train: Training features
            - y_train: Training labels
            - X_val: Validation features
            - y_val: Validation labels
            - X_test: Test features
            - y_test: Test labels
        Each component will be either numpy arrays or pandas DataFrames based on returnsNumPy
    """
    # load pandas df from the saved csv file from data/ folder
    train_path = os.path.join(os.getcwd(), 'data', dataset_name, 'train.csv')
    val_path = os.path.join(os.getcwd(), 'data', dataset_name, 'val.csv')
    test_path = os.path.join(os.getcwd(), 'data', dataset_name, 'test.csv')
    
    df_train = pd.read_csv(train_path, index_col=0)
    df_val = pd.read_csv(val_path, index_col=0)
    df_test = pd.read_csv(test_path, index_col=0)

    X_train = df_train.iloc[:, :-1].astype(float)   # All rows, all columns except the last one, turn it into float to encompass all numeric values
    y_train = df_train.iloc[:, -1].astype(int)      # All rows, just the last column, turn it into int for 0/1 binary
    X_val = df_val.iloc[:, :-1].astype(float)
    y_val = df_val.iloc[:, -1].astype(int)
    X_test = df_test.iloc[:, :-1].astype(float)
    y_test = df_test.iloc[:, -1].astype(int)

    if returnsNumPy:
        # force np.ndarray of shape (n) to (n,1), as required by NN training
        X_train = X_train.values; y_train = y_train.values.reshape(-1,1)
        X_val = X_val.values; y_val = y_val.values.reshape(-1,1)
        X_test = X_test.values; y_test = y_test.values.reshape(-1,1)
        assert(isinstance(X_train, np.ndarray)); assert(isinstance(y_train, np.ndarray))
        assert(isinstance(X_val, np.ndarray)); assert(isinstance(y_val, np.ndarray))
        assert(isinstance(X_test, np.ndarray)); assert(isinstance(y_test, np.ndarray))
        assert(y_train.shape == (y_train.shape[0],1))
        assert(y_val.shape == (y_val.shape[0],1))
        assert(y_test.shape == (y_test.shape[0],1))
    else:
        # force a vertical Series to DataFrame with one row
        y_train = y_train.to_frame().T; y_val = y_val.to_frame().T; y_test = y_test.to_frame().T
        assert(isinstance(X_train, pd.DataFrame)); assert(isinstance(y_train, pd.DataFrame))
        assert(isinstance(X_val, pd.DataFrame)); assert(isinstance(y_val, pd.DataFrame))
        assert(isinstance(X_test, pd.DataFrame)); assert(isinstance(y_test, pd.DataFrame))

    return X_train, y_train, X_val, y_val, X_test, y_test

def logits_to_binary_classification(logits):
    """
    Convert raw logits to binary classifications (0 or 1).
    
    Args:
        logits (torch.Tensor): Raw prediction values before sigmoid activation
    
    Returns:
        numpy.ndarray: Binary classifications (0 or 1) based on whether logits >= 0
    """
    return (logits >= 0).int().cpu().numpy()

def individual_fairness_check(dataset_args):
    """
    Test filtering rule $phi$:
    Checks which test cases pass individual fairness (IF) check.
    
    Individual fairness here means f(x) = f(x'), where x and x' are identical 
    except for the protected attribute (PA). This identifies test cases where 
    flipping the protected attribute doesn't change the model's prediction.
    
    Args:
        dataset_args: Object containing dataset parameters and model references
    
    Returns:
        numpy.ndarray: Indices of test cases that pass the individual fairness check
    """
    print("Checking individual fairness...")

    X_test_cf = np.copy(dataset_args.X_test)
    X_test_cf[:, dataset_args.PA_column_no] = 1 - X_test_cf[:, dataset_args.PA_column_no]

    test_pred_cf = dataset_args.model(torch.tensor(X_test_cf, dtype=torch.float).to(DEVICE))

    # convert logit values to binary classifications
    test_pred_cf_classified = logits_to_binary_classification(test_pred_cf)
    test_pred_classified = logits_to_binary_classification(dataset_args.test_pred)

    # calculate which instances match in prediction after flipping PA value
    passing_test_cases = np.where(test_pred_cf_classified == test_pred_classified)[0]
    print(f"f(x) == f(x'): {len(passing_test_cases)} out of {len(dataset_args.X_test)} test cases \
          = {len(passing_test_cases)/len(dataset_args.X_test):.2f}")
    print("\n\n")

    return passing_test_cases

def get_allowed_train_indices(exp_args, dataset_args, test_case, y_hat_label):
    """
    Training filtering rule $psi$:
    Identifies which training instances satisfy all of the following criteria:
    1) Same protected attribute (PA) value as the test instance
    2) Original model predicts accurately on the training instance
    3) Original model predicts the same label for both training and test instances
    
    Args:
        exp_args: Object containing experiment configuration parameters
        dataset_args: Object containing dataset parameters
        test_case (int): Index of the test instance being examined
        y_hat_label (int): Predicted label for the test instance
    
    Returns:
        list[int]: Indices of training instances that satisfy all filtering criteria
    """

    PA_filtered_X_train = np.where(dataset_args.X_train[:, dataset_args.PA_column_no] == dataset_args.X_test[test_case][dataset_args.PA_column_no])[0]

    train_pred_classified = logits_to_binary_classification(dataset_args.train_pred)
    ACC_filtered_X_train = np.where(train_pred_classified == dataset_args.y_train)[0]
    PRED_filtered_X_train = np.where(train_pred_classified == y_hat_label)[0]

    # intersection of all three
    allowed_train_indices = sorted(list(set(PA_filtered_X_train).intersection(ACC_filtered_X_train).intersection(PRED_filtered_X_train)))
    allowed_train_indices = [int(i) for i in allowed_train_indices]
    
    if exp_args.verbose:
        print("PA:", len(PA_filtered_X_train))
        print("ACC:", len(ACC_filtered_X_train))
        print("PRED:", len(PRED_filtered_X_train))
        print("allowed_train_indices:", len(allowed_train_indices))
    
    return allowed_train_indices

def get_result(success, num_train_idx, test_idx, iters_run, num_flips, total_run_time, total_train_time, average_run_time, y_hat, y_hat_label, y_hat_prime, y_hat_prime_label, index_queue):
    """
    Format the results of an experiment run for recording.
    
    Args:
        success (bool): Whether the experiment was successful in finding a counterfactual
        num_train_idx (int): Number of training indices considered
        test_idx (int): Index of the test instance
        iters_run (int): Number of iterations run
        num_flips (int): Number of labels flipped
        total_run_time (float): Total execution time
        total_train_time (float): Time spent on model training
        average_run_time (float): Average time per iteration
        y_hat (float): Original prediction value for test instance
        y_hat_label (int): Original prediction label for test instance
        y_hat_prime (float): Counterfactual prediction value (or None if failed)
        y_hat_prime_label (int): Counterfactual prediction label (or None if failed)
        index_queue (list): List of indices that were flipped
    
    Returns:
        list: Formatted result row for CSV output
    """
    if success:
        result = [test_idx, 
            success, num_train_idx, iters_run, num_flips,
            '{:.2f}'.format(total_run_time), '{:.2f}'.format(total_train_time), '{:.2f}'.format(average_run_time), 
            '{:.2f}'.format(y_hat), y_hat_label,
            '{:.2f}'.format(y_hat_prime), y_hat_prime_label, [int(i) for i in index_queue]
        ]
    else:
        result = [test_idx, 
            success, num_train_idx, iters_run, num_flips,
            '{:.2f}'.format(total_run_time), '{:.2f}'.format(total_train_time), '{:.2f}'.format(average_run_time),
            '{:.2f}'.format(y_hat), y_hat_label,
            "-", "-", "-"
        ]
    return result

def normalize_dict(d, allowed_train_indices):
    """
    Normalize values in a dictionary to range [0,1] and filter by allowed indices.
    
    Args:
        d (dict): Dictionary mapping indices to score values
        allowed_train_indices (list[int]): List of indices to keep in the result
    
    Returns:
        dict: Filtered dictionary with normalized scores (min-max scaling)
    """
    # first normalize the scores considering the entire training set
    min_val = min(d.values())
    max_val = max(d.values())
    for key in d:
        d[key] = (d[key] - min_val) / (max_val - min_val)

    # then filter out the scores that are not in allowed_train_indices
    d = {k: v for k, v in d.items() if k in allowed_train_indices}

    return d

def find_sufficient_a(k, num_sampling):
    """
    Find the smallest multiplier 'a' such that choosing k items from a*k items
    provides more combinations than num_sampling.
    
    This is used to ensure enough diversity in random selection strategies.
    
    Args:
        k (int): Number of items to select
        num_sampling (int): Minimum number of combinations needed
        
    Returns:
        int: Smallest value of 'a' where (a*k choose k) > num_sampling
    """
    # find the smallest n≥2 such that (nk choose k) > num_sampling
    a = 2
    while True:
        num_comb = math.comb(a*k, k)
        if num_comb > num_sampling: break
        a += 1
    return a