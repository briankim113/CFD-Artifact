import numpy as np
import pandas as pd
import time
import torch
from sklearn.neighbors import NearestNeighbors
from torchvision.models import feature_extraction

from constants import DEVICE
from utils import normalize_dict
from args import LBCArgs
from linear_bias_certification import perturbation, dataset, linear_eq, exact_solver

"""
This module implements various scoring methods to identify influential training examples
for counterfactual dataset generation. It provides three main scoring approaches:

1. Linear regression surrogate model (yl_scoring): Uses modified version of Meyer et al.
   to score training examples based on their impact in a linear regression model.

2. Activation pattern similarity (ya_scoring): Scores training examples based on similarity 
   of neural network activation patterns between test and training instances.

3. Input distance (dist_scoring): Scores training examples based on their proximity to 
   the test instance in feature space.

These scoring methods are combined to identify training samples that, 
when their labels are modified, are likely to produce effective CFDs.
"""

# Scoring 1: by linear regression surrogate model
def yl_scoring(dataset_args, test_idx, lbc_args):
    """
    Score training examples using a linear regression surrogate model.
    
    This function identifies training examples that have the most influence on a linear regression model's 
    prediction for the test instance. Training examples are scored based on their impact in the linear model.
    
    Args:
        dataset_args: Object containing dataset parameters
        test_idx (int): Index of the test instance to explain
        lbc_args (LBCArgs): Configuration parameters for Linear Bias Certification
        
    Returns:
        tuple:
            - lr_sorted_idx (list): Indices of training examples sorted by influence score
            - lr_dict (dict): Dictionary mapping training indices to their influence scores
    """
    solver, _ = lbc_solve(dataset_args.dataset_name, dataset_args.X_train, dataset_args.y_train, dataset_args.X_test, dataset_args.y_test, test_idx, lbc_args, range(len(dataset_args.X_train)))
    lr_sorted_idx = solver.sorted_y_train_indices
    lr_dict = {idx: solver.matr_prod_x_abs[0,idx] for idx in lr_sorted_idx}
    return lr_sorted_idx, lr_dict

# use LBC to return the solver which contains:
# 1) the number of flips in the optimal linear regression ranking and 2) the list of labels in sorted order
def lbc_solve(dataset_name, X_train, y_train, X_test, y_test, test_idx, lbc_args, k_indices):
    """
    Use Linear Bias Certification (LBC) to solve for optimal training sample influence.
    
    This function applies the LBC algorithm to identify which training examples have
    the most impact on a linear regression model's prediction for a specific test instance.
    
    Args:
        dataset_name (str): Name of the dataset
        X_train (numpy.ndarray): Training features
        y_train (numpy.ndarray): Training labels
        X_test (numpy.ndarray): Test features
        y_test (numpy.ndarray): Test labels
        test_idx (int): Index of the test instance to explain
        lbc_args (LBCArgs): Configuration parameters for Linear Bias Certification
        k_indices (list): Indices of training samples to consider
        
    Returns:
        tuple:
            - solver (exact_solver.Exact_Solver): LBC solver containing influence scores
            - solve_time (float): Time taken to solve in seconds
    """
    print("---run_lbc---")

    solve_start = time.time()

    # read in the data for LBC
    X_train_pd, y_train_pd, X_test_pd, y_test_pd = pd.DataFrame(X_train), pd.DataFrame(y_train), pd.DataFrame(X_test), pd.DataFrame(y_test)

    target = perturbation.Target(lbc_args.target_index, lbc_args.target_val, lbc_args.target_dir)    
    data_obj = dataset.Dataset(dataset_name, lbc_args.data_train, lbc_args.data_test, "", target, lbc_args) # label_col doesn't matter because our data is originally numpy turned into pandas
    data_obj.add_intercept_column(X_train_pd, X_test_pd)
    X_train_np, y_train_np, X_test_np, y_test_np = np.matrix(X_train_pd), np.matrix(y_train_pd), np.matrix(X_test_pd), np.matrix(y_test_pd)

    # linearexact.main() - call solver
    lin_reg = linear_eq.Linear_Regression(dataset_name, X_train_np, y_train_np, X_test_np, y_test_np, lbc_args)
    solver = exact_solver.Exact_Solver(lin_reg, data_obj, target, lbc_args)

    # linearexact.main() - get y_train_prime
    solver.find_perturbation(test_idx, k_indices)
    solve_end = time.time()
    solve_time = solve_end - solve_start

    if solver.perturbation_size == -1:  # -1 means y_train_prime not found
        solver.k = solver.max_label_flips

    else:   # y_train_prime found
        solver.k = len(solver.perturbation_indices)

    return solver, solve_time

# Scoring 2: by activation pattern similarity
def ya_scoring(exp_args, X_train, model, return_nodes, x_test): #, activation):
    """
    Score training examples based on activation pattern similarity with test instance.
    
    This function compares neural network activation patterns between a test instance
    and all training instances to identify training examples with similar activation
    behaviors, which may have high influence on the model's decision.
    
    Args:
        exp_args: Object containing experiment configuration parameters
        X_train (numpy.ndarray): Training features
        model (torch.nn.Module): Neural network model
        return_nodes (dict): Dictionary specifying which layers to extract activations from
        x_test (torch.Tensor): Test instance features
        
    Returns:
        tuple:
            - sim_score_sorted_idx (list): Indices of training examples sorted by activation similarity
            - sim_score_dict (dict): Dictionary mapping training indices to their similarity scores
    """
    threshold = 0

    # first, get activation behavior of x_test tensor
    activation_behavior_test = get_activation_behavior(x_test, model, return_nodes, threshold)

    # then, get activation behavior of X_train tensor
    X_train_tensor = torch.tensor(X_train, dtype=torch.float).to(DEVICE)
    activation_behavior_train_all = get_activation_behavior(X_train_tensor, model, return_nodes, threshold)

    # finally, use the activation behavior to calculate similarity scores
    sim_score_dict = {}

    # every pairwise comparison between x_test and each x_train in X_train
    for train_idx in range(len(X_train)):
        activation_behavior_train = {}
        for layer in list(activation_behavior_train_all.keys()):
            behavior_list = activation_behavior_train_all[layer]
            activation_behavior_train[layer] = behavior_list[train_idx]
        sim_scores = activation_sim_score(exp_args, activation_behavior_test, activation_behavior_train)
        sim_score_dict[train_idx] = sim_scores["total"]

    # sort in a decreasing manner
    sim_score_sorted_idx = sorted(sim_score_dict, key=sim_score_dict.get, reverse=True)

    return sim_score_sorted_idx, sim_score_dict

def get_activation_behavior(input_tensor, model, return_nodes, threshold):
    """
    Extract activation patterns from a neural network for the given input.
    
    This function determines which neurons are active (above threshold) or
    inactive (below threshold) for a given input, creating a binary activation map.
    
    Args:
        input_tensor (torch.Tensor): Input data for activation extraction
        model (torch.nn.Module): Neural network model
        return_nodes (dict): Dictionary specifying which layers to extract activations from
        threshold (float): Threshold value for determining active vs. inactive neurons
    
    Returns:
        dict: Dictionary mapping layer names to binary activation patterns (0=inactive, 1=active)
    """
    # specify what nodes to return from the model (return nodes are initialized as every pre-activation neurons when we trained the original model)
    model_extract = feature_extraction.create_feature_extractor(model, return_nodes=return_nodes)
    # use model_extract to get the actual outputs of affine sum at every hidden layer pre-activation
    activation_behavior = model_extract(input_tensor)

    # 0 (inactive) if below the threshold, 1 (active) if above the threshold
    for key, tensor in activation_behavior.items():
        activation_behavior[key] = (tensor >= threshold).int().detach().cpu().numpy()

    return activation_behavior

def activation_sim_score(exp_args, activation_test, activation_train):
    """
    Calculate the similarity score between activation patterns of test and training instances.
    
    The similarity score measures how similar the neural activations are between two instances,
    optionally with a decay weight that gives more importance to later layers.
    
    Args:
        exp_args: Object containing experiment configuration parameters
        activation_test (dict): Activation patterns for a test instance
        activation_train (dict): Activation patterns for a training instance
    
    Returns:
        dict: Dictionary containing similarity scores for each layer and a total score
    """
    sim_scores = {"total": 0}
    for key in activation_test.keys():
    
        if exp_args.decay:
            # Calculate the similarity score for the current key, with decay weight
            # Last layer gets full weight, second-to-last layer gets half weight, and so on
            key_num = int(key.replace('hidden', '')) # extract the number from the key name (assuming the format is 'hiddenX')
            weight = 1 / (2 ** (len(activation_test.keys()) - key_num - 1))
            sim_scores[key] = weight * np.sum(activation_test[key] == activation_train[key]) / np.prod(activation_test[key].shape)
            # print(key, weight, sim_scores[key])

        else:
            # Calculate the similarity score for the current key, without decay weight
            sim_scores[key] = np.sum(activation_test[key] == activation_train[key]) / np.prod(activation_test[key].shape)
            # print(key, sim_scores[key])

        # Add the similarity score to the total score
        sim_scores["total"] += sim_scores[key]


    return sim_scores

def return_scoring(dataset_args, exp_args, test_idx, x_test, allowed_train_indices):
    """
    Run only the relevant scoring method based on ablation parameter.
    
    This function selects and runs the appropriate scoring method(s) based on the ablation parameter:
    - 0: Combined score using linear regression (yl) and activation pattern (ya)
    - 1: Linear regression surrogate model only (yl)
    - 2: Activation pattern similarity only (ya)
    - 3: Distance-based scoring only (dist)
    - 4: Data attribution/influence function (dattri)
    
    Args:
        dataset_args: Object containing dataset parameters
        exp_args: Object containing experiment configuration parameters
        test_idx (int): Index of the test instance to explain
        x_test (torch.Tensor): Test instance features
        allowed_train_indices (list): List of training indices to consider
        
    Returns:
        list: Sorted list of training indices ranked by influence score
    """
    # Run only the necessary scoring methods based on ablation parameter
    if exp_args.ablation == 0 or exp_args.ablation == 1:  # Need yl scoring for ablation 0 or 1
        # 1. lr_dict = {training index: z score}
        lbc_args = LBCArgs(dataset_args)  # set up lbc_args
        _, sort_yl_dict = yl_scoring(dataset_args, test_idx, lbc_args)
        normalized_sort_yl_dict = normalize_dict(sort_yl_dict, allowed_train_indices)
    
    if exp_args.ablation == 0 or exp_args.ablation == 2:  # Need ya scoring for ablation 0 or 2
        # 2. activ_dict = {training index: activation score}
        _, sort_ya_dict = ya_scoring(exp_args, dataset_args.X_train, dataset_args.model, dataset_args.return_nodes, x_test)
        normalized_sort_ya_dict = normalize_dict(sort_ya_dict, allowed_train_indices)
    
    if exp_args.ablation == 3:  # Need distance scoring for ablation 3
        # 3. distance_dict = {training index: distance score}
        _, sort_dist_dict = dist_scoring(dataset_args.X_train, test_idx)
        normalized_sort_dist_dict = normalize_dict(sort_dist_dict, allowed_train_indices)

    if exp_args.ablation >= 4 and exp_args.ablation <= 7:  # Need dattri scoring for ablation 4,5,6,7
        # dattri_dict = {training index: dattri score}
        # 4: "explicit": IFAttributorExplicit
        # 5: "cg": IFAttributorCG
        # 6: "lissa": IFAttributorLiSSA
        # 7: "arnoldi": IFAttributorArnoldi
        _, sort_dattri_dict = influence_scoring_targeted(dataset_args, test_idx, exp_args.ablation)
        normalized_sort_dattri_dict = normalize_dict(sort_dattri_dict, allowed_train_indices)
        print(f"first 10 dattri scored indices: {list(normalized_sort_dattri_dict.keys())[:5]}")
        print(f"first 10 dattri scores: {list(normalized_sort_dattri_dict.values())[:5]}")

    # Create the appropriate final dictionary based on ablation parameter
    if exp_args.ablation == 0:  # default, use combined score
        sort_avg_dict = {k: (normalized_sort_yl_dict[k] + normalized_sort_ya_dict[k]) for k in allowed_train_indices}
        final_dict = sort_avg_dict
    elif exp_args.ablation == 1:
        final_dict = normalized_sort_yl_dict
    elif exp_args.ablation == 2:
        final_dict = normalized_sort_ya_dict
    elif exp_args.ablation == 3:
        final_dict = normalized_sort_dist_dict
    elif exp_args.ablation >= 4 and exp_args.ablation <= 7:
        final_dict = normalized_sort_dattri_dict
    else:
        raise ValueError("Invalid ablation value")  # sanity check
    
    # now sort the final_dict by value, where the highest value is the first
    filtered_scored_indices = [int(i) for i in sorted(final_dict, key=final_dict.get, reverse=True)]
    if exp_args.verbose: 
        print(f"first 5 scored indices: {filtered_scored_indices[:5]}")
    
    return filtered_scored_indices, final_dict


# an alternative scoring by input distance for comparison
def dist_scoring(X_train, test_idx):
    """
    Score training examples based on their distance from the test instance in feature space.
    
    This function calculates the Euclidean distance between the test instance and all
    training instances, providing a proximity-based ranking of training examples.
    
    Args:
        X_train (numpy.ndarray): Training features
        test_idx (int): Index of the test instance to explain
        
    Returns:
        tuple:
            - indices_ravel (numpy.ndarray): Indices of training examples sorted by distance
            - near_distances_dict (dict): Dictionary mapping training indices to their distance scores
    """
    k = len(X_train)
    X_array = np.asarray(X_train).reshape(-1, X_train.shape[-1]) # turn it into 2D numpy array

    nbrs = NearestNeighbors(n_neighbors=k, algorithm='auto').fit(X_array) # defaults to: metric='minkowski', p=2
    distances, indices = nbrs.kneighbors([X_array[test_idx]])

    # already sorted from near to far
    distances_ravel, indices_ravel = np.ravel(distances), np.ravel(indices)
    near_distances_dict = {idx:distance for idx, distance in zip(indices_ravel, distances_ravel)}

    return indices_ravel, near_distances_dict


### DATA ATTRIBUTION / INFLUENCE FUNCTIONS
from dattri.algorithm.influence_function import (
    IFAttributorArnoldi,
    IFAttributorCG,
    IFAttributorExplicit,
    IFAttributorLiSSA,
)

from functools import partial
ATTRIBUTOR_MAP = {
    "explicit": partial(IFAttributorExplicit, regularization=0.01),
    "cg": partial(IFAttributorCG, regularization=0.01),
    "lissa": partial(IFAttributorLiSSA, recursion_depth=100),
    "arnoldi": partial(IFAttributorArnoldi, regularization=0.01, max_iter=10),
}

from dattri.task import AttributionTask

def influence_scoring_targeted(dataset_args, test_idx, ablation):
    print("---influence_scoring---")
    print(dataset_args.X_train.shape)
    print(dataset_args.y_train.shape)

    model = dataset_args.model.to(DEVICE)

    # NOTE: THEY EASILY RUN OUT OF TIME OR MEMORY BUDGET IN THE CITED PAPER ON RESNET-9 MODELS
    if ablation == 4:
        method = "explicit"
    elif ablation == 5:
        method = "cg"
    elif ablation == 6:
        method = "lissa"
    elif ablation == 7:
        method = "arnoldi"
    else:
        raise ValueError("Invalid ablation value for dattri")  # sanity check
    print(f"using {method} method for data attribution")


    train_loader = torch.utils.data.DataLoader(
        dataset=torch.utils.data.TensorDataset(
            torch.tensor(dataset_args.X_train, dtype=torch.float), 
            torch.tensor(dataset_args.y_train, dtype=torch.int)
        ),
    )

    X_test_reshaped = dataset_args.X_test[test_idx].reshape(1, -1)
    y_test_reshaped = dataset_args.y_test[test_idx].reshape(1, -1)

    print(f"test_idx: {test_idx}")
    print(dataset_args.X_test[test_idx])
    print(dataset_args.y_test[test_idx])
    print(X_test_reshaped.shape)
    print(y_test_reshaped.shape)

    test_loader = torch.utils.data.DataLoader(
        dataset=torch.utils.data.TensorDataset(
            torch.tensor(X_test_reshaped, dtype=torch.float),
            torch.tensor(y_test_reshaped, dtype=torch.int)
        ),
    )


    def f(params, data_target_pair):
        x, y = data_target_pair
        loss = torch.nn.BCEWithLogitsLoss()
        yhat = torch.func.functional_call(model, params, x)
        return loss(yhat, y)

    task = AttributionTask(loss_func=f,
                        model=model,
                        checkpoints=model.state_dict())

    attributor = ATTRIBUTOR_MAP[method](
        task=task,
        device=DEVICE,
    )

    attributor.cache(train_loader)

    with torch.no_grad():
        score = attributor.attribute(train_loader, test_loader)
        
    sorted_scores, indices = torch.sort(score.flatten(), descending=True)
    print(sorted_scores)
    print(indices)

    return indices, {idx: score for idx, score in zip(indices, sorted_scores)}