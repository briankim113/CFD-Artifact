import copy

import numpy as np

# take the value of the y_train_orig at index idx, and save the flipped value to y_train_new at index idx
def label_flip(y_train_orig, y_train_new, neg_class, idx):
    if neg_class == 0:
        y_train_new[idx][0] = 1 - y_train_orig[idx][0] # 0 to 1, 1 to 0
    elif neg_class == -1:
        y_train_new[idx][0] = -y_train_orig[idx][0] # -1 to 1, 1 to -1


# do label_flip for some scored list
def list_flip(exp_args, dataset_args, y_train, max_label_flips, neg_class, filtered_scored_indices):
    y_train_prime = copy.deepcopy(y_train)
    index_queue = []

    indices_to_flip = filtered_scored_indices[:max_label_flips]
    if exp_args.verbose: 
        print(f"list_flip of size {len(indices_to_flip)}")
    
    for idx in indices_to_flip:
        index_queue.append(idx)
        label_flip(y_train, y_train_prime, neg_class, idx)

    if exp_args.verbose: 
        print("index_queue:", index_queue)
    return y_train_prime, index_queue


# do label_flip for random
def random_flip(exp_args, dataset_args, y_train, max_label_flips, neg_class, allowed_train_indices):
    y_train_prime = copy.deepcopy(y_train)
    index_queue = []

    # only flip the indices that are allowed to be flipped
    indices_to_flip = np.random.choice(allowed_train_indices, size=max_label_flips, replace=False)
    if exp_args.verbose: 
        print(f"random_flip of size {len(indices_to_flip)}")

    unused_indices = np.setdiff1d(np.arange(len(y_train)), indices_to_flip)
    
    for idx in indices_to_flip:
        index_queue.append(idx)
        label_flip(y_train, y_train_prime, neg_class, idx)

    return y_train_prime, index_queue, unused_indices