import csv, os, time
from collections import OrderedDict

import torch
from torch.utils.data import TensorDataset
import numpy as np

from constants import DEVICE
from utils import logits_to_binary_classification

"""
This module implements neural network model functionality.
It includes model definition, training, evaluation, and prediction utilities
for both original and counterfactual (prime) models.
"""

class NeuralNetwork(torch.nn.Module):
    """
    Neural network model for binary classification.
    
    The network architecture consists of multiple fully connected layers with ReLU activations,
    followed by a single output node for binary classification. The architecture is configured
    via experiment arguments (layer size, number of layers).
    
    Args:
        exp_args: Object containing experiment configuration parameters (layer_size, num_layers)
        dataset_args: Object containing dataset parameters, used to determine input size
    """
    def __init__(self, exp_args, dataset_args):
        super().__init__()

        input_size = dataset_args.X_train.shape[1]
        layer_size = exp_args.layer_size
        num_layers = exp_args.num_layers
        func = torch.nn.ReLU()

        # Define layers
        layers = []
        layers.append(('linear_0', torch.nn.Linear(input_size, layer_size)))
        layers.append(('activation_0', func))
        
        for i in range(1, num_layers):
            layers.append((f'linear_{i}', torch.nn.Linear(layer_size, layer_size)))
            layers.append((f'activation_{i}', func))

        layers.append((f'linear_{num_layers}', torch.nn.Linear(layer_size, 1))) # 1 output node for binary classification

        # Sequential model
        self.linear_relu_stack = torch.nn.Sequential(
            OrderedDict(layers)
        )

    def forward(self, x):
        """
        Forward pass through the neural network.
        
        Args:
            x (torch.Tensor): Input tensor of shape [batch_size, input_size]
            
        Returns:
            torch.Tensor: Raw logits output (pre-sigmoid) of shape [batch_size, 1]
        """
        z = self.linear_relu_stack(x)            
        return z # logits
    
    def predict(self, x):
        """
        Make binary predictions using the model.
        
        Args:
            x (torch.Tensor): Input tensor of shape [batch_size, input_size]
            
        Returns:
            torch.Tensor: Binary predictions (0 or 1) of shape [batch_size, 1]
        """
        predictions = self.forward(x)
        predictions_binary = (predictions > 0).type(torch.float)
        return predictions_binary


############## exposed functions
def create_and_train_model(exp_args, dataset_args, isPrime=False, y_train_prime=None):
    """
    Train a neural network for the given dataset, optionally with modified labels.
    
    This function handles the complete training process, including data preparation, 
    model initialization, training, and evaluation. If isPrime is True, the function 
    uses the modified training labels (y_train_prime) instead of the original labels.
    
    Args:
        exp_args: Object containing experiment configuration parameters
        dataset_args: Object containing dataset parameters
        isPrime (bool, optional): Whether this is a counterfactual (prime) model. Defaults to False.
        y_train_prime (numpy.ndarray, optional): Modified training labels for counterfactual model. 
            Required if isPrime is True. Defaults to None.
            
    Returns:
        tuple: 
            - model (NeuralNetwork): The trained neural network model
            - train_time (float): Time taken to train the model in seconds
    """
    # load data
    X_train, X_val, X_test = (torch.tensor(dataset_args.X_train, dtype=torch.float).to(DEVICE), 
                              torch.tensor(dataset_args.X_val, dtype=torch.float).to(DEVICE), 
                              torch.tensor(dataset_args.X_test, dtype=torch.float).to(DEVICE))
    y_val, y_test = (torch.tensor(dataset_args.y_val, dtype=torch.float).to(DEVICE), 
                     torch.tensor(dataset_args.y_test, dtype=torch.float).to(DEVICE))
    
    # use y_train_prime if isPrime
    if isPrime:
        y_train = torch.tensor(y_train_prime, dtype=torch.float).to(DEVICE)
    else:
        y_train = torch.tensor(dataset_args.y_train, dtype=torch.float).to(DEVICE)

    
    start_time = time.time()
    if exp_args.verbose: 
        print("Training started")
    
    # load datasets
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)

    # define model with the same initial weights
    model = NeuralNetwork(exp_args, dataset_args).to(DEVICE)
    model.load_state_dict(dataset_args.state_dict)
    if exp_args.verbose: 
        print(f"The model is on device: {next(model.parameters()).device}")

    # define loss and optimizer
    loss_fn = torch.nn.BCEWithLogitsLoss()  # takes raw-score logits for loss
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005) # lr default is 0.001

    # train and test model
    model = _train_model(exp_args, dataset_args, train_dataset, val_dataset, model, loss_fn, optimizer, num_epochs=exp_args.epochs, patience=10, isPrime=isPrime)
    _evaluate_model_on_test(exp_args, dataset_args, test_dataset, model, loss_fn, isPrime=isPrime)

    end_time = time.time()
    train_time = end_time - start_time
    if exp_args.verbose: 
        print("Training finished in", '{:.4f}'.format(train_time), "seconds \n\n")

    return model, train_time

def predict_single_instance(model, x_test, neg_class, isPrime=False):
    """
    Make a prediction for a single test point using the given model.
    
    Args:
        model (NeuralNetwork): Trained neural network model
        x_test (torch.Tensor): Single test instance features
        neg_class (int): Negative class label (0 or -1)
        isPrime (bool, optional): Whether this is a prediction from a counterfactual model. 
            Controls output message formatting. Defaults to False.
            
    Returns:
        tuple:
            - y_hat (float): Raw prediction value (logit)
            - y_hat_label (int): Binary class prediction (neg_class or 1)
    """
    model.eval()
    y_hat = model(x_test).item()
    threshold = 0                       # threshold=0 for pre-sigmoid
    if y_hat < threshold:
        y_hat_label = neg_class         # -1 or 0
    else:
        y_hat_label = 1                 # 1

    if not isPrime:
        print(f'y_hat: {y_hat:>8f}, y_hat_label: {y_hat_label}')
    else:
        print(f'y_hat_prime: {y_hat:>8f}, y_hat_prime_label: {y_hat_label}')

    return y_hat, y_hat_label

def create_and_train_model_prime_and_predict(x_test, exp_args, dataset_args, y_train_prime):
    """
    Train a network from counterfactual dataset with modified labels and get its prediction for a test point.
    
    This function creates a new model with the modified training labels (counterfactual dataset),
    trains it, and returns the prediction for the specified test instance.
    
    Args:
        x_test (torch.Tensor): Test instance features to get prediction for
        exp_args: Object containing experiment configuration parameters
        dataset_args: Object containing dataset parameters
        y_train_prime (numpy.ndarray): Modified training labels for the counterfactual model
        
    Returns:
        tuple:
            - y_hat_prime (float): Raw prediction value from the counterfactual model
            - y_hat_prime_label (int): Binary class prediction from the counterfactual model
            - model_prime (NeuralNetwork): The trained counterfactual model
            - train_time (float): Time taken to train the counterfactual model in seconds
    """
    model_prime, train_time = create_and_train_model(exp_args, dataset_args, isPrime=True, y_train_prime=y_train_prime)
    y_hat_prime, y_hat_prime_label = predict_single_instance(model_prime, x_test, dataset_args.neg_class, isPrime=True)

    return y_hat_prime, y_hat_prime_label, model_prime, train_time


############## helper functions for model.py
def _calculate_accuracy(outputs, labels):
    """
    Calculate classification accuracy from raw logits outputs.
    
    Args:
        outputs (torch.Tensor): Raw logits from the model of shape [batch_size, 1]
        labels (torch.Tensor): Ground truth binary labels of shape [batch_size, 1]
        
    Returns:
        float: Classification accuracy as a percentage (0-100)
    """
    probs = torch.sigmoid(outputs)
    preds = (probs > 0.5).type(torch.float)
    correct = (preds == labels).sum().item()
    accuracy = 100 * correct / len(labels)
    return accuracy

def _train_model(exp_args, dataset_args, train_dataset, val_dataset, model, loss_fn, optimizer, num_epochs, patience, isPrime):
    """
    Train a neural network model with early stopping based on validation loss.
    
    Args:
        exp_args: Object containing experiment configuration parameters
        dataset_args: Object containing dataset parameters
        train_dataset (TensorDataset): Dataset containing training features and labels
        val_dataset (TensorDataset): Dataset containing validation features and labels
        model (NeuralNetwork): The neural network model to train
        loss_fn (torch.nn.Module): Loss function to optimize
        optimizer (torch.optim.Optimizer): Optimizer for updating model parameters
        num_epochs (int): Maximum number of training epochs
        patience (int): Number of epochs to wait for improvement before early stopping
        isPrime (bool): Whether this is a counterfactual (prime) model
        
    Returns:
        NeuralNetwork: Trained model with best validation performance
    """
    X_train, y_train = train_dataset.tensors
    X_val, y_val = val_dataset.tensors

    if exp_args.verbose:
        print(f"Train dataset is on device: {X_train.device}")
        print(f"Val dataset is on device: {X_val.device}")
    
    # early stopping parameters
    best_val_loss = np.inf
    patience_counter = 0

    # training loop
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        # training phase
        optimizer.zero_grad()
        train_pred = model(X_train)
        train_loss = loss_fn(train_pred, y_train)
        train_loss.backward()
        optimizer.step()

        # calculate loss
        running_loss += train_loss.item() * X_train.size(0) # multiply by batch size

        # validation phase
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val)
            val_loss = loss_fn(val_pred, y_val)

        # early stopping
        if val_loss < best_val_loss: # save the best model
            best_val_loss = val_loss
            patience_counter = 0
            final_state_dict = model.state_dict()
        else:
            patience_counter +=1
            if patience_counter >= patience: # ran out of patience
                if exp_args.verbose: 
                    print(f"Early stopping at epoch {epoch+1}")
                break

    # load best model
    model.load_state_dict(final_state_dict)

    # calculate accuracy
    train_pred, val_pred = model(X_train), model(X_val)
    train_accuracy = _calculate_accuracy(train_pred, y_train)
    val_accuracy = _calculate_accuracy(val_pred, y_val)

    # print final stats
    print(f"Training finished")
    print(f" Best Validation Loss: {best_val_loss:.4f}")
    print(f" Train Accuracy: {train_accuracy:.2f}%, Validation Accuracy: {val_accuracy:.2f}%")

    if not isPrime:
        dataset_args.train_pred = train_pred
        dataset_args.val_pred = val_pred

        train_pred_classified = logits_to_binary_classification(dataset_args.train_pred)
        val_pred_classified = logits_to_binary_classification(dataset_args.val_pred)

        if exp_args.verbose:
            print("Writing csv files to save original network's predictions for train and val")
        
        if not os.path.exists(os.path.join(exp_args.subdirectory, "pred_orig_train.csv")):
            with open(os.path.join(exp_args.subdirectory, "pred_orig_train.csv"), "x", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["test_case", "true_label", "pred_label"])
                for i in range(len(train_pred_classified)):
                    writer.writerow([i, dataset_args.y_train[i][0], train_pred_classified[i][0]])
        
        if not os.path.exists(os.path.join(exp_args.subdirectory, "pred_orig_val.csv")):
            with open(os.path.join(exp_args.subdirectory, "pred_orig_val.csv"), "x", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["test_case", "true_label", "pred_label"])
                for i in range(len(val_pred_classified)):
                    writer.writerow([i, dataset_args.y_val[i][0], val_pred_classified[i][0]])

    return model

def _evaluate_model_on_test(exp_args, dataset_args, test_dataset, model, loss_fn, isPrime):
    """
    Evaluate a trained model on the test dataset.
    
    Args:
        exp_args: Object containing experiment configuration parameters
        dataset_args: Object containing dataset parameters
        test_dataset (TensorDataset): Dataset containing test features and labels
        model (NeuralNetwork): The trained neural network model to evaluate
        loss_fn (torch.nn.Module): Loss function for evaluation
        isPrime (bool): Whether this is a counterfactual (prime) model
        
    Returns:
        None: Test results are printed and optionally saved to CSV files
    """
    X_test, y_test = test_dataset.tensors

    model.eval()
    with torch.no_grad():

        # calculate loss
        test_pred = model(X_test)
        test_loss = loss_fn(test_pred, y_test)

        # calculate accuracy
        test_accuracy = _calculate_accuracy(test_pred, y_test)

        # print stats
        print(f" Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%")

    if not isPrime:
        dataset_args.test_pred = test_pred
        test_pred_classified = logits_to_binary_classification(dataset_args.test_pred)

        if exp_args.verbose:
            print("Writing csv files to save original network's predictions for test")
        
        if not os.path.exists(os.path.join(exp_args.subdirectory, "pred_orig_test.csv")):
            with open(os.path.join(exp_args.subdirectory, "pred_orig_test.csv"), "x", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["test_case", "true_label", "pred_label"])
                for i in range(len(test_pred_classified)):
                    writer.writerow([i, dataset_args.y_test[i][0], test_pred_classified[i][0]])

    return