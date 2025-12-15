import torch

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Dataset categorization
SMALL_DATASETS = {'salary', 'student', 'german'}
LARGE_DATASETS = {'compas', 'default', 'bank', 'adult'}
ALL_DATASETS = SMALL_DATASETS.union(LARGE_DATASETS)

# Default training parameters
DEFAULT_SEED = 42
LABEL_FLIP_PERCENTAGE = 0.001  # 0.1% of training set
SMALL_DATASET_EPOCHS = 100
LARGE_DATASET_EPOCHS = 200

# Default flags
DEFAULT_DECAY = True
DEFAULT_FILTER = True

# Dataset configurations
DATASET_CONFIGS = {
    'adult': {
        'layer_size': 32,
        'num_layers': 2,
        'PA_column_no': 2,  # sex, where 0 = female, 1 = male
        'pos_label': 1,     # >50K
        'neg_label': 0
    },
    'bank': {
        'layer_size': 32,
        'num_layers': 2, 
        'PA_column_no': 1,  # marital, where 0 = married, 1 = non-married
        'pos_label': 1,     # subscribed
        'neg_label': 0
    },
    'default': {
        'layer_size': 32,
        'num_layers': 2,
        'PA_column_no': 1,  # sex, where 0 = male, 1 = female
        'pos_label': 0,     # not default
        'neg_label': 1
    },
    'compas': {
        'layer_size': 16,
        'num_layers': 2,
        'PA_column_no': 1,  # race, where 0 = white, 1 = non-white
        'pos_label': 0,     # no recidivism
        'neg_label': 1
    },
    'german': {
        'layer_size': 32, 
        'num_layers': 2,
        'PA_column_no': 9,  # sex, where 0 = female, 1 = male
        'pos_label': 1,     # good credit
        'neg_label': 0
    },
    'student': {
        'layer_size': 32,
        'num_layers': 2,
        'PA_column_no': 1,  # sex, where 0 = male, 1 = female
        'pos_label': 1,     # passed ≥10
        'neg_label': 0
    },
    'salary': {
        'layer_size': 4,
        'num_layers': 2,
        'PA_column_no': 2,  # sex, where 0 = male, 1 = female
        'pos_label': 1,     # ≥25K
        'neg_label': 0
    }
}