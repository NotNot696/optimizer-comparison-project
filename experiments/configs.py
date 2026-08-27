
from typing import Dict, List, Any


OPTIMIZER_CONFIGS: List[Dict[str, Any]] = [
    {
        'name': 'sgd',
        'kwargs': {
            'learning_rate': 0.01,
            'batch_size': 20,
            'epochs': 200,
            'verbose': False
        },
        'color':'#1f77b4',  
        'marker': 'o'
    },
    {
        'name': 'momentum',
        'kwargs': {
            'learning_rate': 0.01,
            'alpha': 0.9,
            'batch_size': 20,
            'epochs': 200,
            'verbose': False
        },
        'color': '#ff7f0e',  
        'marker': 's'
    },
    {
        'name': 'nesterov',
        'kwargs': {
            'learning_rate': 0.01,
            'alpha': 0.9,
            'batch_size': 20,
            'epochs': 200,
            'verbose': False
        },
        'color': '#2ca02c',  
        'marker': '^'
    },
    {
        'name': 'adagrad',
        'kwargs': {
            'learning_rate': 0.01,
            'batch_size': 20,
            'epochs': 200,
            'verbose': False
        },
        'color': '#d62728',  
        'marker': 'D'
    },
    {
        'name': 'rmsprop',
        'kwargs': {
            'learning_rate': 0.01,
            'rho': 0.9,
            'batch_size': 20,
            'epochs': 200,
            'verbose': False
        },
        'color': '#9467bd',  
        'marker': 'p'
    },
    {
        'name': 'adam',
        'kwargs': {
            'learning_rate': 0.001,
            'beta1': 0.9,
            'beta2': 0.999,
            'batch_size': 20,
            'epochs': 200,
            'verbose': False
        },
        'color': '#8c564b', 
        'marker': '*'
    }
]



DATASET_CONFIGS: Dict[str, Dict] = {
    'linear': {
        'n_samples': 100,
        'w_true': 3.0,
        'b_true': 4.0,
        'noise_std': 1.5,
        'x_range': (0, 2)
    },
    'polynomial': {
        'n_samples': 100,
        'degree': 3,
        'noise_std': 1.0,
        'x_range': (-2, 2)
    },
    'high_dim': {
        'n_samples': 100,
        'n_features': 10,
        'noise_std': 0.5
    },
    'noisy': {
        'n_samples': 100,
        'w_true': 3.0,
        'b_true': 4.0,
        'noise_std': 3.0,
        'x_range': (0, 2)
    }
}



TRAIN_CONFIGS: Dict[str, Any] = {
    'batch_size': 20,
    'epochs': 200,
    'verbose': True,
    'seed': 42
}


OUTPUT_CONFIGS: Dict[str, str] = {
    'results_dir': 'outputs/experiments',
    'plots_dir': 'outputs/plots',
    'tables_dir': 'outputs/tables',
    'reports_dir': 'outputs/reports'
}


def get_optimizer_names() -> List[str]:
   
    return [config['name'] for config in OPTIMIZER_CONFIGS]


def get_optimizer_config(name: str) -> Dict:
   
    for config in OPTIMIZER_CONFIGS:
        if config['name'] == name:
            return config
    raise ValueError(f"Optimizer '{name}' not found")


def get_dataset_config(name: str) -> Dict:
    
    if name not in DATASET_CONFIGS:
        raise ValueError(f"Dataset '{name}' not found")
    return DATASET_CONFIGS[name]