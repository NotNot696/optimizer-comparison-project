import os
import sys
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_generator import DataGenerator, generate_all_datasets, get_dataset_info
from src.optimizers import get_optimizer
from src.trainer import train_with_optimizer
from src.utils import (
    create_summary_table,
    plot_loss_comparison,
    plot_param_comparison,
    plot_subplots_comparison,
    save_results,
)


def run_experiment(
    optimizer_name: str,
    X: np.ndarray,
    y: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    **kwargs
) -> Tuple[Dict[str, List], float]:
    start_time = time.time()

    history, trainer = train_with_optimizer(
        optimizer_name=optimizer_name,
        X=X,
        y=y,
        X_val=X_val,
        y_val=y_val,
        **kwargs
    )
    elapsed_time = time.time() - start_time

    return history, elapsed_time

def run_all_experiments(
    datasets: Dict[str, Dict],
    optimizer_configs: List[Dict],
    output_dir: str = "outputs/experiments"
) -> Dict[str, Dict]:

    all_results = {}

    os.makedirs(output_dir, exist_ok=True)
    print("=" * 70)
    print("RUNNING ALL EXPERIMENTS")
    print("=" * 70)
    print(f"Number of datasets: {len(datasets)}")
    print(f"Number of optimizers: {len(optimizer_configs)}")
    print("=" * 70)
    
    for dataset_name, dataset in datasets.items():
        if dataset_name == "high_dim":
            print(f"\nSkipping {dataset_name} (not supported yet)")
            continue
        print(f"\n Dataset: {dataset_name}")
        print("-" * 50)

        X = dataset["x"]
        y = dataset["y"]

        X_norm, y_norm, X_mean, X_std = DataGenerator.normalize_data(X, y)

        true_w = dataset.get("w_true", None)
        true_b = dataset.get("b_true", None)

        dataset_results = {}

        for config in optimizer_configs:
            name = config["name"]
            kwargs = config.get("kwargs", {})

            print(f"   Running {name}")

            try:
                history, elapsed_time = run_experiment(
                    optimizer_name=name,
                    X=X_norm,
                    y=y_norm,
                    **kwargs
                )

                dataset_results[name] = {
                    "loss": history['loss'],
                    "w": history["w"],
                    "b": history["b"],
                    "time": elapsed_time,
                    "final_loss": history['loss'][-1],
                    "final_w": history["w"][-1],
                    "final_b": history["b"][-1]
                }
                print(f"   {name} completed in {elapsed_time:.4f}s")
                print(f"   Final Loss: {history['loss'][-1]:.6f}")

            except Exception as e:
                print(f"   {name} failed: {e}")
                dataset_results[name] = {
                    "loss": [],
                    "w": [],
                    "b": [],
                    "time": 0,
                    "final_loss": float('inf'),
                    "final_w": None,
                    "final_b": None,
                    "error": str(e)
                }

        all_results[dataset_name] = {
            "results": dataset_results,
            "true_w": true_w,
            "true_b": true_b,
            "X_mean": X_mean,
            "X_std": X_std
        }

        plot_subplots_comparison(
            histories=dataset_results,
            true_w=true_w if true_w is not None else None,
            true_b=true_b if true_b is not None else None,
            save_path=os.path.join(output_dir, f"{dataset_name}_comparison.png")

        )

        create_summary_table(
            results=dataset_results,
            true_w=true_w if true_w is not None else None,
            true_b=true_b if true_b is not None else None 
        )

    save_results(all_results, output_dir=output_dir)

    return all_results


def main():
    print("=" * 70)
    print("OPTIMIZER COMPARISON PROJECT")
    print("=" * 70)

    print("\n1. Generating datasets...")
    datasets = generate_all_datasets(seed=42)
    get_dataset_info(datasets)

    print("\n2. Setting up optimizers...")

    optimizer_configs = [
        {
            'name': 'sgd',
            'kwargs': {
                'learning_rate': 0.01,
                'batch_size': 20,
                'epochs': 200,
                'verbose': False
            }
        },
        {
            'name': 'momentum',
            'kwargs': {
                'learning_rate': 0.01,
                'alpha': 0.9,
                'batch_size': 20,
                'epochs': 200,
                'verbose': False
            }
        },
        {
            'name': 'nesterov',
            'kwargs': {
                'learning_rate': 0.01,
                'alpha': 0.9,
                'batch_size': 20,
                'epochs': 200,
                'verbose': False
            }
        },
        {
            'name': 'adagrad',
            'kwargs': {
                'learning_rate': 0.01,
                'batch_size': 20,
                'epochs': 200,
                'verbose': False
            }
        },
        {
            'name': 'rmsprop',
            'kwargs': {
                'learning_rate': 0.01,
                'rho': 0.9,
                'batch_size': 20,
                'epochs': 200,
                'verbose': False
            }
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
            }
        }
    ]

    print(f" Number of optimizers: {len(optimizer_configs)}")
    for config in optimizer_configs:
        print(f"   - {config['name']}")

    print("\n3. Running experiments...")
    print("=" * 70)

    results = run_all_experiments(
        datasets=datasets,
        optimizer_configs=optimizer_configs,
        output_dir="outputs/experiments"
    ) 

    print("\n" + "=" * 70)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print("\nResults saved to: outputs/experiments/")
    print("   - results.json: Full results in JSON format")
    print("   - summary.csv: Summary table in CSV format")
    print("   - *_comparison.png: Comparison plots for each dataset")
    
    return results


if __name__ == "__main__":
    main()