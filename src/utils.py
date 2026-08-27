import csv
import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from tabulate import tabulate

sns.set_style("whitegrid")
sns.set_palette("husl")

def plot_loss_comparison(
    histories: Dict[str, Dict[str, List]],
    title: str = "Loss Comparison",
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[str] = None
) -> None:
    for name, data in histories.items():
        loss = data.get("loss", [])
        if loss:
            epochs = range(1, len(loss) + 1)
            plt.plot(epochs, loss, label=name, linewidth=2, alpha=0.8)

    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(loc="best", fontsize=10)
    plt.grid(True, alpha=0.3)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to {save_path}")

    plt.show()

def plot_param_comparison(
    histories: Dict[str, Dict[str, List]],
    param_name: str = "w",
    true_value: Optional[float] = None,
    title: str = "Parameter Comparison",
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[str] = None
) -> None:
    plt.figure(figsize=figsize)

    for name, data in histories.items():
        values = data.get(param_name, [])
        if values:
            epochs = range(1, len(values) + 1)
            plt.plot(epochs, values, label=name, linewidth=2, alpha=0.8)

    if true_value is not None:
        plt.axhline(y=true_value, color="black", linestyle="--", alpha=0.7, label=f"True {param_name}={true_value}")

    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel(f"{param_name} value", fontsize=12)
    plt.title(title, fontsize=10)
    plt.grid(True, alpha=0.3)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to {save_path}")

    plt.show()

def plot_subplots_comparison(
    histories: Dict[str, Dict[str, List]],
    true_w: Optional[float] = None,
    true_b: Optional[float] = None,
    figsize: Tuple[int, int] = (15, 10),
    save_path: Optional[str] = None
    ) -> None:
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    colors = plt.cm.tab10(np.linspace(0,1, len(histories)))

    ax = axes[0,0]
    for i, (name, data) in enumerate(histories.items()):
        loss = data.get("loss", [])
        if loss:
            epochs = range(1, len(loss) + 1)
            ax.plot(epochs, loss, label=name, color=colors[i], linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss Comparison")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    for i, (name, data) in enumerate(histories.items()):
        w = data.get("w", [])
        if w:
            epochs = range(1, len(w) + 1)
            ax.plot(epochs, w, label=name, color=colors[i], linewidth=2)
    if true_w is not None:
        ax.axhline(y=true_w, color="black", linestyle="--", alpha=0.7, label=f"True w={true_w}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("w value")
    ax.set_title("Weight (w) Comparison")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    for i, (name, data) in enumerate(histories.items()):
        b = data.get("b", [])
        if b:
            epochs = range(1, len(b) + 1)
            ax.plot(epochs, b, label=name, color=colors[i], linewidth=2)
    if true_b is not None:
        ax.axhline(y=true_b, color="black", linestyle="--", alpha=0.7, label=f"True b={true_b}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("b value")
    ax.set_title("Bias (b) Comparison")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    for i, (name, data) in enumerate(histories.items()):
        loss = data.get("loss", [])
        if loss:
            epochs = range(1, min(50, len(loss)) + 1)
            ax.plot(epochs, loss[:50], label=name, color=colors[i], linewidth=2)
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss")
    ax.set_title("Loss Comparison (First 50 Epochs)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()

def save_results(
    results: Dict[str, Dict],
    output_dir: str = "outputs"
) -> None:
   
    os.makedirs(output_dir, exist_ok=True)

    
    json_path = os.path.join(output_dir, "results.json")
    with open(json_path, "w") as f:
        results_serializable = {}
        for name, data in results.items():
            results_serializable[name] = {}
            for key, value in data.items():
                if isinstance(value, np.ndarray):
                    results_serializable[name][key] = value.tolist()
                elif isinstance(value, dict):
                    results_serializable[name][key] = {}
                    for k, v in value.items():
                        if isinstance(v, np.ndarray):
                            results_serializable[name][key][k] = v.tolist()
                        else:
                            results_serializable[name][key][k] = v
                else:
                    results_serializable[name][key] = value
        json.dump(results_serializable, f, indent=2, default=str)
    print(f"Results saved to {json_path}")

  
    csv_path = os.path.join(output_dir, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Optimizer", "Final Loss", "Final w", "Final b", "Time (s)"])
        
        for name, data in results.items():
            if not data:
                continue
            
            if "results" in data:
                results_data = data["results"]
            else:
                results_data = data
            
            loss = results_data.get("loss", [])
            w = results_data.get("w", [])
            b = results_data.get("b", [])
            
            writer.writerow([
                name,
                f"{loss[-1]:.6f}" if loss else "N/A",
                f"{w[-1]:.4f}" if w else "N/A",
                f"{b[-1]:.4f}" if b else "N/A",
                f"{results_data.get('time', 0):.4f}"
            ])
    print(f" Summary saved to {csv_path}")

def create_summary_table(
    results: Dict[str, Dict],
    true_w: Optional[float] = None,
    true_b: Optional[float] = None
) -> None:
    headers = ["Optimizer", "Final Loss", "Final w", "Final b"]

    if true_w is not None:
        headers.append("w Error")
    if true_b is not None:
        headers.append("b Error")

    table = []

    for name, data in results.items():
        loss = data.get("loss", [])
        w = data.get("w", [])
        b = data.get("b", [])

        row = [
            name,
            f"{loss[-1]:.6f}" if loss else "N/A",
            f"{w[-1]:.4f}" if w else "N/A",
            f"{b[-1]:.4f}" if b else "N/A"
        ]
        if true_w is not None and w:
            row.append(f"{abs(w[-1] - true_w):.4f}")
        if true_b is not None and b:
            row.append(f"{abs(b[-1] - true_b):.4f}")
        
        table.append(row)
    
    table.sort(key=lambda x: float(x[1]) if x[1] != "N/A" else float('inf'))
    
    print("\n" + "=" * 70)
    print("SUMMARY TABLE")
    print("=" * 70)
    print(tabulate(table, headers=headers, tablefmt="grid"))
    print("=" * 70)