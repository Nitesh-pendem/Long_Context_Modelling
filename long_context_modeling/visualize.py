"""
Results table printing and plotting for the long-context modeling
experiments.
"""
import matplotlib.pyplot as plt

from . import config


def print_results_table(results, model_names=config.MODEL_NAMES,
                         target_lengths=config.TARGET_LENGTHS):
    """Print a formatted accuracy/time table across sequence lengths."""
    header = f"{'Model':<16} | " + " ".join(
        f"{'Acc@' + str(tl):>9}" for tl in target_lengths
    ) + " | " + " ".join(f"{'Time@' + str(tl):>10}" for tl in target_lengths)
    print(header)
    print("-" * len(header))
    for name in model_names:
        accs = results[name]["acc"]
        times = results[name]["time"]
        acc_str = " ".join(f"{a:>9.3f}" for a in accs)
        time_str = " ".join(f"{t:>10.1f}" for t in times)
        print(f"{name:<16} | {acc_str} | {time_str}")


def plot_results(results, model_names=config.MODEL_NAMES,
                  target_lengths=config.TARGET_LENGTHS):
    """Accuracy vs sequence length, and training time vs sequence length."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = ['#2196F3', '#F44336', '#4CAF50', '#FF9800']
    markers = ['o', 's', '^', 'D']

    # Plot 1: Accuracy vs Sequence Length
    ax = axes[0]
    for i, name in enumerate(model_names):
        ax.plot(target_lengths, results[name]["acc"],
                label=name, color=colors[i % len(colors)], marker=markers[i % len(markers)],
                linewidth=2, markersize=8)
    ax.set_xlabel("Sequence Length", fontsize=12)
    ax.set_ylabel("Test Accuracy", fontsize=12)
    ax.set_title("Accuracy vs Sequence Length", fontsize=13, fontweight='bold')
    ax.set_xticks(target_lengths)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.4, 1.0])

    # Plot 2: Training Time vs Sequence Length
    ax = axes[1]
    for i, name in enumerate(model_names):
        ax.plot(target_lengths, results[name]["time"],
                label=name, color=colors[i % len(colors)], marker=markers[i % len(markers)],
                linewidth=2, markersize=8)
    ax.set_xlabel("Sequence Length", fontsize=12)
    ax.set_ylabel("Avg Training Time per Epoch (s)", fontsize=12)
    ax.set_title("Training Time vs Sequence Length", fontsize=13, fontweight='bold')
    ax.set_xticks(target_lengths)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
