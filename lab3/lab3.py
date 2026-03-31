from collections import Counter
import numpy as np
import pandas as pd
import random as rd
import matplotlib.pyplot as plt


# --- Data Loading & Preprocessing ---
def read_dataset():
    columns = ['Buying', 'Maintenance', 'Doors', 'Persons', 'Lug_boot', 'Safety', 'Price']
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data"
    df = pd.read_csv(url, names=columns)

    # Convert categories to integers for faster NumPy processing
    # We store the mappings to decode them if needed
    for col in df.columns:
        df[col] = df[col].astype('category').cat.codes
    return df.to_numpy(), df.columns.tolist()


# --- Tree Components ---
class Node:
    def __init__(self, feature_idx=None, branches=None, prediction=None, fallback=None):
        self.feature_idx = feature_idx
        self.branches = branches or {}
        self.prediction = prediction
        self.fallback = fallback


# --- Optimized Gini Logic ---
def calculate_gini(labels):
    if len(labels) == 0: return 0.0
    # bincount is incredibly fast for integer arrays
    counts = np.bincount(labels)
    probs = counts[counts > 0] / len(labels)
    return 1.0 - np.sum(probs ** 2)


# --- Optimized Core Algorithm ---
def build_tree(data, features_indices, target_idx, strategy="gini"):
    labels = data[:, target_idx]

    # Base Case: Pure node
    if len(np.unique(labels)) <= 1:
        return Node(prediction=labels[0] if len(labels) > 0 else None)

    # Base Case: No features left
    if len(features_indices) == 0:
        return Node(prediction=np.argmax(np.bincount(labels)))

    fallback = np.argmax(np.bincount(labels))

    if strategy == "gini":
        best_gini = 1.0
        best_feat = features_indices[0]

        for f_idx in features_indices:
            # Weighted Gini calculation
            feat_values = data[:, f_idx]
            unique_vals = np.unique(feat_values)
            current_gini = 0.0

            for val in unique_vals:
                subset_labels = labels[feat_values == val]
                weight = len(subset_labels) / len(labels)
                current_gini += weight * calculate_gini(subset_labels)

            if current_gini < best_gini:
                best_gini = current_gini
                best_feat = f_idx
        feature_idx = best_feat
    else:
        feature_idx = rd.choice(features_indices)

    node = Node(feature_idx=feature_idx, fallback=fallback)

    # Recursive splitting
    remaining_features = [f for f in features_indices if f != feature_idx]
    for val in np.unique(data[:, feature_idx]):
        subset = data[data[:, feature_idx] == val]
        node.branches[val] = build_tree(subset, remaining_features, target_idx, strategy)

    return node


def predict(node, row):
    if node.prediction is not None:
        return node.prediction
    val = row[node.feature_idx]
    if val in node.branches:
        return predict(node.branches[val], row)
    return node.fallback


# --- Forest Logic ---
def build_forest(data, n_trees, feat_indices, target_idx, strategy='gini'):
    forest = []
    n_samples = data.shape[0]
    for _ in range(n_trees):
        # Bootstrap sampling using NumPy
        indices = np.random.choice(n_samples, n_samples, replace=True)
        subset = data[indices]
        tree = build_tree(subset, feat_indices, target_idx, strategy)
        forest.append(tree)
    return forest


# --- Execution ---
if __name__ == '__main__':
    data, col_names = read_dataset()
    target_idx = len(col_names) - 1
    feat_indices = list(range(target_idx))

    # Shuffle and Split
    np.random.seed(42)
    np.random.shuffle(data)
    split = int(0.8 * len(data))
    train, test = data[:split], data[split:]

    tree_counts = [1, 5, 10, 20, 50, 100]
    random_acc, gini_acc = [], []

    print("Building Optimized Forests... this will take a few seconds.")
    forest_rand = build_forest(train, max(tree_counts), feat_indices, target_idx, 'random')
    forest_gini = build_forest(train, max(tree_counts), feat_indices, target_idx, 'gini')

    # Data Collection Loop
    for count in tree_counts:
        # Evaluate Random Strategy
        rf_subset = forest_rand[:count]
        rf_preds = []
        for row in test:
            votes = [predict(t, row) for t in rf_subset]
            rf_preds.append(Counter(votes).most_common(1)[0][0])
        random_acc.append(np.mean(rf_preds == test[:, target_idx]))

        # Evaluate Gini Strategy
        gini_subset = forest_gini[:count]
        gini_preds = []
        for row in test:
            votes = [predict(t, row) for t in gini_subset]
            gini_preds.append(Counter(votes).most_common(1)[0][0])
        gini_acc.append(np.mean(gini_preds == test[:, target_idx]))

        print(f"Processed {count} trees.")

    # --- Plotting (OUTSIDE the loop) ---
    plt.figure(figsize=(10, 6))
    plt.plot(tree_counts, random_acc, marker='o', label='Random Splits', linestyle='--')
    plt.plot(tree_counts, gini_acc, marker='s', label='Gini Impurity Splits', color='green')

    plt.title("Random Forest: Random vs. Gini Selection", fontweight='bold')
    plt.xlabel("Number of Trees")
    plt.ylabel("Test Accuracy")
    plt.xticks(tree_counts)  # Show 1, 5, 10, etc.
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()