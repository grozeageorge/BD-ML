import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.backend_bases import MouseEvent
from matplotlib.widgets import Button


def read_dataset(nr_points):
    url = "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/master/inst/extdata/penguins.csv"
    df = pd.read_csv(url)
    df = df.dropna(subset=['bill_length_mm', 'flipper_length_mm', 'species'])
    df_sample = df.sample(n=nr_points, random_state=42)
    x = df_sample['bill_length_mm'].values
    y = df_sample['flipper_length_mm'].values
    classes = df_sample['species'].astype('category').cat.codes.values
    return x, y, classes


def k_nn():
    colors = ['blue', 'green', 'red']
    nr_points: int = 100
    x, y, classes = read_dataset(nr_points)

    fig, ax = plt.subplots(figsize=(10, 10))
    fig.subplots_adjust(bottom=0.20)

    for i in range(nr_points):
        ax.scatter(x[i], y[i], color=colors[classes[i]], s=80, edgecolors='black')

    ax.set_xlim(30, 65)
    ax.set_ylim(160, 240)
    ax.set_title("K-NN: Penguin Species", fontsize=14, fontweight='bold')
    ax.set_xlabel("Bill Length (mm)")
    ax.set_ylabel("Flipper Length (mm)")

    current_k = [5]
    current_mode = ['Unweighted']
    clicked_points = []
    star_plots = []

    ax_minus = fig.add_axes([0.35, 0.10, 0.08, 0.05])
    ax_plus = fig.add_axes([0.57, 0.10, 0.08, 0.05])
    ax_mode = fig.add_axes([0.35, 0.03, 0.30, 0.05])

    btn_minus = Button(ax_minus, '-')
    btn_plus = Button(ax_plus, '+')
    btn_mode = Button(ax_mode, 'Mode: Unweighted')

    k_label = fig.text(0.5, 0.125, f"K = {current_k[0]}", ha='center', va='center', fontsize=14, fontweight='bold')

    def update_predictions():
        for star in star_plots:
            star.remove()
        star_plots.clear()

        k = current_k[0]
        mode = current_mode[0]

        for px, py in clicked_points:
            distances = np.sqrt((x - px) ** 2 + (y - py) ** 2)
            nearest_indices = np.argsort(distances)[:k]
            nearest_classes = classes[nearest_indices]

            if mode == 'Unweighted':
                predicted_class = np.argmax(np.bincount(nearest_classes, minlength=len(colors)))
            else:
                nearest_distances = distances[nearest_indices]
                weights = 1.0 / (nearest_distances ** 2 + 1e-10)
                predicted_class = np.argmax(np.bincount(nearest_classes, weights=weights, minlength=len(colors)))

            star = ax.scatter(px, py, color=colors[predicted_class], marker='*', edgecolors='black', zorder=5, s=300)
            star_plots.append(star)

        fig.canvas.draw_idle()

    def decrease_k(event):
        if current_k[0] > 1:
            current_k[0] -= 1
            k_label.set_text(f"K = {current_k[0]}")
            update_predictions()

    def increase_k(event):
        current_k[0] += 1
        k_label.set_text(f"K = {current_k[0]}")
        update_predictions()

    def toggle_mode(event):
        if current_mode[0] == 'Unweighted':
            current_mode[0] = 'Weighted'
            btn_mode.label.set_text('Mode: Weighted')
        else:
            current_mode[0] = 'Unweighted'
            btn_mode.label.set_text('Mode: Unweighted')
        update_predictions()

    btn_minus.on_clicked(decrease_k)
    btn_plus.on_clicked(increase_k)
    btn_mode.on_clicked(toggle_mode)

    ax_cv = fig.add_axes([0.68, 0.03, 0.25, 0.05])
    btn_cv = Button(ax_cv, 'Find Best K')

    def run_cross_validation(event):
        max_k = 15
        errors = []
        k_values = list(range(1, max_k + 1))
        mode = current_mode[0]

        for test_k in k_values:
            incorrect_count = 0

            for i in range(nr_points):
                px, py = x[i], y[i]
                actual_class = classes[i]

                dist = np.sqrt((x - px) ** 2 + (y - py) ** 2)

                dist[i] = np.inf

                nearest_indices = np.argsort(dist)[:test_k]
                nearest_classes = classes[nearest_indices]

                if mode == 'Unweighted':
                    predicted_class = np.argmax(np.bincount(nearest_classes, minlength=len(colors)))
                else:
                    nearest_distances = dist[nearest_indices]
                    weights = 1.0 / (nearest_distances ** 2 + 1e-10)
                    predicted_class = np.argmax(np.bincount(nearest_classes, weights=weights, minlength=len(colors)))

                if predicted_class != actual_class:
                    incorrect_count += 1

            error_rate = incorrect_count / nr_points
            errors.append(error_rate)

        best_k = k_values[np.argmin(errors)]
        min_error = np.min(errors)

        fig_cv, ax_plot_cv = plt.subplots(figsize=(6, 4))
        ax_plot_cv.plot(k_values, errors, marker='o', linestyle='-', color='purple')
        ax_plot_cv.set_title(f"Cross-Validation ({mode})\nOptimal K = {best_k} (Error: {min_error:.2f})",
                             fontweight='bold')
        ax_plot_cv.set_xlabel("Value of K")
        ax_plot_cv.set_ylabel("Error Rate")
        ax_plot_cv.set_xticks(k_values)
        ax_plot_cv.grid(True, linestyle='--', alpha=0.7)
        fig_cv.show()

    btn_cv.on_clicked(run_cross_validation)

    def on_click(event: MouseEvent):
        if event.button == 1 and event.inaxes == ax:
            clicked_points.append((event.xdata, event.ydata))
            update_predictions()

    fig.canvas.mpl_connect('button_press_event', on_click)
    plt.show(block=True)


if __name__ == '__main__':
    k_nn()