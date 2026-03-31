import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.backend_bases import MouseEvent
from matplotlib.patches import Rectangle


def k_means():
    colors = ['blue', 'green', 'purple', 'brown', 'pink', 'teal']
    nr_points: int = 50
    x: np.ndarray = np.random.rand(nr_points) * 10
    y: np.ndarray = np.random.rand(nr_points) * 10

    cluster_centers = []

    fig: Figure
    ax: Axes
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(x, y, color='black', s=20)

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)

    def redraw(assignments=None):
        ax.clear()
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)

        for j, (cx, cy) in enumerate(cluster_centers):
            color = colors[j % len(colors)]
            ax.scatter(cx, cy, color=color, marker='o', s=100, edgecolors='black', zorder=3)

        if assignments is None:
            ax.scatter(x, y, color='black', s=20)
        else:
            cluster_stats = {}
            max_density = -1
            densest_cluster = None

            for j, (cx, cy) in enumerate(cluster_centers):
                cluster_x = x[assignments == j]
                cluster_y = y[assignments == j]

                if len(cluster_x) > 0:
                    min_x = np.min(cluster_x)
                    max_x = np.max(cluster_x)
                    min_y = np.min(cluster_y)
                    max_y = np.max(cluster_y)

                    width = max_x - min_x
                    height = max_y - min_y
                    area = width * height

                    density = 0
                    if area > 0:
                        density = len(cluster_x) / area
                        if density > max_density:
                            max_density = density
                            densest_cluster = j

                    cluster_stats[j] = {
                        'min_x': min_x, 'max_x': max_x, 'min_y': min_y, 'max_y': max_y,
                        'width': width, 'height': height, 'area': area, 'density': density,
                        'cluster_x': cluster_x, 'cluster_y': cluster_y
                    }

            for j, (cx, cy) in enumerate(cluster_centers):
                color = colors[j % len(colors)]

                if j in cluster_stats:
                    stats = cluster_stats[j]

                    for px, py in zip(stats['cluster_x'], stats['cluster_y']):
                        ax.plot([cx, px], [cy, py], color=color, linewidth=0.5, alpha=0.7, zorder=1)

                    ax.scatter(stats['cluster_x'], stats['cluster_y'], color=color, s=20, zorder=2)

                    is_densest = j == densest_cluster
                    box_thickness = 3 if is_densest else 1
                    text_weight = 'bold' if is_densest else 'normal'

                    if is_densest:
                        label = f"★ Area: {stats['area']:.2f} | Density: {stats['density']:.2f}"
                    else:
                        label = f"Area: {stats['area']:.2f} | Density: {stats['density']:.2f}"

                    rect = Rectangle((stats['min_x'], stats['min_y']), stats['width'], stats['height'],
                                     fill=False, edgecolor=color, linewidth=box_thickness, zorder=4)

                    ax.add_patch(rect)

                    ax.text(stats['min_x'], stats['max_y'] + 0.15, label,
                            color=color, fontsize=10, weight=text_weight, zorder=5)

        fig.canvas.draw()

    def get_assignments():
        if len(cluster_centers) == 0:
            return None
        assignments = np.zeros(nr_points, dtype=int)
        for i in range(nr_points):
            distances = [distance(x[i], y[i], cx, cy) for cx, cy in cluster_centers]
            assignments[i] = np.argmin(distances)
        return assignments

    def on_click(event: MouseEvent):
        if event.button == 1 and event.inaxes:
            cluster_centers.append((event.xdata, event.ydata))
        elif event.button == 3 and event.inaxes:
            for (cx, cy) in cluster_centers:
                if distance(cx, cy, event.xdata, event.ydata) < 0.5:
                    cluster_centers.remove((cx, cy))
                    break

        current_assignments = get_assignments()
        redraw(current_assignments)

    def on_key(event):
        if len(cluster_centers) == 0:
            return

        assignments = get_assignments()

        for j in range(len(cluster_centers)):
            cluster_x = x[assignments == j]
            cluster_y = y[assignments == j]

            if len(cluster_x) > 0:
                new_cx = np.mean(cluster_x)
                new_cy = np.mean(cluster_y)
                cluster_centers[j] = (new_cx, new_cy)

        new_assignments = get_assignments()
        redraw(new_assignments)

    redraw()

    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.canvas.mpl_connect('key_press_event', on_key)

    plt.show(block=True)


def distance(x1: float, y1: float, x2: float, y2: float) -> float:
    return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


if __name__ == '__main__':
    k_means()