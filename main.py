import random
import math
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from typing import List, Tuple


def estimate_pi_monte_carlo(
    num_points: int, store_points: bool = False
) -> Tuple[float, List[Tuple[float, float]]]:
    if num_points <= 0:
        raise ValueError("Number of points must be a positive integer.")

    points_in_circle = 0
    points = [] if store_points else None

    for _ in range(num_points):
        x = random.uniform(-1, 1)
        y = random.uniform(-1, 1)

        if store_points:
            points.append((x, y))

        distance_squared = x**2 + y**2

        if distance_squared <= 1:
            points_in_circle += 1

    pi_estimate = 4 * points_in_circle / num_points
    return pi_estimate, points


def visualize_simulation(
    points: List[Tuple[float, float]], title: str, output_path: str
):
    points_in_circle = []
    points_out_of_circle = []

    for x, y in points:
        if x**2 + y**2 <= 1:
            points_in_circle.append((x, y))
        else:
            points_out_of_circle.append((x, y))

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(8, 8))

    if points_in_circle:
        ax.scatter(*zip(*points_in_circle), color="cyan", s=5, label="Inside Circle")
    if points_out_of_circle:
        ax.scatter(
            *zip(*points_out_of_circle), color="orangered", s=5, label="Outside Circle"
        )

    square = Rectangle((-1, -1), 2, 2, edgecolor="white", facecolor="none", linewidth=2)
    circle = Circle((0, 0), 1, edgecolor="lightgreen", facecolor="none", linewidth=2)
    ax.add_patch(square)
    ax.add_patch(circle)

    ax.set_aspect("equal", adjustable="box")
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_error_convergence(
    sample_sizes: List[int], errors: List[float], output_path: str
):
    plt.style.use("dark_background")
    plt.figure(figsize=(10, 6))
    plt.plot(sample_sizes, errors, marker="o", linestyle="-", color="lightgreen")
    plt.xscale("log")
    plt.yscale("log")
    plt.title("Convergence of Monte Carlo Pi Estimation")
    plt.xlabel("Number of Sample Points (log scale)")
    plt.ylabel("Absolute Error of Pi Estimate (log scale)")
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def run_experiments():
    OUTPUT_DIR = "output"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("--- Running Experiment 1: Error Convergence ---")
    results_path = os.path.join(OUTPUT_DIR, "estimation_results.txt")
    print(f"Saving numerical results to: {results_path}")

    sample_sizes = [100, 1000, 10000, 100000, 500000, 1000000, 10000000, 100000000]
    errors = []

    with open(results_path, "w") as f:
        header = "Points,Estimated Pi,Absolute Error\n"
        f.write(header)
        for n in sample_sizes:

            estimated_pi, _ = estimate_pi_monte_carlo(n, store_points=False)
            error = abs(estimated_pi - math.pi)
            errors.append(error)
            line = f"{n},{estimated_pi:.8f},{error:.8f}\n"
            f.write(line)
            print(f"Points={n:<7,d} | Est. Pi={estimated_pi:.6f} | Error={error:.6f}")

    convergence_plot_path = os.path.join(OUTPUT_DIR, "error_convergence.png")
    print(f"Saving convergence plot to: {convergence_plot_path}")
    plot_error_convergence(sample_sizes, errors, convergence_plot_path)

    print("\n--- Running Experiment 2: Visualization Showcase ---")
    print(f"Saving visualization plots to the '{OUTPUT_DIR}' directory...")
    visualization_sizes = [500, 2000, 8000]
    for n in visualization_sizes:

        estimated_pi, points = estimate_pi_monte_carlo(n, store_points=True)
        title = f"Monte Carlo Simulation with {n:,} points\nEstimated Pi ≈ {estimated_pi:.4f}"
        plot_path = os.path.join(OUTPUT_DIR, f"simulation_{n}_points.png")
        visualize_simulation(points, title, plot_path)

    print("\nExperiments complete. Check the 'output' directory for results.")


if __name__ == "__main__":
    run_experiments()
