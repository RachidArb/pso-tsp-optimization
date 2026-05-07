import random
import numpy as np
import matplotlib.pyplot as plt


def euclidean_distance(city_a, city_b):
    """Compute Euclidean distance between two 2D points."""
    return np.linalg.norm(city_a - city_b)


def route_distance(route, cities):
    """
    Compute total distance of a TSP route.
    Route is a permutation of city indices.
    """
    total = 0.0
    n = len(route)
    for i in range(n):
        current_city = cities[route[i]]
        next_city = cities[route[(i + 1) % n]]  # wraps around to close the loop
        total += euclidean_distance(current_city, next_city)
    return total


def get_swap_sequence(from_route, to_route):
    """
    Build a sequence of swaps that transforms from_route into to_route.
    Returns list of (i, j) swaps.
    """
    route = from_route.copy()
    index_of = {city: idx for idx, city in enumerate(route)}
    swaps = []

    for i in range(len(route)):
        if route[i] != to_route[i]:
            j = index_of[to_route[i]]
            swaps.append((i, j))

            # Perform swap in local copy
            city_i = route[i]
            city_j = route[j]
            route[i], route[j] = route[j], route[i]

            # Update indices
            index_of[city_i] = j
            index_of[city_j] = i

    return swaps


def apply_swaps(route, swaps):
    """Apply a list of swaps to a route and return the new route."""
    new_route = route.copy()
    for i, j in swaps:
        new_route[i], new_route[j] = new_route[j], new_route[i]
    return new_route


def pso_tsp(
    num_cities=25,
    num_particles=40,
    iterations=200,
    w=0.6,       # inertia influence
    c1=0.9,      # cognitive influence (toward pbest)
    c2=0.9,      # social influence (toward gbest)
    seed=42
):
    random.seed(seed)
    np.random.seed(seed)

    # Generate random cities in [0, 100] x [0, 100]
    cities = np.random.rand(num_cities, 2) * 100.0

    # Initialize swarm: each particle is a permutation
    particles = []
    velocities = []  # each velocity is a list of swaps

    for _ in range(num_particles):
        route = list(np.random.permutation(num_cities))
        particles.append(route)
        velocities.append([])

    # Personal bests
    pbest = [p.copy() for p in particles]
    pbest_dist = [route_distance(p, cities) for p in pbest]

    # Global best
    gbest_idx = int(np.argmin(pbest_dist))
    gbest = pbest[gbest_idx].copy()
    gbest_dist = pbest_dist[gbest_idx]

    history = []

    for it in range(iterations):
        for i in range(num_particles):
            current = particles[i]

            # Build swap sequences toward pbest and gbest
            to_pbest = get_swap_sequence(current, pbest[i])
            to_gbest = get_swap_sequence(current, gbest)

            # Inertia: keep part of previous velocity
            old_velocity = velocities[i]
            inertia_part = [s for s in old_velocity if random.random() < w]

            # Cognitive + social parts: probabilistically include swaps
            cognitive_part = [s for s in to_pbest if random.random() < c1]
            social_part = [s for s in to_gbest if random.random() < c2]

            # New velocity (swap list)
            new_velocity = inertia_part + cognitive_part + social_part

            # Optional truncation to prevent overly long velocities
            max_vel_len = num_cities
            if len(new_velocity) > max_vel_len:
                new_velocity = random.sample(new_velocity, max_vel_len)

            velocities[i] = new_velocity

            # Update particle position by applying swaps
            new_route = apply_swaps(current, new_velocity)
            particles[i] = new_route

            # Evaluate and update personal best
            new_dist = route_distance(new_route, cities)
            if new_dist < pbest_dist[i]:
                pbest[i] = new_route.copy()
                pbest_dist[i] = new_dist

        # Update global best after all particles move
        best_idx = int(np.argmin(pbest_dist))
        if pbest_dist[best_idx] < gbest_dist:
            gbest = pbest[best_idx].copy()
            gbest_dist = pbest_dist[best_idx]

        history.append(gbest_dist)
        print(f"Iteration {it + 1:3d}/{iterations} - Best distance: {gbest_dist:.4f}")

    return cities, gbest, gbest_dist, history


def plot_route(cities, best_route, best_distance):
    """Plot cities and the best TSP route."""
    route_coords = cities[best_route]
    closed_route = np.vstack([route_coords, route_coords[0]])  # close loop

    plt.figure(figsize=(8, 6))
    plt.scatter(cities[:, 0], cities[:, 1], c="blue", s=40, label="Cities")
    plt.plot(closed_route[:, 0], closed_route[:, 1], c="red", linewidth=1.5, label="Best Route")

    # Optional city labels
    for idx, (x, y) in enumerate(cities):
        plt.text(x + 0.7, y + 0.7, str(idx), fontsize=8)

    plt.title(f"PSO for TSP - Best Distance: {best_distance:.4f}")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()  # IMPORTANT: show the graph


if __name__ == "__main__":
    # You can tweak these values
    N_CITIES = 30
    N_PARTICLES = 50
    ITERATIONS = 200

    cities, best_route, best_dist, history = pso_tsp(
        num_cities=N_CITIES,
        num_particles=N_PARTICLES,
        iterations=ITERATIONS,
        w=0.6,
        c1=0.9,
        c2=0.9,
        seed=42
    )

    print("\nBest route found (city indices):")
    print(best_route)
    print(f"\nTotal distance of best route: {best_dist:.4f}")

    plot_route(cities, best_route, best_dist)
