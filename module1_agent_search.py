
"""
Name:MALAIKA & MANAHIL| Roll No: [2258422,2258419] | Course: BSCS-AI (SPRING-2026)
Module 1: Model-Based Reflex Agent & Graph Search (BFS, DFS, A*)
Description: Implements a canteen delivery robot with partial observability,
             internal state, and BFS, DFS, and A* pathfinding on 10x10 grids.
"""

import time
import heapq
from collections import deque
import numpy as np
import matplotlib.pyplot as plt


class CanteenAgent:
    """Model-Based Reflex Agent with partial observability."""

    def __init__(self, start=(0, 0)):
        self.pos = start
        self.visited = [start]
        self.blocked = set()
        self.last_action = "Init"
        self.score = 100

    def sense(self, grid):
        """Senses only four adjacent cells."""
        r, c = self.pos
        percept = {}
        moves = {
            "UP": (-1, 0),
            "DOWN": (1, 0),
            "LEFT": (0, -1),
            "RIGHT": (0, 1)
        }

        for name, (dr, dc) in moves.items():
            nr, nc = r + dr, c + dc

            if 0 <= nr < len(grid) and 0 <= nc < len(grid[0]):
                if grid[nr][nc] == -1:
                    percept[name] = "BLOCKED"
                    self.blocked.add((nr, nc))
                else:
                    percept[name] = f"OPEN({grid[nr][nc]})"
            else:
                percept[name] = "WALL"

        return percept

    def act(self, percept, next_cell):
        """Condition-action rules."""

        if next_cell is None:
            self.last_action = "ALERT: Goal unreachable"
            self.score -= 10

        elif next_cell in self.blocked:
            self.last_action = "RE-PLAN: Obstacle ahead"
            self.score -= 5

        elif not any("OPEN" in v for v in percept.values()):
            self.last_action = "WAIT: Surrounded by obstacles"
            self.score -= 2

        else:
            self.pos = next_cell

            if next_cell not in self.visited:
                self.visited.append(next_cell)

            self.last_action = f"MOVE -> {next_cell}"
            self.score -= 1

        return self.last_action


def get_neighbors(grid, node):
    """Returns valid unblocked neighboring cells."""
    r, c = node
    res = []

    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc

        if (0 <= nr < len(grid) and
                0 <= nc < len(grid[0]) and
                grid[nr][nc] != -1):
            res.append((nr, nc))

    return res


def path_cost(grid, path):
    """Calculates total weighted path cost."""
    return sum(grid[r][c] for r, c in path[1:]) if path else 0


def bfs_search(grid, start, goal):
    """Breadth-First Search using FIFO queue."""

    t0 = time.perf_counter()
    queue = deque([[start]])
    visited = {start}
    expanded = 0

    while queue:
        path = queue.popleft()
        curr = path[-1]
        expanded += 1

        if curr == goal:
            return path, path_cost(grid, path), expanded, (
                time.perf_counter() - t0) * 1000

        for nb in get_neighbors(grid, curr):
            if nb not in visited:
                visited.add(nb)
                queue.append(path + [nb])

    return None, 0, expanded, (time.perf_counter() - t0) * 1000


def dfs_search(grid, start, goal):
    """Depth-First Search using LIFO stack."""

    t0 = time.perf_counter()
    stack = [[start]]
    visited = set()
    expanded = 0

    while stack:
        path = stack.pop()
        curr = path[-1]

        if curr not in visited:
            visited.add(curr)
            expanded += 1

            if curr == goal:
                return path, path_cost(grid, path), expanded, (
                    time.perf_counter() - t0) * 1000

            for nb in get_neighbors(grid, curr):
                if nb not in visited:
                    stack.append(path + [nb])

    return None, 0, expanded, (time.perf_counter() - t0) * 1000


def heuristic(a, b):
    """
    Manhattan Distance heuristic.
    It is admissible because movement is four-directional
    and every unblocked cell has cost at least 1.
    """

    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar_search(grid, start, goal):
    """A* Search using priority queue and Manhattan heuristic."""

    t0 = time.perf_counter()
    pq = [(heuristic(start, goal), 0, [start])]
    best_g = {start: 0}
    expanded = 0

    while pq:
        _, g, path = heapq.heappop(pq)
        curr = path[-1]

        # Ignore outdated queue entries
        if g != best_g.get(curr):
            continue

        expanded += 1

        if curr == goal:
            return path, g, expanded, (
                time.perf_counter() - t0) * 1000

        for nb in get_neighbors(grid, curr):
            ng = g + grid[nb[0]][nb[1]]

            if nb not in best_g or ng < best_g[nb]:
                best_g[nb] = ng

                f = ng + heuristic(nb, goal)
                heapq.heappush(pq, (f, ng, path + [nb]))

    return None, 0, expanded, (time.perf_counter() - t0) * 1000


def get_layouts():
    """Returns three different 10x10 layouts."""

    g1 = [[1] * 10 for _ in range(10)]

    for r, c in [(1, 2), (2, 2), (3, 2),
                 (5, 5), (6, 5), (4, 7)]:
        g1[r][c] = -1

    g1[3][4], g1[4][4] = 4, 4

    g2 = [[2] * 10 for _ in range(10)]

    for r in range(2, 8):
        g2[r][4] = 6

    for r, c in [(1, 1), (1, 2), (6, 7), (7, 7)]:
        g2[r][c] = -1

    g3 = [[1] * 10 for _ in range(10)]

    for c in range(10):
        g3[8][c] = -1

    return [
        ("Layout 1: Standard Floor", g1, (0, 0), (9, 9)),
        ("Layout 2: Lunch Rush Hour", g2, (0, 0), (9, 9)),
        ("Layout 3: Blocked Zone (Unreachable)", g3, (0, 0), (9, 9))
    ]


def plot_grid(grid, path, title, start, goal):
    """Displays the grid and highlights the selected path."""

    arr = np.where(np.array(grid) == -1, 10, grid)

    plt.figure(figsize=(6, 5))
    plt.imshow(arr, cmap="YlOrRd")
    plt.colorbar(label="Cost (10 = Blocked)")

    if path:
        plt.plot(
            [p[1] for p in path],
            [p[0] for p in path],
            "b-o",
            label="A* Path"
        )

    plt.scatter(start[1], start[0], color="green",
                marker="s", s=100, label="Start")

    plt.scatter(goal[1], goal[0], color="black",
                marker="x", s=100, label="Goal")

    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


def run_module1():
    """Runs agent scenarios and compares search algorithms."""

    print("\n--- MODULE 1: AGENT & GRAPH SEARCH ---")

    layouts = get_layouts()
    agent = CanteenAgent((0, 0))

    # Five agent test scenarios
    print("\n[5 Agent Test Scenarios]")

    steps = [(0, 1), (0, 2), (1, 2), (0, 1), None]

    for i, step in enumerate(steps, 1):

        p = agent.sense(layouts[0][1])
        a = agent.act(p, step)

        print(f"\nScenario {i}")
        print("Position:", agent.pos)
        print("Percept:", p)
        print("Visited:", agent.visited)
        print("Blocked:", agent.blocked)
        print("Last Action:", a)
        print("Performance Score:", agent.score)

    # Compare algorithms on three layouts
    for name, grid, start, goal in layouts:

        print(f"\n>>> {name}")

        print(
            f"{'Algo':<8} | {'Length':<8} | "
            f"{'Cost':<8} | {'Expanded':<10} | {'Time(ms)':<10}"
        )

        print("-" * 65)

        results = {}

        for algo, fn in [
            ("BFS", bfs_search),
            ("DFS", dfs_search),
            ("A*", astar_search)
        ]:

            path, cost, exp, ms = fn(grid, start, goal)

            results[algo] = path

            if path is None:
                print(
                    f"{algo:<8} | {'No path':<8} | "
                    f"{'-':<8} | {exp:<10} | {ms:<10.2f}"
                )

                print(f"{algo} Path: No path exists")

            else:
                print(
                    f"{algo:<8} | {len(path):<8} | "
                    f"{cost:<8} | {exp:<10} | {ms:<10.2f}"
                )

                print(f"{algo} Path:", path)

        # Select and visualize A* result
        best_path = results["A*"]

        if best_path:
            print("\nBest Algorithm: A*")
            print(
                "Reason: A* finds the lowest-cost path "
                "using the admissible Manhattan heuristic "
                "for this weighted grid."
            )
        else:
            print("\nNo path exists! Goal is unreachable.")

        # Display every layout, including unreachable layout
        plot_grid(grid, best_path, name, start, goal)


if __name__ == "__main__":
    run_module1()
