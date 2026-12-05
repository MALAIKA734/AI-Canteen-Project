"""
Name:MALAIKA & MANAHIL| Roll No: [2258422,2258419] | Course: BSCS-AI (SPRING-2026)
Module 4: Risk-Aware Routing, Multi-Target Re-Planning & 10-Run Experiments
Description: Uses ANN risk predictions to weight grid costs, handles dynamic
             obstacles, and compares plain vs prediction-aware routing over 10 runs.
"""

import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from module1_agent_search import astar_search, get_layouts, plot_grid


def build_risk_grid(base_grid, model, scaler, kmeans):
    """Updates cell costs using ANN predicted risk (Higher risk = Higher cost)."""
    r_grid = copy.deepcopy(base_grid)
    r_map = [[0] * 10 for _ in range(10)]

    for r in range(10):
        for c in range(10):
            if r_grid[r][c] == -1:
                continue
            crowd = min(100.0, 20.0 + (r + c) * 4.5)
            dist = min(120.0, 10.0 + (r + c) * 6.0)
            sec = kmeans.predict(pd.DataFrame([[crowd, dist]], columns=["crowd_level", "distance_meters"]))[0]
            x = scaler.transform(np.array([[3, crowd, dist, 550, 2, 1, sec]]))
            risk = int(np.argmax(model.predict(x, verbose=0), axis=1)[0])
            r_map[r][c] = risk
            r_grid[r][c] += risk * 3
    return r_grid, r_map


def run_module4(data, model):
    """Executes Risk-Aware Routing, Multi-Target Re-planning, and 10-Run Experiments."""
    print("\n--- MODULE 4: INTEGRATED SMART SYSTEM ---")
    layouts = get_layouts()
    _, base_grid, start, goal = layouts[0]
    risk_grid, risk_map = build_risk_grid(base_grid, model, data["scaler"], data["kmeans"])

    # 1. Plain vs Risk-Aware Routing
    p_path, p_cost, _, _ = astar_search(base_grid, start, goal)
    a_path, a_cost, _, _ = astar_search(risk_grid, start, goal)
    p_risk = sum(risk_map[r][c] for r, c in p_path)
    a_risk = sum(risk_map[r][c] for r, c in a_path)

    print(f"\n{'Mode':<16} | {'Length':<6} | {'Cost':<6} | {'Risk Faced':<10}")
    print("-" * 46)
    print(f"{'Plain A*':<16} | {len(p_path):<6} | {p_cost:<6} | {p_risk:<10}")
    print(f"{'Risk-Aware A*':<16} | {len(a_path):<6} | {a_cost:<6} | {a_risk:<10}")
    plot_grid(risk_grid, a_path, "Risk-Aware A* Route", start, goal)

    # 2. Multi-Target Priority & Dynamic Re-Planning
    targets = sorted([
        ("Table 1 (Hot Biryani)", (2, 7), 1),
        ("Table 2 (Burger)", (6, 2), 2),
        ("Table 3 (Cold Drink)", (8, 8), 3)
    ], key=lambda x: x[2])
    print("\nTarget Visiting Order:", [t[0] for t in targets])

    t1_goal = targets[0][1]
    before_path, _, _, _ = astar_search(risk_grid, start, t1_goal)
    print("Route BEFORE obstacle:", before_path)
    if before_path and len(before_path) > 3:
        blocked = before_path[3]
        print(f"Dynamic Obstacle Detected at {blocked}! Re-planning...")
        risk_grid[blocked[0]][blocked[1]] = -1
        after_path, _, _, _ = astar_search(risk_grid, before_path[2], t1_goal)
        print("Route AFTER re-planning:", after_path)

    # 3. 10-Run Experiment Across 3 Layouts
    plain_scores, aware_scores = [], []
    for run in range(10):
        idx = run % 3
        _, g_b, s, g = layouts[idx]
        if idx == 2:
            g = (7, 9)  # Reachable counter before wall in Layout 3
        g_r, r_m = build_risk_grid(g_b, model, data["scaler"], data["kmeans"])
        path1, _, _, _ = astar_search(g_b, s, g)
        path2, _, _, _ = astar_search(g_r, s, g)
        plain_scores.append(max(0, 100 - (len(path1) + 3 * sum(r_m[r][c] for r, c in path1))))
        aware_scores.append(max(0, 100 - (len(path2) + 3 * sum(r_m[r][c] for r, c in path2))))

    print(f"\n{'Run':<6} | {'Plain Score':<14} | {'Prediction-Aware Score':<22}")
    print("-" * 48)
    for i in range(10):
        print(f"{i+1:<6} | {plain_scores[i]:<14} | {aware_scores[i]:<22}")
    print("-" * 48)
    print(f"{'AVG':<6} | {np.mean(plain_scores):<14.2f} | {np.mean(aware_scores):<22.2f}")

    plt.figure(figsize=(7, 3.5))
    plt.plot(range(1, 11), plain_scores, "ro-", label="Without Predictions")
    plt.plot(range(1, 11), aware_scores, "gs-", label="With Predictions")
    plt.title("10-Run Agent Performance Comparison")
    plt.xlabel("Run")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.show()