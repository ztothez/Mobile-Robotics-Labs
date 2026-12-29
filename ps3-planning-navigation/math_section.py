"""
1A. Written: C-space, Dijkstra and A* 13 points
(a) Inflation radius. A circular robot of radius 0.30 m is localized with position covariance Σ = diag(0.04^2 , 0.06^2 ) m2 , and its path-tracking controller has a worst-case tracking error of
0.08 m. Following Lecture 7(L7.pdf), compute the inflation radius rinfl , using the larger of the two position standard deviations. A doorway between two walls is 1.10 m wide. Is the doorway still
part of Cfree , and how wide is its free part? Repeat the check when σy grows to 0.09 m, and explain in one sentence what this means for the robot. rinfl = rrobot + 2σmax + etrack
"""

import math


def compute_inflation_radius(r_robot, sigma_x, sigma_y, e_track):
    """
    Computes the inflation radius for a circular robot given its radius, position standard deviations, and worst-case tracking error."""
    
    # Use the larger of the two position standard deviations
    sigma_max = max(sigma_x, sigma_y)

    # Compute the inflation radius
    r_infl = r_robot + 2 * sigma_max + e_track

    return r_infl


def check_doorway_cfree(doorway_width, r_infl):
    """
    Checks whether a doorway between two walls remains part of C_free after obstacle inflation,
    and computes the width of its free part.

    Returns:
    tuple[bool, float]: (is_in_cfree, free_width_m)
    """
    # Each wall inflates by r_infl, so the total inflation into the doorway is 2 * r_infl.
    after_inflation_width = doorway_width - 2 * r_infl
    c_free = after_inflation_width > 0

    free_width = max(0.0, after_inflation_width)
    return (c_free, free_width)


"""
1A(b). Dijkstra calculation [4 points]
Consider the undirected weighted graph with edge costs:
c(S, A) = 2, c(S, B) = 5, c(S, E) = 3, c(A, B) = 2, c(A, C) = 6, c(B, C) = 3,
c(B, D) = 7, c(C, D) = 1, c(C, G) = 6, c(D, G) = 2, c(E, G) = 9.

Run Dijkstra's algorithm from S to G. For every iteration, state the expanded node and list
the tentative distances and predecessors that change. Give the expansion order, the shortest
path and its cost. Node G receives a tentative distance before it is expanded: state when this
first happens and explain why the algorithm must not stop at that moment.
"""

EDGES_1AB = [
    ("S", "A", 2),
    ("S", "B", 5),
    ("S", "E", 3),
    ("A", "B", 2),
    ("A", "C", 6),
    ("B", "C", 3),
    ("B", "D", 7),
    ("C", "D", 1),
    ("C", "G", 6),
    ("D", "G", 2),
    ("E", "G", 9),
]


def build_undirected_graph(edges):
    """
    Converts a list of (u, v, cost) tuples into an undirected adjacency dictionary:
    {node: [(neighbor, cost), ...]}
    """

    graph = {}
    for u, v, cost in edges:
        if u not in graph:
            graph[u] = []
        if v not in graph:
            graph[v] = []
        graph[u].append((v, cost))
        graph[v].append((u, cost))
    return graph


def dijkstra_trace(graph, start, goal):
    """
    Runs Dijkstra's algorithm from start to goal, recording each iteration's expansion and updates.

    Returns:
    tuple: (dist, prev, expansion_order, trace)
        - dist (dict): final/tentative shortest distances from start
        - prev (dict): predecessor of each node on the best known path
        - expansion_order (list): nodes in the exact order they were expanded
        - trace (list): per-iteration log of expanded node and changed (node, new_dist, new_prev)
    """

    dist = {node: float('inf') for node in graph}
    dist[start] = 0
    prev = {node: None for node in graph}
    visited = set()
    expansion_order = []
    trace = []

    while visited != set(graph.keys()):
        u = min((node for node in graph if node not in visited), key=lambda x: dist[x])
        if dist[u] == float('inf'):
            break
        visited.add(u)
        expansion_order.append(u)

        if u == goal:
            trace.append((u, dist[u], []))
            break

        changes = []
        for v, cost in graph.get(u, []):
            if v not in visited:
                if dist[u] + cost < dist[v]:
                    dist[v] = dist[u] + cost
                    prev[v] = u
                    changes.append((v, dist[v], u))

        trace.append((u, dist[u], changes))
    return dist, prev, expansion_order, trace


def reconstruct_path(prev, start, goal):
    """
    Reconstructs the shortest path from start to goal by backtracking through prev.

    Returns:
    list: Ordered list of nodes [start, ..., goal] (or empty list if goal is unreachable).
    """

    path = []
    current = goal
    while current is not None:
        path.append(current)
        current = prev[current]
    return path[::-1] if path and path[-1] == start else []


"""
1A(c). A* and heuristics [5 points]
The heuristic for the same graph is:
    h(S) = 8, h(A) = 7, h(B) = 5, h(C) = 3, h(D) = 2, h(E) = 9, h(G) = 0.

(i) Compute the true cost-to-go h*(n) of every node. Show that h is admissible and check
    consistency, h(n) <= c(n, n') + h(n'), on A–B, B–C, C–D edges (both directions).
(ii) Run A* from S to G. Break ties in f towards the smaller h. For every expansion give g,
    h and f of the expanded node and the updates. Compare the number of expansions with
    Dijkstra and explain why node E is never expanded.
(iii) Now let h2 equal h except h2(B) = 7. Is h2 admissible? Run A* with h2 (same tie-breaking)
    and report the returned path and its cost. What does the result show?
"""

HEURISTIC_1AC = {
    "S": 8,
    "A": 7,
    "B": 5,
    "C": 3,
    "D": 2,
    "E": 9,
    "G": 0,
}

CONSISTENCY_EDGES_1AC = [
    ("A", "B"),
    ("B", "C"),
    ("C", "D"),
]


def compute_true_cost_to_go(graph, goal):
    """
    Computes the true shortest cost-to-go h*(n) from every node n in graph to goal.

    Returns:
    dict: {node: h_star(node)}
    """

    dist, _, _, _ = dijkstra_trace(graph, goal, None)
    return dist


def check_admissibility(h, h_star):
    """
    Checks whether heuristic h is admissible: h(n) <= h*(n) for every node n (Lecture 7, Slide 38).

    Returns:
    tuple[bool, list]: (is_admissible, violations)
        - is_admissible: True if h(n) <= h*(n) for all nodes
        - violations: list of (node, h[node], h_star[node]) where h overestimates h*
    """

    violations = []
    for node in h:
        if h[node] > h_star[node]:
            violations.append((node, h[node], h_star[node]))
    return len(violations) == 0, violations


def check_consistency(graph, h, edges_to_check):
    """
    Checks consistency h(n) <= c(n, n') + h(n') on both directions of each edge (u, v)
    in edges_to_check (Lecture 7, Slide 38).

    Returns:
    tuple[bool, list]: (all_consistent, checks)
        - all_consistent: True if every directed check holds
        - checks: list of (n, n_prime, cost, lhs, rhs, holds) for printing/verification
    """

    checks = []
    all_consistent = True
    for u, v in edges_to_check:
        # Find the cost of the edge (u, v)
        cost = next((c for neighbor, c in graph[u] if neighbor == v), None)
        if cost is None:
            raise ValueError(f"Edge ({u}, {v}) not found in graph.")

        # Check u -> v
        lhs_uv = h[u]
        rhs_uv = cost + h[v]
        holds_uv = lhs_uv <= rhs_uv
        checks.append((u, v, cost, lhs_uv, rhs_uv, holds_uv))
        all_consistent &= holds_uv

        # Check v -> u
        lhs_vu = h[v]
        rhs_vu = cost + h[u]
        holds_vu = lhs_vu <= rhs_vu
        checks.append((v, u, cost, lhs_vu, rhs_vu, holds_vu))
        all_consistent &= holds_vu
    return all_consistent, checks


def astar_trace(graph, start, goal, h):
    """
    Runs A* from start to goal with heuristic h, breaking ties in f = g + h towards smaller h
    (Lecture 7, Slides 38, 42, 59-64).

    Returns:
    tuple: (g, prev, expansion_order, trace)
        - g (dict): best known cost-to-come g(n) for each node
        - prev (dict): predecessor of each node
        - expansion_order (list): nodes in the order they were expanded
        - trace (list): per-expansion log of (u, g[u], h[u], f_u, changes),
          where each entry in changes is (v, new_g, h[v], new_f, u)
    """

    g = {node: float("inf") for node in graph}
    g[start] = 0
    prev = {node: None for node in graph}
    visited = set()
    expansion_order = []
    trace = []

    while visited != set(graph.keys()):
        # Select the unvisited node with the smallest f = g + h, tie-breaking on smaller h
        u = min(
            (node for node in graph if node not in visited),
            key=lambda x: (g[x] + h[x], h[x])
        )

        if g[u] == float("inf"):
            break  # No reachable unvisited nodes remain

        visited.add(u)
        expansion_order.append(u)

        if u == goal:
            trace.append((u, g[u], h[u], g[u] + h[u], []))
            break

        changes = []
        for v, cost in graph.get(u, []):
            if v not in visited:
                tentative_g = g[u] + cost
                if tentative_g < g[v]:
                    g[v] = tentative_g
                    prev[v] = u
                    changes.append((v, g[v], h[v], g[v] + h[v], u))

        trace.append((u, g[u], h[u], g[u] + h[u], changes))
    return g, prev, expansion_order, trace

"""
1A(d). Tie-breaking: the f-plateau [2 points]
On an empty 6 x 6 grid with unit-cost 4-connected moves, A* plans from cell (0, 0)
to cell (5, 5) with the Manhattan heuristic. Show that every cell (x, y) of the grid
has f = 10 once it is reached on a shortest path.
"""


def check_f_plateau(grid_size=6, start=(0, 0), goal=(5, 5)):
    """
    Verifies numerically that every cell (x, y) on an empty grid_size x grid_size
    4-connected grid has the same f(x, y) = g(x, y) + h(x, y) when reached on a shortest path.

    Returns:    tuple[bool, dict]: (all_equal_target, f_values)
    """
    f_values = {}
    for x in range(grid_size):
        for y in range(grid_size):
            g_xy = abs(x - start[0]) + abs(y - start[1])  # Shortest path cost from start
            h_xy = abs(goal[0] - x) + abs(goal[1] - y)    # Manhattan heuristic to goal
            f_xy = g_xy + h_xy
            # Store or print f_xy for each cell (x, y)
            # You can also check if f_xy == 10 for all cells
            print(f"f({x}, {y}) = {f_xy}")
            f_values[(x, y)] = f_xy

    target = abs(goal[0] - start[0]) + abs(goal[1] - start[1])
    return all(f == target for f in f_values.values()), f_values


"""
2A(a). Growing an RRT by hand [4 points]
Circular C-obstacle: centre (3, 3), radius 0.8 m.
Initial tree: root n0 = (1, 1), n1 = (2, 1) with parent n0, n2 = (1.5, 2.2) with parent n0.
Max extension Delta = 1.0 m, goal = (1, 4), goal tolerance = 1.0 m.
Next three random samples (in order): s1 = (4, 1.5), s2 = (3, 2.6), s3 = (1.2, 3.5).
(i) Nearest node + steer: n_new = n + ((s - n) / ||s - n||) * min(Delta, ||s - n||);
    accept only if ||n_new - (3, 3)|| > 0.8.
(ii) Name accepted nodes n3, n4, ... with parents; check ||n_new - (1, 4)|| <= 1.0 after each.
(iii) List path from n0 to goal-reaching node and compute total path length (3 decimals).
"""

RRT_INIT_TREE_2AA = {
    "n0": ((1.0, 1.0), None),
    "n1": ((2.0, 1.0), "n0"),
    "n2": ((1.5, 2.2), "n0"),
}
RRT_SAMPLES_2AA = [
    ("s1", (4.0, 1.5)),
    ("s2", (3.0, 2.6)),
    ("s3", (1.2, 3.5)),
]


def run_rrt_hand_trace(
    init_tree,
    samples,
    obstacle_center=(3.0, 3.0),
    obstacle_radius=0.8,
    delta=1.0,
    goal=(1.0, 4.0),
    goal_tol=1.0,
):
    """
    Processes each sample in order, recording distances, nearest node, steered n_new,
    collision check, accepted nodes (n3, n4, ...), goal test, and final path + length.
    """
    tree = init_tree.copy()
    node_counter = 3
    goal_node = None
    trace = []
    for sample_name, s in samples:
        # Compute distances to all nodes in the tree
        distances = {}
        for node_name, (node_pos, _) in tree.items():
            dist_to_s = math.hypot(s[0] - node_pos[0], s[1] - node_pos[1])
            distances[node_name] = dist_to_s
        n_near = min(distances, key=distances.get)
        near_pos = tree[n_near][0]
        if distances[n_near] == 0.0:
            n_new = near_pos
        else:
            step = min(delta, distances[n_near])
            n_new = (
                near_pos[0] + ((s[0] - near_pos[0]) / distances[n_near]) * step,
                near_pos[1] + ((s[1] - near_pos[1]) / distances[n_near]) * step,
            )
        dist_obs = math.hypot(n_new[0] - obstacle_center[0], n_new[1] - obstacle_center[1])
        if dist_obs <= obstacle_radius:
            trace.append((sample_name, distances, n_near, n_new, dist_obs, None, "REJECTED (COLLISION)"))
            continue
        new_name = f"n{node_counter}"
        tree[new_name] = (n_new, n_near)
        node_counter += 1
        dist_goal = math.hypot(n_new[0] - goal[0], n_new[1] - goal[1])
        if dist_goal <= goal_tol:
            goal_node = new_name
            trace.append((sample_name, distances, n_near, n_new, dist_obs, dist_goal, f"ACCEPTED ({new_name}) — GOAL REACHED"))
            break
        else:
            trace.append((sample_name, distances, n_near, n_new, dist_obs, dist_goal, f"ACCEPTED ({new_name})"))

    path_to_goal = []
    total_length = 0.0
    if goal_node is not None:
        current = goal_node
        while current is not None:
            path_to_goal.append(current)
            current = tree[current][1]
        path_to_goal.reverse()
        for i in range(len(path_to_goal) - 1):
            total_length += math.hypot(
                tree[path_to_goal[i]][0][0] - tree[path_to_goal[i + 1]][0][0],
                tree[path_to_goal[i]][0][1] - tree[path_to_goal[i + 1]][0][1],
            )
    return tree, node_counter, path_to_goal, total_length, trace


"""
2A(b). One RRT* step [3 points]
Existing tree: r = (0, 0) (root), p = (1, 1) parent r, q = (2, 0) parent p, s = (3, 0) parent q.
New node: x = (1, 0), neighbour radius = 1.5. All segments collision-free.
(i) Compute cost-to-come c(p), c(q), c(s) and determine near set of x (distance <= 1.5).
(ii) Choose parent of x minimizing cost-to-come; state c(x).
(iii) Rewire near nodes if passing through x strictly lowers cost-to-come; propagate cost
      changes to all descendants (including s).
"""

RRT_STAR_TREE_2AB = {
    "r": ((0.0, 0.0), None),
    "p": ((1.0, 1.0), "r"),
    "q": ((2.0, 0.0), "p"),
    "s": ((3.0, 0.0), "q"),
}


def run_rrt_star_step(tree, new_node_name="x", new_node_pos=(1.0, 0.0), neighbor_radius=1.5):
    """
    Performs one RRT* choose-parent + rewiring step and propagates descendant cost updates.
    """
    tree = tree.copy()
    compute_cost_to_come = {}
    for node_name, (node_pos, parent_name) in tree.items():
        if parent_name is None:
            compute_cost_to_come[node_name] = 0.0
        else:
            parent_pos = tree[parent_name][0]
            compute_cost_to_come[node_name] = compute_cost_to_come[parent_name] + math.hypot(node_pos[0] - parent_pos[0], node_pos[1] - parent_pos[1])
    initial_costs = compute_cost_to_come.copy()
    near_set = {node_name: (node_pos, parent_name) for node_name, (node_pos, parent_name) in tree.items() if math.hypot(node_pos[0] - new_node_pos[0], node_pos[1] - new_node_pos[1]) <= neighbor_radius}
    if not near_set:
        return tree, initial_costs, {}, None, None, {}, compute_cost_to_come
    chosen_parent = min(near_set.keys(), key=lambda n: compute_cost_to_come[n] + math.hypot(new_node_pos[0] - tree[n][0][0], new_node_pos[1] - tree[n][0][1]))

    tree[new_node_name] = (new_node_pos, chosen_parent)
    compute_cost_to_come[new_node_name] = compute_cost_to_come[chosen_parent] + math.hypot(new_node_pos[0] - tree[chosen_parent][0][0], new_node_pos[1] - tree[chosen_parent][0][1])

    rewired_nodes = {}
    for node_name, (node_pos, parent_name) in near_set.items():
        if node_name == chosen_parent:
            continue
        if compute_cost_to_come[new_node_name] + math.hypot(node_pos[0] - new_node_pos[0], node_pos[1] - new_node_pos[1]) < compute_cost_to_come[node_name]:
            tree[node_name] = (node_pos, new_node_name)
            compute_cost_to_come[node_name] = compute_cost_to_come[new_node_name] + math.hypot(node_pos[0] - new_node_pos[0], node_pos[1] - new_node_pos[1])
            rewired_nodes[node_name] = (node_pos, new_node_name)
            # Propagate the new cost to all descendants of the rewired node
            stack = [node_name]
            while stack:
                parent = stack.pop()
                for child, (child_pos, child_parent) in tree.items():
                    if child_parent == parent:
                        compute_cost_to_come[child] = compute_cost_to_come[parent] + math.dist(child_pos, tree[parent][0])
                        stack.append(child)

    return tree, initial_costs, near_set, chosen_parent, compute_cost_to_come[new_node_name], rewired_nodes, compute_cost_to_come


"""
2A(c). A Dubins path [3 points]
Car-like robot: wheelbase L = 0.5 m, delta_max = 26.565 deg (tan(delta_max) = 0.5).
Start: (0, 0), heading 0 deg (east). Goal: (6, 4), heading 90 deg (north). Forward only, LSL.
(i) Compute R_min = L / tan(delta_max).
(ii) Give centres of the two left-turn circles.
(iii) Give length and direction of straight segment, two arc angles & arc lengths, and total length.
(iv) Compare total length with straight-line distance; 1 sentence on when Reeds-Shepp is needed.
"""


def compute_dubins_lsl(
    start=(0.0, 0.0),
    theta_start_deg=0.0,
    goal=(6.0, 4.0),
    theta_goal_deg=90.0,
    wheelbase=0.5,
    tan_delta_max=0.5,
):
    """
    Computes the LSL Dubins path geometry for equal-radius left-turn circles.
    """
    R_min = wheelbase / tan_delta_max

    c_start = (start[0] + R_min * math.cos(math.radians(theta_start_deg) + math.pi/2), start[1] + R_min * math.sin(math.radians(theta_start_deg) + math.pi/2))
    c_goal = (goal[0] + R_min * math.cos(math.radians(theta_goal_deg) + math.pi/2), goal[1] + R_min * math.sin(math.radians(theta_goal_deg) + math.pi/2))

    L_straight = math.hypot(c_goal[0] - c_start[0], c_goal[1] - c_start[1])
    phi = math.atan2(c_goal[1] - c_start[1], c_goal[0] - c_start[0])
    alpha1 = (phi - math.radians(theta_start_deg)) % (2 * math.pi)
    alpha2 = (math.radians(theta_goal_deg) - phi) % (2 * math.pi)
    arc1 = R_min * alpha1
    arc2 = R_min * alpha2
    total_length = arc1 + L_straight + arc2

    straight_line_distance = math.hypot(goal[0] - start[0], goal[1] - start[1])

    return R_min, c_start, c_goal, L_straight, phi, alpha1, alpha2, arc1, arc2, total_length, straight_line_distance
"""
2A(d). Time parameterisation [3 points]
Smoothed path length = 4.5 m, rest-to-rest trapezoidal profile, v_max = 0.8 m/s, a_max = 0.4 m/s^2.
(i) Compute acceleration time, acceleration distance, cruise time, and total time T.
(ii) Arc of radius R = 0.5 m with lateral acceleration limit v^2 / R <= 0.3 m/s^2 -> speed limit.
(iii) Short path of 1.0 m: explain using acceleration distance from (i) why v_max cannot be reached
      and how the speed profile changes shape.
"""


def compute_time_parameterisation(
    path_length=4.5,
    v_max=0.8,
    a_max=0.4,
    arc_radius=0.5,
    a_lat_max=0.3,
    short_path_length=1.0,
):
    """
    Computes trapezoidal timing law quantities, arc speed limit, and short-path check.
    """
    t_acc = v_max / a_max
    d_acc = 0.5 * a_max * t_acc**2
    d_cruise = path_length - 2 * d_acc
    t_cruise = d_cruise / v_max
    T = 2 * t_acc + t_cruise

    v_arc_max = math.sqrt(a_lat_max * arc_radius)

    can_reach_v_max = short_path_length >= 2 * d_acc
    return t_acc, d_acc, t_cruise, T, v_arc_max, can_reach_v_max

"""
3A(a). Pure pursuit [3 points]
Diff-drive robot at (x, y, theta) = (2.0 m, 1.0 m, 30 deg), look-ahead point (3.0, 2.0) m,
forward speed v = 0.5 m/s, bicycle-model wheelbase L = 0.5 m.
Compute: L_d, alpha, curvature kappa, turning radius 1/kappa, angular velocity omega,
and bicycle steering angle delta. State in 1 sentence how a larger L_d changes tracking behaviour.
"""


def compute_pure_pursuit(
    pose=(2.0, 1.0, 30.0),
    lookahead=(3.0, 2.0),
    v=0.5,
    wheelbase=0.5,
):
    """
    Computes pure-pursuit geometry and commands (be explicit about radians vs. degrees!).
    """
    L_d = math.hypot(lookahead[0] - pose[0], lookahead[1] - pose[1])
    psi = math.atan2(lookahead[1] - pose[1], lookahead[0] - pose[0])
    alpha = psi - math.radians(pose[2])
    kappa = 2 * math.sin(alpha) / L_d
    R = 1 / kappa if kappa != 0 else float('inf')
    omega = v * kappa
    delta = math.atan(wheelbase * kappa)
    return L_d, alpha, kappa, R, omega, delta


"""
3A(b). Dynamic window [4 points]
Current (v_c, w_c) = (0.4 m/s, 0.2 rad/s).
Limits V_s: 0 <= v <= 0.45 m/s, |w| <= 1.0 rad/s.
Accelerations: v_dot = 0.5 m/s^2 (v_dot_b = v_dot), w_dot = 1.0 rad/s^2, dt = 0.2 s.
(i) Compute V_d and V_s intersect V_d.
(ii) Admissibility V_a: v <= sqrt(2 * dist * v_dot_b) for c1..c4.
(iii) Evaluate G(v, w) = w1*heading + w2*dist + w3*v with w1=1.0, w2=0.2, w3=0.5
      for admissible candidates; select command and comment on margin between top two.
"""

DWA_CANDIDATES_3AB = [
    ("c1", 0.30, 0.0, 0.60, 1.20),
    ("c2", 0.45, 0.0, 0.70, 0.15),
    ("c3", 0.30, 0.4, 0.95, 0.80),
    ("c4", 0.45, 0.4, 0.90, 0.50),
]


def evaluate_dwa_3ab(
    v_c=0.4,
    w_c=0.2,
    v_limits=(0.0, 0.45),
    w_limits=(-1.0, 1.0),
    v_dot=0.5,
    w_dot=1.0,
    dt=0.2,
    candidates=DWA_CANDIDATES_3AB,
    weights=(1.0, 0.2, 0.5),
):
    """
    Computes V_d, V_s ∩ V_d, checks admissibility V_a for each candidate, and evaluates G(v, w).
    """
    V_d = (v_c - v_dot * dt, v_c + v_dot * dt, w_c - w_dot * dt, w_c + w_dot * dt)
    V_s_and_V_d = (max(V_d[0], v_limits[0]), min(V_d[1], v_limits[1]),
                   max(V_d[2], w_limits[0]), min(V_d[3], w_limits[1]))
    admissible = []
    admissibility_checks = []
    for name, v, w, heading, dist in candidates:
        v_safe_max = math.sqrt(2 * dist * v_dot)
        is_admissible = v <= v_safe_max
        admissibility_checks.append((name, v, v_safe_max, is_admissible))
        if is_admissible:
            admissible.append((name, v, w, heading, dist))
    scored_candidates = []
    for name, v, w, heading, dist in admissible:
        G = weights[0] * heading + weights[1] * dist + weights[2] * v
        scored_candidates.append((name, v, w, heading, dist, G))
    scored_candidates.sort(key=lambda x: x[5], reverse=True)

    margin = (
        scored_candidates[0][5] - scored_candidates[1][5]
        if len(scored_candidates) >= 2
        else None
    )
    return V_d, V_s_and_V_d, admissibility_checks, scored_candidates, margin


"""
3A(c). Potential field [2 points]
Point robot q = (2, 1), goal q_goal = (5, 5).
Attractive potential (paraboloid for ||q - q_goal|| <= rho, cone otherwise):
    k_a = 0.5, rho = 2, k_b = rho * k_a.
Circular obstacle: centre (2, 2), radius 0.5, k_r = 0.2, d0 = 1.0,
where d is distance from q to the obstacle SURFACE.
Repulsive force: F_rep = k_r * (1/d - 1/d0) * (1/d^2) * grad_d  for d <= d0,
where grad_d is the unit vector pointing from obstacle towards robot.
Compute F_att, F_rep, total force, compare direction of total force with direction to goal,
and explain how a local minimum can arise.
"""


def compute_potential_field_3ac(
    q=(2.0, 1.0),
    q_goal=(5.0, 5.0),
    k_a=0.5,
    rho=2.0,
    obs_center=(2.0, 2.0),
    obs_radius=0.5,
    k_r=0.2,
    d0=1.0,
):
    """
    Computes attractive force, repulsive force, total force, and direction comparison.
    """
    k_b = rho * k_a
    d_goal = math.hypot(q_goal[0] - q[0], q_goal[1] - q[1])
    if d_goal <= rho:
        F_att = (-k_a * (q[0] - q_goal[0]), -k_a * (q[1] - q_goal[1]))
    else:
        F_att = (-k_b * (q[0] - q_goal[0]) / d_goal, -k_b * (q[1] - q_goal[1]) / d_goal)
    d_center = math.hypot(obs_center[0] - q[0], obs_center[1] - q[1])
    d_obs = d_center - obs_radius
    if d_obs <= d0:
        grad_d = ((q[0] - obs_center[0]) / d_center, (q[1] - obs_center[1]) / d_center)
        F_rep = (k_r * (1/d_obs - 1/d0) * (1/d_obs**2) * grad_d[0], k_r * (1/d_obs - 1/d0) * (1/d_obs**2) * grad_d[1])
    else:
        F_rep = (0.0, 0.0)
    F_total = (F_att[0] + F_rep[0], F_att[1] + F_rep[1])
    angle_total = math.atan2(F_total[1], F_total[0])
    angle_goal = math.atan2(q_goal[1] - q[1], q_goal[0] - q[0])
    print(f"Direction of F_total: {math.degrees(angle_total)} degrees")
    print(f"Direction to goal: {math.degrees(angle_goal)} degrees")
    return F_att, F_rep, F_total


"""
3A(d). Stopping distance [3 points]
v = 0.8 m/s, reaction time t_r = 0.25 s, braking a_max = 1.0 m/s^2,
localization margin 2*sigma_loc = 0.06 m, LiDAR reliable range = 1.5 m.
d_stop = v * t_r + v^2 / (2 * a_max) + 2*sigma_loc.
Compute d_stop (identifying each term), find largest safe speed for d_stop <= 1.5 m,
state which term dominates at high speed and what that implies when speed is doubled.
"""


def compute_stopping_distance_3ad(
    v=0.8,
    t_r=0.25,
    a_max=1.0,
    margin_2sigma=0.06,
    lidar_range=1.5,
):
    """
    Computes stopping-distance components at speed v and solves for max safe speed within lidar_range.
    """
    reaction_dist = v * t_r
    braking_dist = v**2 / (2 * a_max)
    loc_margin = margin_2sigma
    d_stop = reaction_dist + braking_dist + loc_margin

    a = 1 / (2 * a_max)
    b = t_r
    c = loc_margin - lidar_range
    discriminant = b**2 - 4 * a * c
    if discriminant < 0:
        v_safe = 0.0  # No real solution, safe speed is zero
    else:
        v_safe = (-b + math.sqrt(discriminant)) / (2 * a)

    return reaction_dist, braking_dist, loc_margin, d_stop, v_safe


if __name__ == "__main__":
    print("=== 1A(a): Inflation Radius & Doorway C_free ===")
    r_robot = 0.30          # Radius of the robot (m)
    e_track = 0.08          # Worst-case tracking error (m)
    doorway_width = 1.10    # Width of the doorway (m)

    case_1_sigma_x = 0.04   # Standard deviation in x-direction (m)
    case_1_sigma_y = 0.06   # Standard deviation in y-direction (m)
    case_2_sigma_y = 0.09   # Updated standard deviation in y-direction (m)

    r_infl_1 = compute_inflation_radius(r_robot, case_1_sigma_x, case_1_sigma_y, e_track)
    r_infl_2 = compute_inflation_radius(r_robot, case_1_sigma_x, case_2_sigma_y, e_track)

    print(f"Case 1: r_infl = {r_infl_1:.2f} m")
    is_free_1, free_width_1 = check_doorway_cfree(doorway_width, r_infl_1)
    print(f"Doorway in C_free: {is_free_1}, Free width: {free_width_1:.2f} m")

    print(f"Case 2: r_infl = {r_infl_2:.2f} m")
    is_free_2, free_width_2 = check_doorway_cfree(doorway_width, r_infl_2)
    print(f"Doorway in C_free: {is_free_2}, Free width: {free_width_2:.2f} m")

    print("\n=== 1A(b): Dijkstra Calculation ===")

    graph = build_undirected_graph(EDGES_1AB)
    dist, prev, expansion_order, trace = dijkstra_trace(graph, "S", "G")
    path = reconstruct_path(prev, "S", "G")
    print(f"Shortest path: {path}")
    print(f"Total cost: {dist['G']}")

    for i, (expanded_node, distance, neighbors) in enumerate(trace):
        print(f"Iteration {i + 1}: Expanded node: {expanded_node}, Distance: {distance}")
        if not neighbors:
            print("  No updates")
        for neighbor, neighbor_distance, new_prev in neighbors:
            print(f"  Neighbor: {neighbor}, Tentative distance: {neighbor_distance}, Predecessor: {new_prev}")
    print(f"Expansion order: {expansion_order}")

    print("\n=== 1A(c): A* and Heuristics ===")

    print("True cost-to-go h*(n):")
    h_star = compute_true_cost_to_go(graph, "G")
    for node in sorted(h_star.keys()):
        print(f"Node: {node}, h(n): {HEURISTIC_1AC[node]}, h*(n): {h_star[node]}")
    is_admissible, violations = check_admissibility(HEURISTIC_1AC, h_star)
    print(f"Is heuristic admissible? {is_admissible}")
    if not is_admissible:
        print("Violations:")
        for node, h_val, h_star_val in violations:
            print(f"Node: {node}, h(n): {h_val}, h*(n): {h_star_val}")
    all_consistent, checks = check_consistency(graph, HEURISTIC_1AC, CONSISTENCY_EDGES_1AC)
    print(f"Is heuristic consistent? {all_consistent}")
    for n, n_prime, cost, lhs, rhs, holds in checks:
        print(f"Check: {n} -> {n_prime}, cost: {cost}, h({n})={lhs}, h({n_prime})+cost={rhs}, holds: {holds}")

    astar_g, astar_prev, astar_expansion_order, astar_trace_log = astar_trace(graph, "S", "G", HEURISTIC_1AC)
    astar_path = reconstruct_path(astar_prev, "S", "G")
    print(f"A* Shortest path: {astar_path}")
    print(f"A* Total cost: {astar_g['G']}")
    for i, (expanded_node, g_val, h_val, f_val, neighbors) in enumerate(astar_trace_log):
        print(f"Iteration {i + 1}: Expanded node: {expanded_node}, g: {g_val}, h: {h_val}, f: {f_val}")
        if not neighbors:
            print("  No updates")
        for neighbor, new_g, neighbor_h, new_f, prev_node in neighbors:
            print(f"  Neighbor: {neighbor}, New g: {new_g}, h: {neighbor_h}, New f: {new_f}, Predecessor: {prev_node}")

    print(f"A* Expansion Order: {astar_expansion_order}")
    print(f"Dijkstra Expansion Order: {expansion_order}")
    print(f"Length of A* Expansion Order: {len(astar_expansion_order)}")
    print(f"Length of Dijkstra Expansion Order: {len(expansion_order)}")

    h2 = dict(HEURISTIC_1AC)
    h2["B"] = 7
    is_admissible_h2, violations_h2 = check_admissibility(h2, h_star)
    print(f"Is h2 admissible? {is_admissible_h2}")
    if not is_admissible_h2:
        print("Violations in h2:")
        for node, h_val, h_star_val in violations_h2:
            print(f"Node: {node}, h2(n): {h_val}, h*(n): {h_star_val}")
    astar_g_h2, astar_prev_h2, astar_expansion_order_h2, astar_trace_log_h2 = astar_trace(graph, "S", "G", h2)
    astar_path_h2 = reconstruct_path(astar_prev_h2, "S", "G")
    print(f"A* with h2 Shortest path: {astar_path_h2}")
    print(f"A* with h2 Total cost: {astar_g_h2['G']}")
    print(f"A* with h2 Expansion Order: {astar_expansion_order_h2}")
    print(f"Length of A* with h2 Expansion Order: {len(astar_expansion_order_h2)}")
    
    for i, (expanded_node, g_val, h_val, f_val, neighbors) in enumerate(astar_trace_log_h2):
        print(f"Iteration {i + 1}: Expanded node: {expanded_node}, g: {g_val}, h: {h_val}, f: {f_val}")
        if not neighbors:
            print("  No updates")
        for neighbor, new_g, neighbor_h, new_f, prev_node in neighbors:
            print(f"  Neighbor: {neighbor}, New g: {new_g}, h: {neighbor_h}, New f: {new_f}, Predecessor: {prev_node}")

    print("\n=== 1A(d): Tie-breaking — the f-plateau ===")
    all_equal_target, _ = check_f_plateau()
    print(f"All cells have f = 10: {all_equal_target}")

    print("\n=== 2A(a): Growing an RRT by Hand ===")
    tree, _, path_to_goal, total_length, trace = run_rrt_hand_trace(RRT_INIT_TREE_2AA, RRT_SAMPLES_2AA)
    for sample, dists, n_near, new_node, dist_obs, dist_goal, event in trace:
        dist_str = ", ".join(f"{k}: {v:.3f}" for k, v in dists.items())
        goal_str = f"{dist_goal:.3f} m" if dist_goal is not None else "N/A"
        print(
            f"Sample {sample}: dists=({dist_str}) | nearest={n_near} | "
            f"n_new=({new_node[0]:.3f}, {new_node[1]:.3f}) | "
            f"d_obs={dist_obs:.3f} m | d_goal={goal_str} | {event}"
        )
    print(f"Path to goal: {path_to_goal}")
    print(f"Total length: {total_length:.3f} m")

    print("\n=== 2A(b): One RRT* Step ===")
    (
        rrt_star_tree,
        initial_costs,
        near_set,
        chosen_parent,
        c_x,
        rewired_nodes,
        final_updated_costs,
    ) = run_rrt_star_step(RRT_STAR_TREE_2AB)
    print("Initial costs:", {k: round(v, 3) for k, v in initial_costs.items()})
    print("Near set:", list(near_set.keys()))
    print(f"Chosen parent of x: {chosen_parent}, c(x) = {c_x:.3f}")
    print(f"Rewired nodes: {rewired_nodes}")
    print("Final updated costs:", {k: round(v, 3) for k, v in final_updated_costs.items()})
    print(f"Updated tree: {rrt_star_tree}")

    print("\n=== 2A(c): Dubins LSL Path ===")
    R_min, c_start, c_goal, L_straight, phi, alpha1, alpha2, arc1, arc2, total_length, straight_line_distance = compute_dubins_lsl()
    print(f"R_min: {R_min:.3f} m, c_start: ({c_start[0]:.3f}, {c_start[1]:.3f}), c_goal: ({c_goal[0]:.3f}, {c_goal[1]:.3f})")
    print(f"Straight segment: L = {L_straight:.3f} m, direction phi = {phi:.3f} rad ({math.degrees(phi):.3f} deg)")
    print(f"Arc 1: alpha1 = {alpha1:.3f} rad ({math.degrees(alpha1):.3f} deg), length = {arc1:.3f} m")
    print(f"Arc 2: alpha2 = {alpha2:.3f} rad ({math.degrees(alpha2):.3f} deg), length = {arc2:.3f} m")
    print(f"Total LSL length: {total_length:.3f} m, Straight-line distance: {straight_line_distance:.3f} m")

    print("\n=== 2A(d): Time Parameterisation ===")
    t_acc, d_acc, t_cruise, T, v_arc_max, can_reach_v_max = compute_time_parameterisation()
    print(f"Acceleration time t_acc: {t_acc:.3f} s, Acceleration distance d_acc: {d_acc:.3f} m, Cruise time t_cruise: {t_cruise:.3f} s")
    print(f"Total time T: {T:.3f} s, Arc speed limit: {v_arc_max:.3f} m/s, Can reach v_max on 1.0 m path: {can_reach_v_max}")

    print("\n=== 3A(a): Pure Pursuit ===")
    L_d, alpha, kappa, R, omega, delta = compute_pure_pursuit()
    print(
        f"L_d: {L_d:.3f} m, alpha: {alpha:.3f} rad ({math.degrees(alpha):.3f} deg), "
        f"kappa: {kappa:.3f} m^-1, R: {R:.3f} m, omega: {omega:.3f} rad/s, "
        f"delta: {delta:.3f} rad ({math.degrees(delta):.3f} deg)"
    )

    print("\n=== 3A(b): Dynamic Window ===")
    V_d, V_s_and_V_d, admissibility_checks, scored_candidates, margin = evaluate_dwa_3ab()
    print(f"V_d: v in [{V_d[0]:.2f}, {V_d[1]:.2f}] m/s, w in [{V_d[2]:.2f}, {V_d[3]:.2f}] rad/s")
    print(f"V_s ∩ V_d: v in [{V_s_and_V_d[0]:.2f}, {V_s_and_V_d[1]:.2f}] m/s, w in [{V_s_and_V_d[2]:.2f}, {V_s_and_V_d[3]:.2f}] rad/s")
    for name, v_val, v_max_safe, ok in admissibility_checks:
        cmp_op = "<=" if ok else ">"
        print(f"  {name}: v={v_val:.2f} m/s {cmp_op} sqrt(2*dist*v_dot_b)={v_max_safe:.3f} m/s -> {'ADMISSIBLE' if ok else 'REJECTED'}")
    for name, v_val, w_val, heading, dist, G_val in scored_candidates:
        print(f"  {name} (v={v_val:.2f}, w={w_val:.2f}): G = {G_val:.3f}")
    if scored_candidates:
        best = scored_candidates[0]
        print(f"Selected command: {best[0]} -> (v={best[1]:.2f} m/s, w={best[2]:.2f} rad/s), margin over 2nd = {margin:.3f}")

    print("\n=== 3A(c): Potential Field ===")
    F_att, F_rep, F_total = compute_potential_field_3ac()
    print(f"Attractive force F_att: {F_att}, Repulsive force F_rep: {F_rep}, Total force F_total: {F_total}")

    print("\n=== 3A(d): Stopping Distance ===")
    reaction_dist, braking_dist, loc_margin, d_stop, v_safe = compute_stopping_distance_3ad()
    print(f"Reaction distance: {reaction_dist:.3f} m, Braking distance: {braking_dist:.3f} m, Localization margin: {loc_margin:.3f} m")
    print(f"Stopping distance d_stop: {d_stop:.3f} m, Largest safe speed v_safe: {v_safe:.3f} m/s")

    # =========================================================================
    # REMAINING WRITTEN PDF TODO CHECKLIST (all Python math above is verified!)
    # =========================================================================
    # TODO (PDF 1A(a)): Write 1 sentence explaining what sigma_y = 0.09 m closing the doorway in C_free means for the robot.
    # TODO (PDF 1A(b)): State when G first receives a tentative distance (Iteration 3) and explain why Dijkstra must NOT stop then.
    # TODO (PDF 1A(c)): Explain why A* never expands E, and what the h2(B)=7 result shows about admissibility and optimality.
    # TODO (PDF 1A(d)): Write the short algebraic proof showing g(x, y) + h(x, y) = 10 for all 0 <= x, y <= 5.
    # TODO (PDF 2A(c)): Write 1 sentence describing a situation where a Reeds-Shepp path is required instead of Dubins.
    # TODO (PDF 2A(d)): Write 1-2 sentences using d_acc from (i) explaining why 1.0 m cannot reach v_max and how the speed profile shape changes.
    # TODO (PDF 3A(a)): Write 1 sentence stating how a larger look-ahead distance L_d changes tracking behaviour.
    # TODO (PDF 3A(b)): Comment on the narrow margin (0.035) between the best two admissible candidates (c3 vs. c4).
    # TODO (PDF 3A(c)): Compare F_total's direction (0 deg) with the goal direction (53.13 deg) and explain how a local minimum can arise.
    # TODO (PDF 3A(d)): State which term dominates at high speed and what happens to that term when speed is doubled.
    # TODO (PDF General): Show governing equations, substitutions, intermediate steps, explicit units (and rad vs. deg), plus your AI-use statement.