# Problem 2, A)
from fractions import Fraction
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")  # save the drawings to files without opening a window
import matplotlib.pyplot as plt

DRAWING_FOLDER = Path(__file__).parent
np.set_printoptions(precision=4, suppress=True)

W_TR = np.array([[np.cos(np.radians(60)), -np.sin(np.radians(60)), 3.0],
                 [np.sin(np.radians(60)), np.cos(np.radians(60)), 2.0],
                 [0, 0, 1]])

RTS = np.array([[1, 0, 0.3],
                 [0, 1, 0],
                 [0, 0, 1]])

W_TS = W_TR @ RTS
print("Problem 2, A)")
print("W_TR:")
print(W_TR)
print("RTS:")
print(RTS)
print("W_TS = W_TR * RTS:")
print(W_TS)

print("World pose of the lidar (x, y, yaw):")
print(f"x = {W_TS[0, 2]:.2f} m")
print(f"y = {W_TS[1, 2]:.2f} m")
print(f"yaw = {np.degrees(np.arctan2(W_TS[1, 0], W_TS[0, 0])):.2f} degrees")

# Problem 2, B)
zk = np.array([[4, 4/np.sqrt(3), 2, 4/np.sqrt(3), 4],
               [np.radians(-30), 0, np.radians(30), np.radians(60), np.radians(90)]])

# (i) Convert to Cartesian coordinates in {S}, one homogeneous point per column
points_S = np.array([[r * np.cos(beta) for r, beta in zip(zk[0], zk[1])],
                     [r * np.sin(beta) for r, beta in zip(zk[0], zk[1])],
                     [1] * 5])

print("\nProblem 2, B)")
print("(i) Points in {S}:")
for k in range(5):
    print(f"p{k + 1}_S = ({points_S[0, k]:.4f}, {points_S[1, k]:.4f})")

# (ii) Transform the whole scan to {W} with a single product
points_W = W_TS @ points_S

print("\n(ii) Points in {W} (3x5 matrix, one point per column):")
print(points_W)


# Line through the first two points of a scan: y = m * x + b
def wall_line(points):
    p1 = points[:2, 0]
    p2 = points[:2, 1]
    m = (p2[1] - p1[1]) / (p2[0] - p1[0])
    b = p1[1] - m * p1[0]
    # Remove floating point noise, so a zero slope does not print as -0.0000
    return np.round(m, 10) + 0.0, b


# Perpendicular distance from a point to the line y = m * x + b
def distance_to_wall(position, m, b):
    return abs(m * position[0] - position[1] + b) / np.sqrt(m**2 + 1)


# (iii) Equation of the wall in {W}, and its distance from the robot
m, b = wall_line(points_W)
robot_position = W_TR[:2, 2]
distance = distance_to_wall(robot_position, m, b)

print("\n(iii) Wall:")
print(f"Equation of the wall in {{W}}: y = {m:.4f} * x + {b:.4f}")
print(f"Perpendicular distance from the robot's position to the wall: {distance:.4f} m")


# Problem 2, C)
R = W_TR[:2, :2]
t = W_TR[:2, 2]

RTR = R.T @ R
print("\nProblem 2, C)")
print("Check that R is orthonormal:")
print("R^T * R =")
print(RTR)

# Build the inverse from the lecture formula: [R^T, -R^T * t; 0, 1]
RTW = np.eye(3)
RTW[:2, :2] = R.T
RTW[:2, 2] = -R.T @ t

# Show that the product of RTW and W_TR is the identity
product = RTW @ W_TR
print("\nCheck that RTW * W_TR is the identity:")
print("RTW * W_TR =")
print(product)

# Transposing R alone is not enough: the translation does not cancel
R_only = np.eye(3)
R_only[:2, :2] = R.T
R_only[:2, 2] = t
print("\nTransposing R but keeping t:")
print(R_only @ W_TR)

# Express the goal in {R}
pW = np.array([5.0, 6.0, 1.0])
pR = RTW @ pW
print("\nGoal in {R}:")
print(f"pR = ({pR[0]:.4f}, {pR[1]:.4f})")
side = "left" if pR[1] > 0 else "right"
print(f"The goal lies to the robot's {side} (y in {{R}} is {pR[1]:.4f} m).")

# Check the distances. In {R} the robot is at the origin.
distance_W = np.linalg.norm(pW[:2] - t)
distance_R = np.linalg.norm(pR[:2])
print(f"Distance from robot to goal in {{W}}: {distance_W:.4f} m")
print(f"Distance from robot to goal in {{R}}: {distance_R:.4f} m")


# Problem 3, A)
wl = 10  # rad/s
wr = 14  # rad/s
r = 0.05  # m
l = 0.40  # m

v = (r / 2) * (wr + wl)
omega = (r / l) * (wr - wl)
R = v / omega

print("\nProblem 3, A)")
print(f"Body velocity v = {v:.4f} m/s")
print(f"Angular velocity ω = {omega:.4f} rad/s")
print(f"Turning radius R = {R:.4f} m")

if omega > 0:
    print("The robot curves to the left (counter-clockwise).")
else:
    print("The robot curves to the right (clockwise).")

# Problem 3, B)
pose = np.array([2.0, 1.0, np.pi / 2])
x, y, theta = pose
sketch_general_ICR_position = np.array([x - R * np.sin(theta), y + R * np.cos(theta)])
print("\nProblem 3, B)")
print(f"ICR position in world coordinates: ({sketch_general_ICR_position[0]:.4f}, {sketch_general_ICR_position[1]:.4f})")


# Sketch of the robot, its heading and the ICR
def draw_icr_sketch(x, y, theta, icr, radius, wheelbase, filename):
    heading = np.array([np.cos(theta), np.sin(theta)])
    left = np.array([-np.sin(theta), np.cos(theta)])
    position = np.array([x, y])
    half_track = wheelbase / 2

    fig, ax = plt.subplots(figsize=(7, 6))

    # Path of the robot: a circle around the ICR
    start = theta - np.pi / 2
    angles = np.linspace(start - 0.5, start + 1.4, 100)
    ax.plot(icr[0] + radius * np.cos(angles), icr[1] + radius * np.sin(angles),
            color="tab:green", linestyle="--", label="Path of the robot")

    # Robot body and wheels
    corners = np.array([position + sign_h * 0.25 * heading + sign_l * half_track * left
                        for sign_h, sign_l in [(1, 1), (1, -1), (-1, -1), (-1, 1)]])
    ax.fill(corners[:, 0], corners[:, 1], color="lightgray", edgecolor="black", zorder=2)
    for side in (1, -1):
        wheel_center = position + side * half_track * left
        wheel = np.array([wheel_center - 0.12 * heading, wheel_center + 0.12 * heading])
        ax.plot(wheel[:, 0], wheel[:, 1], color="black", linewidth=5, zorder=3)

    # Heading arrow
    ax.annotate("", xy=position + 0.8 * heading, xytext=position,
                arrowprops=dict(arrowstyle="-|>", color="tab:blue", linewidth=2), zorder=4)
    ax.text(*(position + 0.85 * heading + np.array([0.05, 0.0])), "Heading θ = π/2", color="tab:blue")

    # Radius from the robot to the ICR
    ax.plot([x, icr[0]], [y, icr[1]], color="tab:red", linewidth=1.5, zorder=1)
    middle = (position + icr) / 2
    ax.text(middle[0], middle[1] + 0.06, f"R = {radius:.1f} m", color="tab:red", ha="center")

    # Labelled points
    ax.plot(*icr, "x", color="tab:red", markersize=11, markeredgewidth=3, zorder=4)
    ax.text(icr[0], icr[1] - 0.2, f"ICR ({icr[0]:.1f}, {icr[1]:.1f})", color="tab:red", ha="center")
    ax.plot(x, y, "o", color="black", markersize=4, zorder=5)
    ax.text(x + 0.3, y - 0.05, f"Robot ({x:.1f}, {y:.1f})")

    ax.set_xlabel("x in {W} [m]")
    ax.set_ylabel("y in {W} [m]")
    ax.set_title("Problem 3(b): the ICR lies to the robot's left")
    ax.set_xlim(0.0, 3.2)
    ax.set_ylim(0.2, 2.6)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(DRAWING_FOLDER / filename, dpi=200)
    plt.close(fig)


draw_icr_sketch(x, y, theta, sketch_general_ICR_position, R, l, "problem3b_icr.png")

# Problem 3, C)
v = 0.5  # m/s
omega = 0.75  # rad/s
def find_wheel_speeds(v, omega, r, l):
    wl = (v - (l / 2) * omega) / r
    wr = (v + (l / 2) * omega) / r
    return wl, wr

wl, wr = find_wheel_speeds(v, omega, r, l)
print("\nProblem 3, C)")
print(f"Required wheel speeds: ωL = {wl:.4f} rad/s, ωR = {wr:.4f} rad/s")

if abs(wl) > 12 or abs(wr) > 12:
    print("The command is not feasible due to motor saturation.")
else:
    print("The command is feasible.")

# If the command is not feasible, we can scale it down to fit within the motor limits.
# Scaling the linear and angular velocity by the same factor keeps R = v / omega unchanged.
# This preserves the shape of the path, and the robot just takes longer to drive it.
if abs(wl) > 12 or abs(wr) > 12:
    print(f"Original turning radius: R = {v / omega:.4f} m")
    # Scale down the velocities
    scale = 12 / max(abs(wl), abs(wr))
    v *= scale
    omega *= scale
    wl, wr = find_wheel_speeds(v, omega, r, l)
    print(f"Adjusted wheel speeds: ωL = {wl:.4f} rad/s, ωR = {wr:.4f} rad/s")
    R = v / omega if omega != 0 else float('inf')
    print(f"Adjusted linear velocity: v = {v:.4f} m/s")
    print(f"Adjusted angular velocity: ω = {omega:.4f} rad/s")
    print(f"Adjusted turning radius: R = {R:.4f} m")

# Problem 3, D)
pose = np.array([0.0, 0.0, 0.0])
commands = [
    (1.0, 1.0, 3.0, "3"),  # c1
    (0.5, 1.5, np.pi / 4, "π/4"),  # c2
    (-1.0, 1.0, np.pi / 8, "π/8"),  # c3
    (2.0, 2.0, 1.0, "1")  # c4
]

# Print a rational value exactly, e.g. 3.5 -> 7/2
def exact(value):
    if np.isinf(value):
        return "inf"
    return str(Fraction(value).limit_denominator(1000))


# Print an angle as an exact multiple of pi, e.g. 1.5708 -> π/2
def exact_angle(value):
    multiple = Fraction(value / np.pi).limit_denominator(1000)
    if multiple == 0:
        return "0"
    numerator = "π" if multiple.numerator == 1 else f"{multiple.numerator}π"
    return numerator if multiple.denominator == 1 else f"{numerator}/{multiple.denominator}"


print("\nProblem 3, D)")
for i, (vL, vR, t, t_label) in enumerate(commands):
    v = (vR + vL) / 2
    omega = (vR - vL) / 0.50  # l = 0.50 m for the second robot
    R = v / omega if omega != 0 else float('inf')
    delta_theta = omega * t

    if omega == 0:
        # Straight line motion
        x_new = pose[0] + v * t * np.cos(pose[2])
        y_new = pose[1] + v * t * np.sin(pose[2])
        motion_type = "straight line"
    else:
        # Circular arc motion
        x_new = pose[0] + (v / omega) * (np.sin(pose[2] + delta_theta) - np.sin(pose[2]))
        y_new = pose[1] - (v / omega) * (np.cos(pose[2] + delta_theta) - np.cos(pose[2]))
        motion_type = "pure rotation" if v == 0 else "circular arc"

    pose = np.array([x_new, y_new, pose[2] + delta_theta])

    print(f"Command c{i + 1}: vL = {exact(vL)} m/s, vR = {exact(vR)} m/s, t = {t_label} s")
    print(f"v = {exact(v)} m/s, ω = {exact(omega)} rad/s, R = {exact(R)} m, ∆θ = {exact_angle(delta_theta)} rad")
    print(f"Resulting pose: ({exact(pose[0])} m, {exact(pose[1])} m, {exact_angle(pose[2])} rad)")
    print(f"Motion type: {motion_type}\n")

# Problem 3, E)
#i
straight_distance = 2.0  # m
epsilon = 0.005
l = 0.50  # m
delta_theta_straight = epsilon * straight_distance / l
print("\nProblem 3, E)")
print(f"(i) Heading error for straight motion: ∆θ = {delta_theta_straight:.6f} rad, which is {np.degrees(delta_theta_straight):.6f} degrees")

# ii
delta_theta_rotate = np.pi / 2 * (epsilon / 2)  # only the excess over the commanded 90 degrees
print(f"(ii) Heading error for rotation: ∆θ = {delta_theta_rotate:.6f} rad, which is {np.degrees(delta_theta_rotate):.6f} degrees")

# ii, per lap and after 10 laps
odometry_heading_error_per_lap = 4 * (delta_theta_straight + delta_theta_rotate)
odometry_heading_error_after_10_laps = 10 * odometry_heading_error_per_lap
print(f"(ii) Heading error accumulated per lap: {odometry_heading_error_per_lap:.6f} rad, which is {np.degrees(odometry_heading_error_per_lap):.6f} degrees")
print(f"Heading error after 10 laps: {odometry_heading_error_after_10_laps:.6f} rad, which is {np.degrees(odometry_heading_error_after_10_laps):.6f} degrees")

# Problem 4, A)

# Problem 4, B)
L = 2.5  # m
d = 1.6  # m
R = 8.0  # m

def compute_steering_angles(L, d, R):
    delta_inner = np.arctan(L / (R - d / 2))
    delta_outer = np.arctan(L / (R + d / 2))
    return delta_inner, delta_outer

delta_inner, delta_outer = compute_steering_angles(L, d, R)

print("\nProblem 4, B)")
print(f"Inner steering angle: {np.degrees(delta_inner):.2f} degrees")
print(f"Outer steering angle: {np.degrees(delta_outer):.2f} degrees")

# Verify the Ackermann condition
condition = d / L
cot_difference = 1 / np.tan(delta_outer) - 1 / np.tan(delta_inner)
print(f"d / L = {condition:.4f}")
print(f"cot(δ_outer) - cot(δ_inner) = {cot_difference:.4f}")
print(f"Condition satisfied: {np.isclose(condition, cot_difference)}")

# Compute the equivalent single bicycle-model steering angle
delta = np.arctan(L / R)
print(f"Equivalent single bicycle-model steering angle: {np.degrees(delta):.2f} degrees")
print(f"Angle lies between outer and inner: {delta_outer < delta < delta_inner}")


# Drawing of the Ackermann geometry for 4(a), using the proportions from 4(b)
def draw_ackermann_geometry(L, d, R, delta_inner, delta_outer, filename):
    icr = np.array([-R, 0.0])
    inner_wheel = np.array([-d / 2, L])
    outer_wheel = np.array([d / 2, L])

    fig, ax = plt.subplots(figsize=(11, 6.5))

    # Car outline and axles
    ax.plot([-d / 2, d / 2], [0, 0], color="black", linewidth=2)
    ax.plot([-d / 2, d / 2], [L, L], color="black", linewidth=2)
    ax.plot([0, 0], [0, L], color="black", linewidth=2)

    # Rear wheels point straight ahead
    for wheel_x in (-d / 2, d / 2):
        ax.plot([wheel_x, wheel_x], [-0.3, 0.3], color="black", linewidth=5)

    # Front wheels, each perpendicular to its line to the ICR
    for wheel, steering in ((inner_wheel, delta_inner), (outer_wheel, delta_outer)):
        direction = np.array([-np.sin(steering), np.cos(steering)])
        ends = np.array([wheel - 0.3 * direction, wheel + 0.3 * direction])
        ax.plot(ends[:, 0], ends[:, 1], color="black", linewidth=5)
        ax.plot([wheel[0], wheel[0]], [L, L + 0.75], color="gray", linestyle=":")

    # Wheel axes meet at the ICR, on the extended rear axle
    ax.plot([-d / 2, icr[0]], [0, 0], color="gray", linestyle="--")
    ax.plot([icr[0], inner_wheel[0]], [icr[1], inner_wheel[1]], color="tab:blue")
    ax.plot([icr[0], outer_wheel[0]], [icr[1], outer_wheel[1]], color="tab:orange")
    ax.plot(*icr, "x", color="tab:red", markersize=11, markeredgewidth=3)
    ax.text(icr[0], -0.35, "ICR", color="tab:red", ha="center")

    # Steering angles at the wheels
    for wheel, steering, color, name, x_shift in (
        (inner_wheel, delta_inner, "tab:blue", "δ_inner", -0.65),
        (outer_wheel, delta_outer, "tab:orange", "δ_outer", 0.1),
    ):
        arc = np.linspace(np.pi / 2, np.pi / 2 + steering, 30)
        ax.plot(wheel[0] + 0.6 * np.cos(arc), wheel[1] + 0.6 * np.sin(arc), color=color)
        ax.text(wheel[0] + x_shift, L + 0.8, name, color=color)

    # The same angles at the ICR
    for steering, color, arc_radius, name in ((delta_inner, "tab:blue", 3.0, "δ_inner"), (delta_outer, "tab:orange", 2.2, "δ_outer")):
        arc = np.linspace(0, steering, 30)
        ax.plot(icr[0] + arc_radius * np.cos(arc), icr[1] + arc_radius * np.sin(arc), color=color)
        ax.text(icr[0] + arc_radius + 0.1, 0.1 if arc_radius > 2.5 else 0.08, name, color=color, fontsize=8)

    # Dimensions
    def dimension(start, end, label, label_position):
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="<->", color="dimgray"))
        ax.text(*label_position, label, color="dimgray", ha="center", va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=1))

    dimension((d / 2 + 0.5, 0), (d / 2 + 0.5, L), "L", (d / 2 + 0.75, L / 2))
    dimension((-d / 2, L + 1.15), (d / 2, L + 1.15), "d", (0, L + 1.35))
    dimension((icr[0], -0.8), (0, -0.8), "R", (-R / 2, -0.8))
    dimension((icr[0], -1.25), (-d / 2, -1.25), "R - d/2", (-(R + d / 2) / 2, -1.25))
    dimension((icr[0], -1.7), (d / 2, -1.7), "R + d/2", (-(R - d / 2) / 2, -1.7))

    ax.set_title("Problem 4(a): both front wheel axes pass through the same ICR (left turn)")
    ax.set_xlim(-R - 0.6, d / 2 + 1.3)
    ax.set_ylim(-2.1, L + 1.7)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(DRAWING_FOLDER / filename, dpi=200)
    plt.close(fig)


draw_ackermann_geometry(L, d, R, delta_inner, delta_outer, "problem4a_ackermann.png")

# Problem 4, C)


# Problem 4, D)
print("\nProblem 4, D)")
platforms = [
    ("Differential drive", 3, 2, "Nonholonomic"),
    ("Ackermann (bicycle)", 3, 2, "Nonholonomic"),
    ("Mecanum (4 wheels)", 3, 3, "Holonomic")
]
print(f"{'Platform':<25} {'Configuration-space DOF':<25} {'Velocity-space DOF':<25} {'Classification':<15}")
for platform, config_dof, velocity_dof, classification in platforms:
    print(f"{platform:<25} {config_dof:<25} {velocity_dof:<25} {classification:<15}")

# Problem 5, A)
p_F_given_A = (0.95 * 0.02) / (0.95 * 0.02 + 0.10 * 0.98)
print(f"\nProblem 5, A)")
print(f"p(F | A) = {p_F_given_A:.4f}")

# Problem 5, B)
p_F_given_A1_A2 = (0.95**2 * 0.02) / (0.95**2 * 0.02 + 0.10**2 * 0.98)
print(f"\nProblem 5, B)")
print(f"p(F | A1, A2) = {p_F_given_A1_A2:.4f}")

# Problem 5, C)
p_F_same_log = p_F_given_A  # the repeated test on one log counts as one alarm
print(f"\nProblem 5, C)")
print(f"p(F | A1, A2) = {p_F_same_log:.4f}")

# Problem 5, D)

delta_t = 1.0  # s
# Two position histories that end at the same xt
history1 = [0.0, 1.0]  # implies v = 1.0 m/s
history2 = [-1.0, 1.0]  # implies v = 2.0 m/s
v1 = (history1[1] - history1[0]) / delta_t
v2 = (history2[1] - history2[0]) / delta_t
xt_next1 = history1[1] + v1 * delta_t
xt_next2 = history2[1] + v2 * delta_t
print(f"\nProblem 5, D)")
print(f"History 1: positions {history1}, v = {v1:.2f} m/s -> xt+1 = {xt_next1:.2f} m")
print(f"History 2: positions {history2}, v = {v2:.2f} m/s -> xt+1 = {xt_next2:.2f} m")


# Problem 6, A)
step1_bel = np.array([1/6] * 6)

def sensor_model(z, x):
    if z == "door":
        return 0.8 if x in [1, 4] else 0.2
    else:
        return 0.2 if x in [1, 4] else 0.8
print("\nProblem 6")

# Update step bel(xt) = η p(zt | xt) bel(xt)
def update_belief(bel, z):
    bel_new = np.zeros_like(bel)
    for x in range(len(bel)):
        bel_new[x] = sensor_model(z, x) * bel[x]
    eta = 1 / np.sum(bel_new)
    bel_new *= eta
    return bel_new, eta

# Problem 6, B)
# (b) Compute bel(x0) after incorporating z1
z1 = "door"
bel_x0_after_z1, eta_z1 = update_belief(step1_bel, z1)
print(f"\n(b) Belief after incorporating z1 = '{z1}': {bel_x0_after_z1}")
print(f"Normaliser η = {eta_z1:.4f}, sum of belief = {np.sum(bel_x0_after_z1):.4f}")

# (c) Compute the predicted belief bel(x1) after u = forward
def predict_belief(bel, u):
    bel_pred = np.zeros_like(bel)
    for x in range(len(bel)):
        bel_pred[(x + 1) % 6] += 0.7 * bel[x]
        bel_pred[(x + 2) % 6] += 0.15 * bel[x]
        bel_pred[x] += 0.15 * bel[x]
    return bel_pred

# (c) Compute the predicted belief bel(x1) after u = forward
bel_x1_after_u = predict_belief(bel_x0_after_z1, "forward")
print("\n(c) Predicted belief after u = 'forward':")
for i in range(6):
    print(f"cell {i}: 0.7 * {bel_x0_after_z1[(i - 1) % 6]:.4f} + 0.15 * {bel_x0_after_z1[(i - 2) % 6]:.4f}"
          f" + 0.15 * {bel_x0_after_z1[i]:.4f} = {bel_x1_after_u[i]:.4f}")
print(f"Sum of predicted belief = {np.sum(bel_x1_after_u):.4f}")

# (d) Compute bel(x1) after incorporating z2
z2 = "door"
bel_x1_after_z2, eta_z2 = update_belief(bel_x1_after_u, z2)
print(f"\n(d) Belief after incorporating z2 = '{z2}': {bel_x1_after_z2}")
print(f"Normaliser η = {eta_z2:.4f}, sum of belief = {np.sum(bel_x1_after_z2):.4f}")
