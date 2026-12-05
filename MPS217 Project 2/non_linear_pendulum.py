"""Non-linear pendulum simulation and period analysis.

This module simulates the behavior of an undamped non-linear pendulum
and analyzes how the period of oscillation varies with initial conditions.
"""
# %%
import numpy as np
import matplotlib.pyplot as plt
from runge_kutta import rk4
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'

# Defining the non-linear pendulum equation of motion


def pendulum(t, state):
    """Calculates values for the undamped pendulum equation of motion.

    Arguments:
        t = current step
        state = state vector of angle, theta and angular velocity, omega
        A = normalised pendulum length (set to 1)

    Returns:
        np.array([d0dt, dwdt]) = numpy array of angular velocity and angular acceleration
    """
    theta = state[0]
    w = state[1]
    A = 1

    dwdt = -1*A*np.sin(theta)
    d0dt = w

    return np.array([d0dt, dwdt])
# Defining the period calculator algorithm


def period(time_series, data):
    """Calculates the period for even and odd parity functions.

    Arguments:
        time_series = time steps.
        data = positional data for each time step.

    Returns:
        period = period of oscillation for the function.
        np.nan = if there is no oscillation/period.
    """
    zero_points = np.where(np.diff(np.signbit(data)))[0]

    if len(zero_points) >= 2:
        t_val = time_series[zero_points]
        period = (t_val[1] - t_val[0]) * 2
        return period

    else:
        return np.nan


# %%
if __name__ == "__main__":
    t_start = 0
    t_end = 200
    steps = 20000
    h = (t_end - t_start) / steps

    # Set variable intial conditions (Angle)
    theta_0 = np.linspace(-np.pi, np.pi, 50)
    omega_0 = np.zeros(50)

    # Set up arrays
    t_values_1 = np.linspace(t_start, t_end, steps + 1)
    state_values_1 = np.empty([steps + 1, 2, 50])
    state_values_1[0] = np.array([theta_0, omega_0])

    # Call RK4
    for i in range(steps):
        state_values_1[i+1] = rk4(state_values_1[i],
                                  t_values_1[i], h, pendulum)

    # Call period function
    periods = np.array([period(t_values_1, state_values_1[:, 0, i])
                       for i in range(50)])

    # %%
    t_start = 0
    t_end = 200
    steps = 20000
    h = (t_end - t_start) / steps

    # Set variable intial conditions (Angle)
    theta_0 = np.zeros(5)
    omega_0 = np.linspace(1, 10, 5) * 0.3

    # Set up arrays
    t_values = np.linspace(t_start, t_end, steps + 1)
    state_values = np.empty([steps + 1, 2, 5])
    state_values[0] = np.array([theta_0, omega_0])

    # Call RK4
    for i in range(steps):
        state_values[i+1] = rk4(state_values[i], t_values[i], h, pendulum)

    state_values[:, 0, :] = (state_values[:, 0, :] +
                             np.pi) % (2 * np.pi) - np.pi

    for i in range(5):
        plt.plot(state_values[:, 0, i], state_values[:, 1, i],
                 linestyle=" ", marker=".", markersize=1, color="k")
    plt.xlabel(r"Angle, $\theta$")
    plt.ylabel(r"Angular Velocity, $\omega$")

    # %%
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for i in range(5):
        ax1.plot(state_values[:, 0, i], state_values[:, 1, i],
                 linestyle=" ", marker=".", markersize=1, color="k")
    ax1.set_ylabel("Angular Velocity, $\\omega$")
    ax1.set_xlabel("Angle, $\\theta$")

    ax2.plot(theta_0, periods, label="Nonlinear Pendulum", color="k")
    ax2.plot(theta_0, np.full(len(periods), fill_value=np.pi*2),
             label=r"Period = 2$\pi$", color="k", linestyle="--")
    ax2.set_ylabel("Period Length, $T$")
    ax2.set_xlabel("Initial Angle, $\\theta$")
    ax2.legend(frameon=False)

    ax1.set_title("(a)", loc='left', fontweight='bold')
    ax2.set_title("(b)", loc='left', fontweight='bold')
    plt.tight_layout()
    plt.show()
# %%
