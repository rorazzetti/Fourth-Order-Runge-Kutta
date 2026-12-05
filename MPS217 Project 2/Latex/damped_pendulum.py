"""Damped pendulum simulation using Runge-Kutta method.

This module simulates the behavior of a damped non-linear pendulum
with varying damping coefficients and visualizes the results.
"""
# %%

import numpy as np
import matplotlib.pyplot as plt
from runge_kutta import rk4
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
# Defining damped non-linear pendulum


def damped_pendulum(t, state, B):
    """Calculates values for the damped pendulum.

    Arguments:
        t = current step.
        state = state vector of angle, theta, and angular velocity, omega.
        B = damping coefficient.

    Returns:
        np.array([d0dt, dwdt]) = numpy array of angular velocity and angular acceleration.
    """
    theta_0 = state[0]
    w = state[1]
    A = 1

    d0dt = w
    dwdt = -1*A*np.sin(theta_0) - B*d0dt

    return np.array((d0dt, dwdt))


# %%
if __name__ == "__main__":
    # Initial conditions
    t_start = 0
    t_end = 200
    steps = 20000
    h = (t_end - t_start) / steps
    theta_0 = 0
    omega_0 = 1
    B_values = [0.25, 0.5, 2]

    # Set up arrays
    t_values = np.linspace(t_start, t_end, steps + 1)
    state_values = np.empty([steps + 1, 2, len(B_values)])
    state_values[0, 0, :] = theta_0
    state_values[0, 1, :] = omega_0

    for i in range(steps):
        state_values[i+1] = rk4(
            state_values[i], t_values[i], h,
            lambda t, state: damped_pendulum(t, state, B_values)
        )

    line_styles = ['-', '--', ':']

    for j in range(len(B_values)):
        plt.plot(state_values[:, 0, j], state_values[:, 1, j],
                 color="k",
                 linestyle=line_styles[j],
                 alpha=0.8,
                 label=f"$\\beta$ = {B_values[j]}")
    plt.ylabel("Angular Velocity, $\\omega$")
    plt.xlabel("Angle, $\\theta$")
    plt.legend(frameon=False)
    plt.show()
    # %%
