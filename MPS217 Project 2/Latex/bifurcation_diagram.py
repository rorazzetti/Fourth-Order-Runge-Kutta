"""Bifurcation diagram for the driven damped non-linear pendulum.

This module computes and visualises the bifurcation diagram by sampling
Poincaré sections across a range of driver amplitudes.
"""
# %%
import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from runge_kutta import numba_rk4
from driven_damped_pendulum import driven_damped

plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
# %%
# Amplitude bifurcation


@njit
def amplitude_bifurcation(start, end, pendulums, theta_0, omega_0, omega_D, damping):
    """Compute Poincaré section samples across a range of driver amplitudes.

    Arguments:
        start = lower bound of driver amplitude range.
        end = upper bound of driver amplitude range.
        pendulums = number of amplitude values to sample.
        theta_0 = initial angle.
        omega_0 = initial angular velocity.
        omega_D = driver angular frequency.
        damping = damping coefficient.

    Returns:
        poincare_data = angular velocities sampled at each Poincaré section.
        amplitudes = array of driver amplitude values used.
    """
    amplitudes = np.linspace(start, end, pendulums)

    periods = 1500
    steps = 300
    nsteps = periods*steps
    h = (2.0 * np.pi) / (omega_D * steps)
    t_start = 0.0
    t_end = periods*2*np.pi / omega_D
    t_values = np.linspace(t_start, t_end, nsteps + 1)
    transient = int(0.1 * nsteps)
    num_poincare = (nsteps - transient) // steps

    state_values = np.empty((2, len(amplitudes)))
    state_values[0, :] = theta_0
    state_values[1, :] = omega_0

    poincare_data = np.empty((num_poincare, len(amplitudes)))
    poincare_idx = 0

    for i in range(nsteps):
        if i >= transient and (i - transient) % steps == 0:
            poincare_data[poincare_idx, :] = state_values[1, :]
            poincare_idx += 1
        state_values = numba_rk4(state_values, t_values[i],
                                 h, driven_damped, damping, amplitudes, omega_D)

    return poincare_data, amplitudes


# %%
if __name__ == "__main__":
    """theta_0 = 1.0
    omega_0 = np.linspace(-10, 10, 15)
    omega_D = 2.0 / 3.0
    damping = 0.5

    omega_values = []

    for omega in omega_0:
        omega, amplitudes = amplitude_bifurcation(1.0, 2.0, 3000,
                                                  theta_0,
                                                  omega,
                                                  omega_D,
                                                  damping)
        omega_values.append(omega)

# %%
    colors = cm.viridis(np.linspace(0, 1, len(omega_0)))
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    for i, omega in enumerate(omega_values):
        ax.plot(amplitudes, omega.T[:, -200:], ".", color="k",
                markersize=0.4, alpha=0.01)
    plt.ylabel("Angular Velocity, $\\omega$")
    plt.xlabel("Driver Amplitude, $A$")
    plt.tight_layout()
    plt.show()"""

# %%
    theta_0 = 1.0
    omega_0 = np.linspace(-10, 10, 15)
    omega_D = 2.0 / 3.0
    damping = 0.25

    omega_values = []

    for omega in omega_0:
        omega, amplitudes = amplitude_bifurcation(1.24, 1.33, 3000,
                                                  theta_0,
                                                  omega,
                                                  omega_D,
                                                  damping)
        omega_values.append(omega)
# %%
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    for i, omega in enumerate(omega_values):
        ax.plot(amplitudes, omega.T[:, -200:], ".", color="k",
                markersize=0.4, alpha=0.01)
    ax.set_ylabel("Angular Velocity, $\\omega$")
    ax.set_xlabel("Driver Amplitude, $A$")
    plt.tight_layout()
    plt.show()
# %%
