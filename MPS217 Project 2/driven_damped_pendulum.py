"""Driven damped pendulum simulation using Runge-Kutta method.

This module simulates the behavior of a driven damped non-linear pendulum
with specified driver amplitude and frequency.
"""
# %%
import numpy as np
from numba import njit
import matplotlib.pyplot as plt
from runge_kutta import numba_rk4
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'

# Defining driven damped non-linear pendulum


@njit
def driven_damped(t, state, B, A, omega_D):
    """Calculates values for the driven damped non-linear pendulum equation of motion.

    Built for numba compatibility.

    Arguments:
        t = current step.
        state = state vector of angle, theta, and angular velocity, omega.
        B = damping coefficient.
        A = driver amplitude.
        omega_D = driver angular frequency.

    Returns:
        state_result = numpy array of angular velocity and angular acceleration.
    """
    theta = state[0]
    w = state[1]

    d0dt = w
    dwdt = - B * d0dt - np.sin(theta) + A * np.cos(omega_D*t)

    state_result = np.empty_like(state)
    state_result[0] = d0dt
    state_result[1] = dwdt

    return state_result


# Function that integrates with rk4


@njit
def simulate_driven(state_initial, periods, steps):
    """Simulates the driven damped non-linear pendulum by calling the rk4 function.

    Built for numba compatibility.

    Arguments:
        state_initial = state vector containing the initial conditions
            [theta_0, omega_0, damping coefficient, driver amplitude,
            driver frequency].
        periods = number of driver cycles to simulate.
        steps_period = number of time steps in each driver cycle.

    Returns:
        state_values = numpy array containing the simulated data.
    """
    theta_0 = state_initial[0]
    omega_0 = state_initial[1]
    damping = state_initial[2]
    amplitude = state_initial[3]
    omega_D = state_initial[4]
    t_start = 0.0

    nsteps = periods*steps
    h = (2.0 * np.pi) / (omega_D * steps)
    t_end = periods*2*np.pi / omega_D
    t_values = np.linspace(t_start, t_end, nsteps + 1)
    state_values = np.empty((nsteps + 1, 2))
    state_values[0] = np.array([theta_0, omega_0])

    for i in range(nsteps):
        state_values[i+1] = numba_rk4(state_values[i], t_values[i],
                                      h, driven_damped, damping, amplitude, omega_D)
    state_values[:, 0] = (state_values[:, 0] + np.pi) % (2 * np.pi) - np.pi

    return state_values


# %%
if __name__ == "__main__":

    # None Chaotic Systems
    # Period-1 Orbit
    state_initial_1 = np.array([0.0, 1.0, 0.5, 0.9, 2.0/3.0])

    steps = 3000
    periods = 1000
    nsteps = steps * periods
    transient = int(0.5 * nsteps)

    state_values_1 = simulate_driven(state_initial_1, periods, steps)

    theta_1 = state_values_1[:, 0]
    omega_1 = state_values_1[:, 1]
    # %%
    # Period - 2 Orbit
    state_initial_2 = np.array([0.0, 1.3, 0.5, 1.07, 2.0/3.0])

    steps = 3000
    periods = 1000
    nsteps = steps * periods
    transient = int(0.5 * nsteps)

    state_values_2 = simulate_driven(state_initial_2, periods, steps)

    theta_2 = state_values_2[:, 0]
    omega_2 = state_values_2[:, 1]
# %%
    # Period - 4 Orbit
    state_initial_4 = np.array([0.0, 1.0, 0.5, 1.47, 2.0/3.0])

    steps = 3000
    periods = 1000
    nsteps = steps * periods
    transient = int(0.5 * nsteps)

    state_values_4 = simulate_driven(state_initial_4, periods, steps)

    theta_4 = state_values_4[:, 0]
    omega_4 = state_values_4[:, 1]
# %%
    # Chaos
    state_initial_c = np.array([0.0, 1.0, 0.5, 1.5, 2.0/3.0])

    steps = 3000
    periods = 1000
    nsteps = steps * periods
    transient = int(0.5 * nsteps)

    state_values_c = simulate_driven(state_initial_c, periods, steps)

    theta_c = state_values_c[:, 0]
    omega_c = state_values_c[:, 1]
# %%
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))

    ax1.plot(theta_1[transient::], omega_1[transient::],
             linestyle=" ", marker=".", markersize=1, color="k", alpha=0.1)
    ax1.set_ylabel("Angular Velocity, $\\omega$")
    ax1.set_xlabel("Angle, $\\theta$")
    ax1.set_title("(a)", loc='left', fontweight='bold')
    ax1.set_xlim(-np.pi, np.pi)

    ax2.plot(theta_2[transient::], omega_2[transient::],
             linestyle=" ", marker=".", markersize=1, color="k", alpha=0.1)
    ax2.set_ylabel("Angular Velocity, $\\omega$")
    ax2.set_xlabel("Angle, $\\theta$")
    ax2.set_title("(b)", loc='left', fontweight='bold')

    ax3.plot(theta_4[transient::], omega_4[transient::],
             linestyle=" ", marker=".", markersize=1, color="k", alpha=0.1)
    ax3.set_ylabel("Angular Velocity, $\\omega$")
    ax3.set_xlabel("Angle, $\\theta$")
    ax3.set_title("(c)", loc='left', fontweight='bold')

    ax4.plot(theta_c[transient::], omega_c[transient::],
             linestyle=" ", marker=".", markersize=1, color="k", alpha=0.02)
    ax4.plot(theta_c[transient::steps], omega_c[transient::steps],
             linestyle=" ", marker=".", markersize=1, color="r")
    ax4.set_ylabel("Angular Velocity, $\\omega$")
    ax4.set_xlabel("Angle, $\\theta$")
    ax4.set_title("(d)", loc='left', fontweight='bold')
    plt.show()
# %%
    # Poincaré Section

    state_initial_p = np.array([0.0, 1.0, 0.25, 1.2, 2.0/3.0])

    steps = 300
    periods = 10000
    nsteps = steps * periods
    transient = int(0.5 * nsteps)

    state_values_p = simulate_driven(state_initial_p, periods, steps)

    theta_p = state_values_p[:, 0]
    omega_p = state_values_p[:, 1]

    fig_2, (ax6, ax7) = plt.subplots(1, 2, figsize=(12, 5))

    ax6.plot(theta_p[transient::], omega_p[transient::],
             linestyle=" ",
             marker=".",
             markersize=1,
             color="k",
             alpha=0.01,)
    ax6.plot(theta_p[transient::steps], omega_p[transient::steps],
             linestyle=" ",
             marker=".",
             markersize=1,
             color="red",
             label="Poincaré Section")
    ax6.set_ylabel("Angular Velocity, $\\omega$")
    ax6.set_xlabel("Angle, $\\theta$")
    ax6.legend(frameon=False)
    ax6.set_title("(a)", loc='left', fontweight='bold')

    ax7.plot(theta_p[transient::steps], omega_p[transient::steps],
             linestyle=" ", marker=".", markersize=1, color="black")
    ax7.set_ylabel("Angular Velocity, $\\omega$")
    ax7.set_xlabel("Angle, $\\theta$")
    ax7.set_title("(b)", loc='left', fontweight='bold')
    plt.tight_layout()
    plt.show()

# %%
