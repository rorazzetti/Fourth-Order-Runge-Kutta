"""Poincaré section analysis for driven damped pendulum.

This module generates and visualizes the Poincaré section of a driven
damped non-linear pendulum by sampling the system at discrete time intervals.
"""
# %%
from numba import njit
import matplotlib.pyplot as plt
import numpy as np
from runge_kutta import numba_rk4
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'

# Defining driven damped non-linear pendulum


@njit
def driven_damped(t, state, B, A, omega_D):
    """Calculates values for the driven damped non-linear pendulum equation of motion.

    Arguments:
        t = current step.
        state = state vector of angle, theta, and angular velocity, omega.
        B = damping coefficient.
        A = driver amplitude.
        omega_D = driver angular frequency.

    Returns:
        np.array([d0dt, dwdt]) = numpy array of angular velocity and angular acceleration.
    """
    theta = state[0]
    w = state[1]

    d0dt = w
    dwdt = - B * d0dt - np.sin(theta) + A * np.cos(omega_D*t)

    return np.array([d0dt, dwdt])


# Function that calls rk4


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

    return state_values


if __name__ == "__main__":
    # Set initial conditions
    state_initial = np.array([0.0, 1.0, 0.25, 1.51, 2.0/3.0])

    steps = 300
    periods = 10000
    nsteps = steps * periods

    state_values = simulate_driven(state_initial, periods, steps)

    transient = int(0.1*nsteps)
    state_values[:, 0] = (state_values[:, 0] + np.pi) % (2 * np.pi) - np.pi
    theta = state_values[:, 0]
    omega = state_values[:, 1]

    plt.plot(theta[transient::steps], omega[transient::steps],
             linestyle=" ", marker=".", markersize=1)
    # %%
