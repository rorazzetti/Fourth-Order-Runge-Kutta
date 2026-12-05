"""Lyapunov exponent calculation for driven damped non-linear pendulum.

This module calculates the Lyapunov exponent by simulating the driven damped
non-linear pendulum, demonstrating how small changes in initial conditions reveal
the exponential divergence characteristic of chaotic systems.
"""
# %%
import numpy as np
import matplotlib.pyplot as plt
from driven_damped_pendulum import simulate_driven

plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
# %%
# Simulate for two different initial conditions

# state_initial_n = np.array([theta_0, omega_0, damping coefficient, driver amplitude,
# driver frequency])

# Run the pendulum to remove transient chaos:

state_initial_0 = np.array([0.15, 0.0, 0.25, 0.8, 2.0/3.0])
state_values_0 = simulate_driven(state_initial_0, 450, 300)

delta_theta_0 = 0.05
theta_1 = state_values_0[-1, 0]
omega_12 = state_values_0[-1, 1]
omega_D = 2.0/3.0
damping = 0.25
amplitude = 0.8

# Benettin's algorithm: evolve one period, measure divergence, renormalise, repeat
periods = 300
steps = 300
T_drive = 2*np.pi / omega_D

log_ratios = np.zeros(periods)
lyapunov_running = np.zeros(periods)

theta_ref = theta_1
omega_ref = omega_12
theta_pert = theta_1 + delta_theta_0
omega_pert = omega_12

for i in range(periods):
    # Evolve reference and perturbed trajectories for one driver period
    state_initial_1 = np.array(
        [theta_ref, omega_ref, damping, amplitude, omega_D])
    state_initial_2 = np.array(
        [theta_pert, omega_pert, damping, amplitude, omega_D])

    state_values_1 = simulate_driven(state_initial_1, 1, steps)
    state_values_2 = simulate_driven(state_initial_2, 1, steps)

    # Measure separation after one period
    delta_theta = np.angle(
        np.exp(1j * (state_values_1[-1, 0] - state_values_2[-1, 0])))
    delta_omega = state_values_1[-1, 1] - state_values_2[-1, 1]
    separation = np.sqrt(delta_theta**2 + delta_omega**2)

    log_ratios[i] = np.log(separation / delta_theta_0)

    # Running average of the Lyapunov exponent
    lyapunov_running[i] = np.sum(log_ratios[:i+1]) / ((i+1) * T_drive)

    # Renormalise: reset perturbed trajectory to delta_theta_0 away from reference
    theta_ref = state_values_1[-1, 0]
    omega_ref = state_values_1[-1, 1]
    theta_pert = theta_ref + delta_theta_0 * (delta_theta / separation)
    omega_pert = omega_ref + delta_theta_0 * (delta_omega / separation)

lyapunov_exponent = lyapunov_running[-1]
print(f"Lyapunov exponent: λ = {lyapunov_exponent:.4f}")

# Plot running Lyapunov exponent vs number of periods
period_numbers = np.arange(1, periods + 1)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(period_numbers, lyapunov_running, color="k")
ax.axhline(y=lyapunov_exponent, color='r', linestyle='--',
           label=rf'$\lambda = {lyapunov_exponent:.4f}$')
ax.set_xlabel('Number of Drive Periods')
ax.set_ylabel(r'Lyapunov Exponent, $\lambda$')
ax.legend(frameon=False)
plt.tight_layout()
plt.show()
plt.show()

# %%
