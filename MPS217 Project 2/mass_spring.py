"""Mass-spring system simulation and RK4 convergence analysis.

This module simulates a mass-spring system using the Runge-Kutta method
and analyzes the method's convergence rate and energy conservation.
"""
# %%
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress
from runge_kutta import rk4
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'

# Check the method is coded correctly by finding the order of accuracy

# Create a mass spring system:


def mass_spring(t, state):
    """Calculates values for the mass-spring ODE.

    Arguments:
        t = current step.
        state = state vector of position, y and velocity, v.

    Returns:
        np.array([dydt, dvdt]) = numpy array of acceleration and velocity.
    """
    y = state[0]
    v = state[1]
    m = 1
    k = 1

    dvdt = -1*(k/m)*y
    dydt = v

    return np.array([dydt, dvdt])


if __name__ == "__main__":
    # Define initial conditions

    y_0 = 1.0
    v_0 = 0.0
    t_start = 0
    t_end = 10*2*np.pi

    # Define arrays

    num_steps = np.linspace(100, 1000, 50, dtype=int)

    h_values = np.empty(len(num_steps))
    gte_positions = np.empty(len(num_steps))
    gte_velocities = np.empty(len(num_steps))

    # Test the convergence of the RK4 by finding the GTE

    for i in range(len(num_steps)):
        steps = num_steps[i]
        h = (t_end - t_start) / steps
        h_values[i] = h
        t_values = np.linspace(t_start, t_end, steps + 1)
        state_values = np.empty([steps+1, 2])
        state_values[0] = np.array([y_0, v_0])

        for j in range(steps):
            state_values[j+1] = rk4(state_values[j],
                                    t_values[j], h, mass_spring)
        exact_positions = np.cos(t_values)
        exact_velocities = -1 * np.sin(t_values)

        gte_positions[i] = np.max(np.abs(state_values[:, 0] - exact_positions))
        gte_velocities[i] = np.max(
            np.abs(state_values[:, 1] - exact_velocities))

    plt.plot(h_values, gte_positions, linestyle=" ", marker=".", color="k")
    plt.xlabel("Step Size, h")
    plt.ylabel("Global Truncation Error, E")
    plt.show()

    fit = linregress(np.log(h_values), np.log(gte_positions))
    plt.plot(np.log(h_values), np.log(gte_positions),
             linestyle=" ",
             marker=".",
             color="k",
             label="Numerical Error")
    plt.plot(np.log(h_values), fit[0]*np.log(h_values) + fit[1],
             color="r",
             label="Fit: slope, $n = 3.99$")
    plt.xlabel("log(h)")
    plt.ylabel("log(E)")
    plt.legend(frameon=False)
    plt.show()
    print("The code converges to", fit[0])
    # %%
    # Testing conservation of energy

    # Build rk4 for a step size h

    t_start = 0
    t_end = 1000*2*np.pi
    steps = 200000

    h = (t_end - t_start) / steps  # Avoids floating point errors

    t_values = np.linspace(t_start, t_end, steps + 1)
    state_values = np.empty([steps+1, 2])
    state_values[0] = np.array([y_0, v_0])

    for i in range(steps):
        state_values[i+1] = rk4(state_values[i], t_values[i], h, mass_spring)

    u = 0.5*1*(state_values[:, 0])**2
    ek = 0.5*1*(state_values[:, 1])**2

    plt.plot(t_values, u+ek)
    plt.ylim(0, 1)
    e_fit = linregress(t_values, u+ek)
    print(e_fit[0])

    # %%
    # Varying the initial conditions

    t_start = 0
    t_end = 10*2*np.pi
    steps = 2000
    h = (t_end - t_start) / steps

    # Initial conditions with varying velocity
    y_0 = np.zeros(6)
    v_0 = 0.1*np.linspace(0, 10, 6)
    t_values = np.linspace(t_start, t_end, steps + 1)

    # Setting arrays
    state_values = np.empty([steps + 1, 2, 6])
    state_values[0] = np.array([y_0, v_0])

    # Call rk4 function
    for i in range(steps):
        state_values[i+1] = rk4(state_values[i], t_values[i], h, mass_spring)

    # Creating phase space
    for i in range(6):
        plt.plot(state_values[:, 0, i], state_values[:, 1, i], color="k")
    plt.xlabel("Position, x")
    plt.ylabel("Velocity, v")
    # %%
    y_0 = 1.0
    v_0 = 0.0
    t_start = 0
    t_end = 10*2*np.pi

    # Define arrays

    num_steps = np.linspace(100, 1000, 50, dtype=int)

    h_values = np.empty(len(num_steps))
    gte_positions = np.empty(len(num_steps))
    gte_velocities = np.empty(len(num_steps))

    # Test the convergence of the RK4 by finding the GTE

    for i in range(len(num_steps)):
        steps = num_steps[i]
        h = (t_end - t_start) / steps
        h_values[i] = h
        t_values = np.linspace(t_start, t_end, steps + 1)
        state_values = np.empty([steps+1, 2])
        state_values[0] = np.array([y_0, v_0])

        for j in range(steps):
            state_values[j+1] = rk4(state_values[j],
                                    t_values[j], h, mass_spring)
        exact_positions = np.cos(t_values)
        exact_velocities = -1 * np.sin(t_values)

        gte_positions[i] = np.max(np.abs(state_values[:, 0] - exact_positions))
        gte_velocities[i] = np.max(
            np.abs(state_values[:, 1] - exact_velocities))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(h_values, gte_positions, linestyle=" ", marker=".", color="k")
    ax1.set_xlabel("Step Size, h")
    ax1.set_ylabel("Global Truncation Error, E")

    fit = linregress(np.log(h_values), np.log(gte_positions))
    ax2.plot(np.log(h_values), np.log(gte_positions),
             linestyle=" ",
             marker=".",
             color="k",
             label="Numerical Error")
    ax2.plot(np.log(h_values), fit[0]*np.log(h_values) + fit[1],
             color="r",
             label=r"Fit: slope, $n = 3.99$")
    ax2.set_xlabel("log(h)")
    ax2.set_ylabel("log(E)")
    ax2.legend(frameon=False)

    ax1.set_title("(a)", loc='left', fontweight='bold')
    ax2.set_title("(b)", loc='left', fontweight='bold')

    plt.tight_layout()
    plt.show()

    print("The code converges to", fit[0])
    # %%
    # Testing conservation of energy

    # Build rk4 for a step size h

    t_start = 0
    t_end = 10000*2*np.pi
    steps = 3000000

    h = (t_end - t_start) / steps  # Avoids floating point errors

    t_values = np.linspace(t_start, t_end, steps + 1)
    state_values = np.empty([steps+1, 2])
    state_values[0] = np.array([y_0, v_0])

    for i in range(steps):
        state_values[i+1] = rk4(state_values[i], t_values[i], h, mass_spring)

    u = 0.5*1*(state_values[:, 0])**2
    ek = 0.5*1*(state_values[:, 1])**2

    plt.plot(t_values, u+ek)
    plt.ylim(0, 1)
    e_fit = linregress(t_values, u+ek)
    print(e_fit[0])

# %%
T = u+ek
print(T[0]-T[-1])
print(T[0])
# %%
