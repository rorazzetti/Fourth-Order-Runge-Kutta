"""Runge-Kutta numerical integration methods.

This module provides implementations of the 4th order Runge-Kutta method
for solving differential equations, including a standard version and a
numba-optimized version for improved performance.
"""
from numba import njit


# regular rk4


def rk4(y, t, h, f, *args):
    """Solve differential equations with a 4th order Runge-Kutta method.

    Arguments:
        y = position (dependent variable).
        t = current step (independent variable).
        h = step size.
        f = function, f(t,y).

    Returns:
        y_new = updated position.
    """
    k_1 = h*f(t, y, *args)
    k_2 = h*f(t + 0.5*h, y + 0.5*k_1, *args)
    k_3 = h*f(t + 0.5*h, y + 0.5*k_2, *args)
    k_4 = h*f(t + h, y + k_3, *args)

    y_new = y + (k_1 + 2.0*k_2 + 2.0*k_3 + k_4)/6.0
    return y_new


# numba function of rk4


@njit
def numba_rk4(y, t, h, f, *args):
    """Solve differential equations with a 4th order Runge-Kutta method.

    Built with numba compatibility.

    Arguments:
        y = position (dependent variable).
        t = current step (independent variable).
        h = step size.
        f = function, f(t,y).
        *args = extra arguments to be passed.

    Returns:
        y_new = updated position.
    """
    k_1 = h*f(t, y, *args)
    k_2 = h*f(t + 0.5*h, y + 0.5*k_1, *args)
    k_3 = h*f(t + 0.5*h, y + 0.5*k_2, *args)
    k_4 = h*f(t + h, y + k_3, *args)

    y_new = y + (k_1 + 2.0*k_2 + 2.0*k_3 + k_4)/6.0
    return y_new
