import numpy as np

def rastrigin(X):
    """
    Rastrigin function in 2D.
    Global minimum at (0,0), f(0,0) = 0
    f(x, y) = 20 + x² + y² – 10 * [cos(2πx) + cos(2πy)]
    """
    x, y = X
    return 20 + x**2 + y**2 - 10 * (np.cos(2 * np.pi * x) + np.cos(2 * np.pi * y))
