"""
The Hopfield Network from Scratch in NumPy

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - store_patterns
import numpy as np

def store_patterns(patterns):
    """
    Store binary memory patterns using Hopfield's 1982 storage rule.

    Each binary state (0/1) is converted into a bipolar state (-1/+1).
    The connection matrix is calculated as the sum of the outer
    products of all stored patterns, with zero self-connections.

    Parameters
    ----------
    patterns : np.ndarray
        Binary memory patterns of shape (n, N), where n is the
        number of memories and N is the number of neurons.
        A single pattern of shape (N,) is also supported.

    Returns
    -------
    np.ndarray
        Integer connection matrix of shape (N, N), with a
        zero-valued diagonal.
    """

    # Convert the input into a NumPy array.
    patterns = np.asarray(patterns)

    # Treat a single 1D pattern as one memory.
    if patterns.ndim == 1:
        patterns = patterns.reshape(1, -1)
    elif patterns.ndim != 2:
        raise ValueError("patterns must be a 1D or 2D array.")

    # Ensure that all memory states are binary (0 or 1).
    if not np.all((patterns == 0) | (patterns == 1)):
        raise ValueError("All pattern entries must be either 0 or 1.")

    # Convert binary states (0, 1) into bipolar states (-1, +1).
    bipolar_patterns = 2 * patterns.astype(np.int64, copy=False) - 1

    # Calculate the connection matrix by summing outer products.
    weights = bipolar_patterns.T @ bipolar_patterns

    # Neurons must not have self-connections.
    np.fill_diagonal(weights, 0)

    return weights

# Step 2 - update_neuron
def update_neuron(T, V, i, U=0.0):
    """
    Update the state of a single neuron using Hopfield's
    asynchronous threshold-based update rule.

    Parameters
    ----------
    T : np.ndarray
        Connection-weight matrix of shape (N, N).
    V : np.ndarray
        Current binary state of all N neurons.
    i : int
        Index of the neuron to update.
    U : float, optional
        Activation threshold of the neuron (default: 0.0).

    Returns
    -------
    int
        New state of neuron i:
        - 1 if its input exceeds the threshold.
        - 0 if its input is below the threshold.
        - Its current state if the input equals the threshold.
    """

    # Calculate the neuron's input from all other neurons.
    # Exclude neuron i itself, regardless of T[i, i].
    h_i = sum(
        T[i, j] * V[j]
        for j in range(len(V))
        if j != i
    )

    # Apply the threshold-based update rule.
    if h_i > U:
        return 1
    elif h_i < U:
        return 0
    else:
        # Preserve the current state when input equals threshold.
        return int(V[i])

