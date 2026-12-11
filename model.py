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

# Step 3 - energy
def energy(T, V, U=0.0):
    """
    Calculate the Hopfield network's energy for a given network state.

    The energy consists of two terms:
    1. Interaction energy between different neurons.
    2. Threshold contribution from active neurons.

    Parameters
    ----------
    T : np.ndarray
        Connection-weight matrix of shape (N, N).
    V : np.ndarray or list
        Current binary state of N neurons.
    U : float or np.ndarray, optional
        Threshold applied to each neuron. Can be a scalar or
        an array of N individual thresholds (default: 0.0).

    Returns
    -------
    float
        Total energy of the network.
    """

    # Convert the neuron states into a NumPy array.
    V = np.asarray(V)

    # Create a mask to exclude self-connections (i == j).
    N = len(V)
    mask = ~np.eye(N, dtype=bool)

    # Calculate the interaction energy, excluding diagonal terms.
    interaction_energy = -0.5 * np.sum(
        T * np.outer(V, V) * mask
    )

    # Calculate the threshold contribution.
    threshold_energy = np.sum(np.asarray(U) * V)

    # Return the total network energy as a Python float.
    return float(interaction_energy + threshold_energy)

# Step 4 - run_async
def run_async(T, V, rng, U=0.0, max_sweeps=100):
    """
    Evolve a Hopfield network using asynchronous neuron updates
    until the network reaches a stationary state or max_sweeps
    is reached.

    During each sweep, every neuron gets one opportunity to
    update in a randomly determined order.

    Parameters
    ----------
    T : np.ndarray
        Connection-weight matrix of shape (N, N).
    V : np.ndarray
        Initial binary state of N neurons.
    rng : np.random.Generator
        Random number generator used to generate neuron update orders.
    U : float or np.ndarray, optional
        Threshold shared by all neurons or an array of N individual
        thresholds (default: 0.0).
    max_sweeps : int, optional
        Maximum number of complete update sweeps (default: 100).

    Returns
    -------
    tuple
        V_final : np.ndarray
            Final binary state of the network as an integer array.
        energies : list of float
            Network energy at the starting state and after every
            completed sweep.
    """

    # Work on a copy so that the original state remains unchanged.
    V = np.asarray(V, dtype=int).copy()

    # Get the number of neurons.
    N = len(V)

    # Convert thresholds to a NumPy array for scalar or
    # per-neuron threshold handling.
    thresholds = np.asarray(U)

    # Record the energy of the initial network state.
    energies = [energy(T, V, U)]

    # Perform asynchronous updates for at most max_sweeps.
    for _ in range(max_sweeps):

        # Track whether any neuron changes its state during this sweep.
        changed = False

        # Generate a random permutation of neuron indices.
        for i in rng.permutation(N):

            # Select the threshold corresponding to the current neuron.
            U_i = thresholds.item() if thresholds.ndim == 0 else thresholds[i]

            # Store the neuron's previous state.
            old_state = V[i]

            # Update the neuron using its current network state.
            V[i] = update_neuron(T, V, i, U_i)

            # Check whether the neuron changed its state.
            if V[i] != old_state:
                changed = True

        # Record the energy after completing the entire sweep.
        energies.append(energy(T, V, U))

        # Stop when a complete sweep produces no state changes.
        if not changed:
            break

    # Return the final state and the energy history.
    return V, energies

# Step 5 - balanced_thresholds
def balanced_thresholds(T):
    """
    Calculate balanced thresholds for a 0/1 Hopfield network.

    Each neuron's threshold is set to half the sum of its
    connection weights, excluding its self-connection.
    This makes the 0/1 network behave equivalently to a
    network using bipolar (-1/+1) neuron states.

    Parameters
    ----------
    T : np.ndarray
        Connection-weight matrix of shape (N, N).

    Returns
    -------
    np.ndarray
        Float array of shape (N,) containing the threshold
        for each neuron.
    """

    # Calculate the sum of each row, excluding diagonal entries.
    row_sums = np.sum(T, axis=1) - np.diag(T)

    # Each neuron's threshold is half its total connection weight.
    U = 0.5 * row_sums

    # Return thresholds as a floating-point NumPy array.
    return np.asarray(U, dtype=float)

