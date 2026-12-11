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

# Step 6 - recall_errors
def recall_errors(T, patterns, n_flips, rng, U=0.0):
    """
    Test the Hopfield network's ability to recall stored memories
    from corrupted versions of the original patterns.

    Each memory is corrupted by flipping n_flips bits, passed
    through asynchronous recall, and compared with its original
    pattern using Hamming distance.

    Parameters
    ----------
    T : np.ndarray
        Connection-weight matrix of shape (N, N).
    patterns : np.ndarray
        Stored binary memory patterns of shape (n, N).
    n_flips : int
        Number of bits to randomly flip in each memory.
    rng : np.random.Generator
        Random number generator used for corruption and recall.
    U : float or np.ndarray, optional
        Threshold shared by all neurons or individual neuron
        thresholds (default: 0.0).

    Returns
    -------
    np.ndarray
        Integer array of shape (n,), containing the number of
        incorrect bits in each recalled memory.
    """

    # Get the number of stored memory patterns.
    n_memories = len(patterns)

    # Initialize an integer array to store recall errors.
    errors = np.zeros(n_memories, dtype=int)

    # Test each stored memory in its original order.
    for s in range(n_memories):

        # Corrupt the current memory by flipping n_flips bits.
        # flip_bits returns the corrupted starting state.
        start = flip_bits(patterns[s], n_flips, rng)

        # Run asynchronous recall until the network becomes stable.
        final_state, _ = run_async(T, start, rng, U=U)

        # Calculate the Hamming distance from the original memory.
        errors[s] = hamming(final_state, patterns[s])

    # Return the number of incorrect bits for every memory.
    return errors

# Step 7 - basin_curve
def basin_curve(N, n, distances, n_trials, seed, balanced=False):
    """
    Measure the basin of attraction of a Hopfield network.

    For each specified corruption distance, run multiple trials.
    Each trial generates random memories, corrupts one selected
    memory, identifies the nearest stored memory, and tests whether
    asynchronous recall converges exactly to that nearest memory.

    Parameters
    ----------
    N : int
        Number of neurons in the network.
    n : int
        Number of random memory patterns to store.
    distances : iterable
        Numbers of bits to flip when corrupting a memory.
    n_trials : int
        Number of independent trials for each corruption distance.
    seed : int
        Seed used to initialize the random number generator.
    balanced : bool, optional
        If True, use balanced thresholds. Otherwise, use zero
        thresholds (default: False).

    Returns
    -------
    list of float
        Fraction of successful recall trials for each corruption
        distance, in the same order as the input distances.
    """

    # Initialize one random number generator for the entire experiment.
    rng = np.random.default_rng(seed)

    # Store the recall success rate for each corruption distance.
    curve = []

    # Evaluate each specified corruption distance.
    for d in distances:

        # Count the number of successful recall trials.
        hits = 0

        # Run the requested number of independent trials.
        for _ in range(n_trials):

            # Generate random binary memory patterns.
            patterns = random_memories(n, N, rng)

            # Calculate the connection matrix.
            T = store_patterns(patterns)

            # Select balanced or zero thresholds.
            U = balanced_thresholds(T) if balanced else 0.0

            # Randomly select one of the stored memories.
            s = int(rng.integers(n))

            # Corrupt the selected memory by flipping d bits.
            start = flip_bits(patterns[s], d, rng)

            # Find the Hamming distance from the corrupted state
            # to every stored memory.
            memory_distances = np.sum(
                patterns != start,
                axis=1
            )

            # Select the nearest stored memory.
            # np.argmin returns the lowest index in case of a tie.
            target_index = int(np.argmin(memory_distances))
            target = patterns[target_index]

            # Run asynchronous recall using the selected thresholds.
            final_state, _ = run_async(T, start, rng, U)

            # Count a hit only if the final state exactly matches
            # the nearest stored memory.
            if np.array_equal(final_state, target):
                hits += 1

        # Calculate the fraction of successful recall trials.
        curve.append(float(hits / n_trials))

    # Return one recall success rate per corruption distance.
    return curve

# Step 8 - field_split
def field_split(patterns, s):
    """
    Decompose the input received by each neuron into signal
    from the selected memory and noise from all other memories.

    Parameters
    ----------
    patterns : np.ndarray
        Binary memory patterns of shape (n, N), where n is the
        number of memories and N is the number of neurons.
    s : int
        Index of the memory being analyzed.

    Returns
    -------
    tuple
        signal : np.ndarray
            Integer array of shape (N,) containing the contribution
            from the selected memory.
        noise : np.ndarray
            Integer array of shape (N,) containing the contribution
            from all other stored memories.
    """

    # Retrieve the selected memory.
    memory = patterns[s]

    # Convert the selected binary memory into bipolar states.
    bipolar_memory = 2 * memory - 1

    # Calculate the signal contributed by the selected memory.
    # Each active neuron contributes 1 to the input magnitude
    # before being multiplied by the receiving neuron's state.
    signal = bipolar_memory * (np.sum(memory) - memory)

    # Calculate the total input received by every neuron.
    T = store_patterns(patterns)
    total_input = T @ memory

    # Calculate the noise contributed by all other memories.
    noise = total_input - signal

    # Return both components as integer arrays.
    return signal.astype(int), noise.astype(int)

# Step 9 - bit_error_probability
import math


def bit_error_probability(n, N):
    """
    Estimate the probability that a neuron produces an incorrect
    bit when n random memories are stored in a Hopfield network
    containing N neurons.

    The noise is approximated by a Gaussian distribution with
    mean 0 and standard deviation:

        sigma = sqrt((n - 1) * N / 2)

    The signal magnitude is N / 2. A bit error occurs when
    the noise exceeds the signal in the wrong direction.

    Parameters
    ----------
    n : int
        Number of stored random memory patterns.
    N : int
        Number of neurons in the network.

    Returns
    -------
    float
        Estimated probability of a bit error.
        Returns 0.0 when n <= 1 because there is no noise.
    """

    # With one or zero memories, there is no interference noise.
    if n <= 1:
        return 0.0

    # Calculate the standard deviation of the Gaussian noise.
    sigma = math.sqrt((n - 1) * N / 2)

    # Calculate the signal magnitude.
    signal = N / 2

    # Calculate the Gaussian upper-tail probability.
    # math.erfc provides the complementary error function.
    probability = 0.5 * math.erfc(
        signal / (math.sqrt(2) * sigma)
    )

    return float(probability)

# Step 10 - capacity_curve
def capacity_curve(N, n_list, n_matrices, seed, balanced=False):
    """
    Measure the recall capacity of a Hopfield network as the
    number of stored memories increases.

    For each number of memories, generate multiple independent
    memory sets, store them in the network, and test recall from
    the original (uncorrupted) memories.

    Parameters
    ----------
    N : int
        Number of neurons in the network.
    n_list : iterable
        List of different numbers of memories to evaluate.
    n_matrices : int
        Number of independent memory sets generated for each
        number of memories.
    seed : int
        Seed used to initialize the random number generator.
    balanced : bool, optional
        If True, use balanced thresholds. Otherwise, use zero
        thresholds (default: False).

    Returns
    -------
    dict
        Dictionary containing two lists of floating-point values:
        - "exact": Fraction of memories recalled with zero errors.
        - "under5": Fraction of memories recalled with fewer
          than five incorrect bits.
    """

    # Initialize one random number generator for the entire experiment.
    rng = np.random.default_rng(seed)

    # Store recall success rates for each memory count.
    exact_results = []
    under5_results = []

    # Evaluate each requested number of stored memories.
    for n in n_list:

        # Initialize counters for successful recall.
        exact_count = 0
        under5_count = 0

        # Generate and test multiple independent memory sets.
        for _ in range(n_matrices):

            # Generate n random binary memories of N neurons.
            patterns = random_memories(n, N, rng)

            # Construct the Hopfield connection matrix.
            T = store_patterns(patterns)

            # Select the appropriate neuron thresholds.
            U = balanced_thresholds(T) if balanced else 0.0

            # Test recall starting from every original memory.
            errors = recall_errors(T, patterns, 0, rng, U)

            # Count memories recalled with no incorrect bits.
            exact_count += int(np.count_nonzero(errors == 0))

            # Count memories recalled with fewer than 5 errors.
            under5_count += int(np.count_nonzero(errors < 5))

        # Calculate the total number of tested memories.
        total_memories = n * n_matrices

        # Calculate and store the exact recall fraction.
        exact_results.append(float(exact_count / total_memories))

        # Calculate and store the under-5-error recall fraction.
        under5_results.append(float(under5_count / total_memories))

    # Return both capacity measurements.
    return {
        "exact": exact_results,
        "under5": under5_results
    }

# Step 11 - clip_weights
def clip_weights(T):
    """
    Clip the Hopfield connection weights to their algebraic signs.

    Each connection is replaced by:
        +1 if T[i, j] > 0
        -1 if T[i, j] < 0
         0 if T[i, j] == 0

    The diagonal is always set to zero to eliminate
    self-connections.

    Parameters
    ----------
    T : np.ndarray
        Connection-weight matrix of shape (N, N),
        containing integers or floating-point values.

    Returns
    -------
    np.ndarray
        Integer matrix of the same shape containing
        only -1, 0, and +1.
    """

    # Replace every connection with its algebraic sign.
    clipped = np.sign(T).astype(int)

    # Ensure that self-connections are always zero.
    np.fill_diagonal(clipped, 0)

    return clipped

# Step 12 - store_bounded
def store_bounded(patterns, limit=3):
    """
    Store binary memory patterns sequentially using bounded
    connection weights, clipping each connection after every
    memory is added.

    This allows newer memories to modify existing connections
    while preventing their magnitudes from exceeding the
    specified limit.

    Parameters
    ----------
    patterns : np.ndarray
        Binary memory patterns of shape (n, N), where n is the
        number of memories and N is the number of neurons.
        Memories are processed in their given order.
    limit : int, optional
        Maximum absolute value allowed for each connection
        (default: 3).

    Returns
    -------
    np.ndarray
        Integer connection matrix of shape (N, N), with all
        weights bounded between -limit and +limit and a
        zero-valued diagonal.
    """

    # Get the number of neurons.
    N = patterns.shape[1]

    # Initialize the connection matrix with zeros.
    T = np.zeros((N, N), dtype=int)

    # Add memories sequentially in their original order.
    for memory in patterns:

        # Convert binary states (0, 1) into bipolar states (-1, +1).
        bipolar_memory = 2 * memory - 1

        # Calculate the contribution of the current memory.
        contribution = np.outer(bipolar_memory, bipolar_memory)

        # Add the current memory's contribution to the weights.
        T += contribution

        # Clip every connection immediately after adding the memory.
        T = np.clip(T, -limit, limit).astype(int)

    # Remove all self-connections.
    np.fill_diagonal(T, 0)

    return T

