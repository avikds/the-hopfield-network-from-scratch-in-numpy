"""
The Hopfield Network from Scratch in NumPy scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""The Hopfield Network from Scratch in NumPy (Hopfield, 1982).

Story: store six 10 x 10 pixel letters in a network of 100 neurons with the paper's
storage rule, recover them from noisy copies with one-neuron-at-a-time updates, and
print the energy after every sweep to watch it fall. Then rerun the paper's
experiments with random memories: the signal and noise in each neuron's input, the
error rate per bit, recall against the number of stored memories next to the paper's
estimate of about 0.15 N, the basin of a memory in a 30-neuron net, clipped
connections, and bounded connections that forget old memories. Everything is seeded.
Takes well under two minutes on a CPU.
"""
import math
import numpy as np


LETTER_ART = {
    "A": ["...####...", "..##..##..", ".##....##.", "##......##", "##......##",
          "##########", "##########", "##......##", "##......##", "##......##"],
    "C": ["..######..", ".########.", "###.......", "##........", "##........",
          "##........", "##........", "###.......", ".########.", "..######.."],
    "E": ["##########", "##########", "##........", "##........", "########..",
          "########..", "##........", "##........", "##########", "##########"],
    "H": ["##......##", "##......##", "##......##", "##......##", "##########",
          "##########", "##......##", "##......##", "##......##", "##......##"],
    "J": ["##########", "##########", "......##..", "......##..", "......##..",
          "......##..", "......##..", "##....##..", "###..###..", ".######..."],
    "L": ["##........", "##........", "##........", "##........", "##........",
          "##........", "##........", "##........", "##########", "##########"],
    "T": ["##########", "##########", "....##....", "....##....", "....##....",
          "....##....", "....##....", "....##....", "....##....", "....##...."],
    "V": ["##......##", "##......##", "##......##", ".##....##.", ".##....##.",
          "..##..##..", "..##..##..", "...####...", "...####...", "....##...."],
    "X": ["##......##", ".##....##.", "..##..##..", "...####...", "....##....",
          "....##....", "...####...", "..##..##..", ".##....##.", "##......##"],
    "Z": ["##########", "##########", ".......##.", "......##..", ".....##...",
          "....##....", "...##.....", "..##......", "##########", "##########"],
}


def letter_pattern(name):
    """The 10 x 10 bitmap of one capital letter as a flat int array of 100 zeros and ones (row by row)."""
    return np.array([[1 if c == "#" else 0 for c in row] for row in LETTER_ART[name]], dtype=np.int64).ravel()


def random_memories(n, N, rng):
    """n random memory states of N neurons, every bit 0 or 1 with probability 1/2: an int array (n, N)."""
    return rng.integers(0, 2, size=(n, N))


def flip_bits(V, k, rng):
    """A copy of the 0/1 state V with k different bits flipped; the bits are the first k of rng.permutation(len(V))."""
    V = np.array(V, dtype=np.int64)
    idx = rng.permutation(len(V))[:k]
    V[idx] = 1 - V[idx]
    return V


def hamming(a, b):
    """The number of places in which two states differ."""
    return int(np.sum(np.asarray(a) != np.asarray(b)))


def show_side_by_side(states, labels, width=10):
    print("      " + "   ".join(f"{lab:<{width}}" for lab in labels))
    grids = [np.asarray(s).reshape(-1, width) for s in states]
    for r in range(grids[0].shape[0]):
        print("      " + "   ".join("".join("#" if v else "." for v in g[r]) for g in grids))


def half_point(n_list, shares):
    """The n at which a falling curve first crosses 0.5, by linear interpolation (None if it never does)."""
    for k in range(1, len(n_list)):
        if shares[k - 1] >= 0.5 > shares[k]:
            a, b = shares[k - 1], shares[k]
            return n_list[k - 1] + (a - 0.5) / (a - b) * (n_list[k] - n_list[k - 1])
    return None


def main():
    # ---- 1. Six letters in 100 neurons ----
    names = "CHLTXV"
    L = np.array([letter_pattern(c) for c in names])
    T = store_patterns(L)
    U = balanced_thresholds(T)
    print("[1] six 10 x 10 letters stored in 100 neurons (n = 6)")
    show_side_by_side(L, list(names))
    print("    pixels that are on in each letter:      " + "  ".join(f"{c} {int(p.sum())}" for c, p in zip(names, L)))
    rng = np.random.default_rng(0)
    zero = recall_errors(T, L, 0, rng)
    bal = recall_errors(T, L, 0, rng, U)
    print("    start at each letter and run until stationary; wrong pixels at the end:")
    print("      thresholds 0         " + "  ".join(f"{c} {e:>2}" for c, e in zip(names, zero)))
    print("      balanced thresholds  " + "  ".join(f"{c} {e:>2}" for c, e in zip(names, bal)))
    print("    letters are mostly blank and share blank pixels, so with thresholds of 0 the blank")
    print("    pixels get pushed on; the balanced thresholds (the +1/-1 form) keep every letter stable.")

    # ---- 2. Recall from noise, with the energy after every sweep ----
    print("\n[2] recall from noisy letters (25 of 100 pixels flipped), balanced thresholds")
    rng = np.random.default_rng(1)
    for c in "HXV":
        p = letter_pattern(c)
        start = flip_bits(p, 25, rng)
        V, E = run_async(T, start, rng, U)
        show_side_by_side([start, V], [f"noisy {c}", "recalled"])
        print(f"      energy (with the threshold term) after each sweep: {[round(e, 1) for e in E]}")
        print(f"      wrong pixels: start {hamming(start, p)}, end {hamming(V, p)};"
              f" energy never rose: {all(b <= a for a, b in zip(E, E[1:]))}")
    print("    share of letters recovered exactly (6 letters x 20 noisy copies each):")
    for k in (10, 20, 30, 40):
        rng = np.random.default_rng(10 + k)
        errs = np.concatenate([recall_errors(T, L, k, rng, U) for _ in range(20)])
        print(f"      {k:>2} pixels flipped   {np.mean(errs == 0):.3f}")

    # ---- 3. Signal and noise ----
    N, n = 100, 10
    print(f"\n[3] signal and noise in the input of each neuron, N = {N}, n = {n} random memories (20 sets)")
    rng = np.random.default_rng(2)
    noise, wrong, total, stable = [], 0, 0, []
    for _ in range(20):
        P = random_memories(n, N, rng)
        for s in range(n):
            sig, noi = field_split(P, s)
            noise.append(noi)
            wrong += int(((sig + noi) * (2 * P[s] - 1) < 0).sum())
            total += N
        stable.append(recall_errors(store_patterns(P), P, 0, rng) == 0)
    noise = np.concatenate(noise)
    p_bit = bit_error_probability(n, N)
    print(f"    noise rms: measured {noise.std():.1f}, formula sqrt((n - 1) N / 2) = {math.sqrt((n - 1) * N / 2):.1f}")
    print(f"    share of inputs with the wrong sign: measured {wrong / total:.4f}, Gaussian estimate P = {p_bit:.4f}")
    print(f"    share of memories that are stable: measured {np.mean(np.concatenate(stable)):.2f},"
          f" estimate exp(-N P) = {math.exp(-N * p_bit):.2f}, paper's simulation 0.6")

    # ---- 4. Capacity ----
    n_list = [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]
    print(f"\n[4] capacity, N = 100, start at every stored memory (10 sets of random memories per n)")
    z = capacity_curve(100, n_list, 10, seed=3)
    b = capacity_curve(100, n_list, 10, seed=3, balanced=True)
    print("        n   n/N    thresholds 0: exact  <5 wrong    balanced: exact  <5 wrong    exp(-N P), thresholds 0")
    for k, nn in enumerate(n_list):
        print(f"      {nn:>3}  {nn / 100:.2f}                {z['exact'][k]:.2f}     {z['under5'][k]:.2f}"
              f"               {b['exact'][k]:.2f}     {b['under5'][k]:.2f}         {math.exp(-100 * bit_error_probability(nn, 100)):.2f}")
    hz, hb = half_point(n_list, z["under5"]), half_point(n_list, b["under5"])
    print(f"    half of the memories recalled with fewer than 5 wrong bits at about:")
    print(f"      thresholds 0: n = {hz:.1f} ({hz / 100:.2f} N)   balanced: n = {hb:.1f} ({hb / 100:.2f} N)"
          f"   ratio {hb / hz:.2f}")
    print("    the paper: about 0.15 N for its 0/1 network, and about twice the storage with the +1/-1 thresholds")

    # ---- 5. Basin of attraction ----
    dists = [0, 2, 4, 5, 6, 8, 10, 12]
    print("\n[5] N = 30, n = 5: start d bits away from a memory; share ending in the nearest memory (200 trials)")
    bz = basin_curve(30, 5, dists, 200, seed=4)
    bb = basin_curve(30, 5, dists, 200, seed=4, balanced=True)
    print("      d                    " + "".join(f"{d:>6}" for d in dists))
    print("      thresholds 0         " + "".join(f"{x:>6.2f}" for x in bz))
    print("      balanced thresholds  " + "".join(f"{x:>6.2f}" for x in bb))
    print("    the paper: above 0.9 for d up to 5, falling to 0.2 at d = 12")

    # ---- 6. Clipped connections ----
    print("\n[6] clipped connections (sign of T only), N = 100, thresholds 0 (20 sets each)")
    rng = np.random.default_rng(5)
    for label, nn, clip in (("ordinary, n = 9 ", 9, False), ("clipped,  n = 9 ", 9, True), ("ordinary, n = 12", 12, False)):
        errs = []
        for _ in range(20):
            P = random_memories(nn, 100, rng)
            Tm = store_patterns(P)
            errs.append(recall_errors(clip_weights(Tm) if clip else Tm, P, 0, rng))
        errs = np.concatenate(errs)
        print(f"      {label}  exact {np.mean(errs == 0):.2f}   <5 wrong {np.mean(errs < 5):.2f}   mean wrong {errs.mean():.1f}")
    print("    the paper: clipped with n = 9 makes about as many errors as ordinary with n = 12")

    # ---- 7. Bounded connections forget ----
    print("\n[7] 40 random memories added one by one to 100 neurons, balanced thresholds")
    rng = np.random.default_rng(6)
    P = random_memories(40, 100, rng)
    for label, Tm in (("ordinary", store_patterns(P)), ("bounded to -3..3", store_bounded(P, limit=3))):
        errs = recall_errors(Tm, P, 0, rng, balanced_thresholds(Tm))
        strip = "".join("#" if e < 5 else "." for e in errs)
        print(f"      {label:<17} oldest {strip} newest   ({int((errs < 5).sum())} of 40 recalled with < 5 wrong bits)")
    print("    the paper: with bounded connections only the recent memories are retained")


if __name__ == "__main__":
    main()

