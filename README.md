# The Hopfield Network from Scratch in NumPy

Neural Networks and Physical Systems with Emergent Collective Computational Abilities (Hopfield, 1982), rebuilt in NumPy. Build the paper's network: neurons that are either off (0) or firing (1), connection strengths set in one shot by the paper's storage rule, and an update in which one neuron at a time, picked at random, compares its input with a threshold. Write the paper's energy and watch it fall during every recall, because no single update can raise it. Store pixel letters and recover them from noisy copies, and see why letters, which are mostly blank and share many pixels, need the thresholds the paper describes as equivalent to using +1 and -1 states. Then rerun the paper's experiments with random memories: split each neuron's input into the signal from its own memory and the noise from the others, turn that into the paper's error probability per bit, and measure how recall breaks down as more memories are stored, to set against the paper's estimate of about 0.15 N memories for N neurons. The last part tests two changes the paper tries on the connections: keeping only their sign, and bounding them so that old memories fade while new ones stay.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** store_patterns
- [x] **2.** update_neuron
- [x] **3.** energy
- [x] **4.** run_async
- [x] **5.** balanced_thresholds
- [x] **6.** recall_errors
- [x] **7.** basin_curve
- [x] **8.** field_split
- [x] **9.** bit_error_probability
- [x] **10.** capacity_curve
- [x] **11.** clip_weights
- [x] **12.** store_bounded

## Results

```
[1] six 10 x 10 letters stored in 100 neurons (n = 6)
      C            H            L            T            X            V         
      ..######..   ##......##   ##........   ##########   ##......##   ##......##
      .########.   ##......##   ##........   ##########   .##....##.   ##......##
      ###.......   ##......##   ##........   ....##....   ..##..##..   ##......##
      ##........   ##......##   ##........   ....##....   ...####...   .##....##.
      ##........   ##########   ##........   ....##....   ....##....   .##....##.
      ##........   ##########   ##........   ....##....   ....##....   ..##..##..
      ##........   ##......##   ##........   ....##....   ...####...   ..##..##..
      ###.......   ##......##   ##........   ....##....   ..##..##..   ...####...
      .########.   ##......##   ##########   ....##....   .##....##.   ...####...
      ..######..   ##......##   ##########   ....##....   ##......##   ....##....
    pixels that are on in each letter:      C 42  H 52  L 36  T 36  X 36  V 38
    start at each letter and run until stationary; wrong pixels at the end:
      thresholds 0         C  4  H 20  L 34  T 47  X 41  V 46
      balanced thresholds  C  0  H  0  L  0  T  0  X  0  V  0
    letters are mostly blank and share blank pixels, so with thresholds of 0 the blank
    pixels get pushed on; the balanced thresholds (the +1/-1 form) keep every letter stable.

[2] recall from noisy letters (25 of 100 pixels flipped), balanced thresholds
      noisy H      recalled  
      ##...##..#   ##......##
      ##..#.###.   ##......##
      .#......##   ##......##
      ##..#....#   ##......##
      ###.#.##.#   ##########
      #####..###   ##########
      .##....###   ##......##
      .#...#..##   ##......##
      .....#.###   ##......##
      ##......#.   ##......##
      energy (with the threshold term) after each sweep: [37.0, -1096.0, -1096.0]
      wrong pixels: start 25, end 0; energy never rose: True
      noisy X      recalled  
      #.......##   ##......##
      ..#..#.##.   .##....##.
      ..##..#..#   ..##..##..
      ...##.#..#   ...####...
      #...#...#.   ....##....
      .##.##....   ....##....
      #..####...   ...####...
      ###.#.#.##   ..##..##..
      .##....#.#   .##....##.
      ##..#.#.#.   ##......##
      energy (with the threshold term) after each sweep: [57.0, -958.0, -958.0]
      wrong pixels: start 25, end 0; energy never rose: True
      noisy V      recalled  
      .##...#.##   ##......##
      ##...#..##   ##......##
      #.......##   ##......##
      ###....#.#   .##....##.
      .#..#.####   .##....##.
      ..###.###.   ..##..##..
      .#.#..###.   ..##..##..
      #..##.#.#.   ...####...
      .#.###....   ...####...
      .....#..##   ....##....
      energy (with the threshold term) after each sweep: [-63.0, -830.0, -900.0, -900.0]
      wrong pixels: start 25, end 0; energy never rose: True
    share of letters recovered exactly (6 letters x 20 noisy copies each):
      10 pixels flipped   1.000
      20 pixels flipped   1.000
      30 pixels flipped   0.892
      40 pixels flipped   0.383

[3] signal and noise in the input of each neuron, N = 100, n = 10 random memories (20 sets)
    noise rms: measured 21.1, formula sqrt((n - 1) N / 2) = 21.2
    share of inputs with the wrong sign: measured 0.0106, Gaussian estimate P = 0.0092
    share of memories that are stable: measured 0.56, estimate exp(-N P) = 0.40, paper's simulation 0.6

[4] capacity, N = 100, start at every stored memory (10 sets of random memories per n)
        n   n/N    thresholds 0: exact  <5 wrong    balanced: exact  <5 wrong    exp(-N P), thresholds 0
        4  0.04                1.00     1.00               1.00     1.00         1.00
        6  0.06                0.93     0.97               1.00     1.00         0.92
        8  0.08                0.71     0.88               0.99     1.00         0.69
       10  0.10                0.52     0.69               0.99     1.00         0.40
       12  0.12                0.36     0.56               0.92     0.97         0.19
       14  0.14                0.16     0.26               0.80     0.92         0.08
       16  0.16                0.14     0.26               0.76     0.89         0.03
       18  0.18                0.03     0.09               0.53     0.80         0.01
       20  0.20                0.02     0.09               0.39     0.64         0.01
       22  0.22                0.01     0.04               0.31     0.61         0.00
       24  0.24                0.00     0.01               0.19     0.43         0.00
       26  0.26                0.00     0.01               0.14     0.33         0.00
       28  0.28                0.00     0.00               0.07     0.20         0.00
       30  0.30                0.00     0.00               0.05     0.17         0.00
    half of the memories recalled with fewer than 5 wrong bits at about:
      thresholds 0: n = 12.4 (0.12 N)   balanced: n = 23.2 (0.23 N)   ratio 1.87
    the paper: about 0.15 N for its 0/1 network, and about twice the storage with the +1/-1 thresholds

[5] N = 30, n = 5: start d bits away from a memory; share ending in the nearest memory (200 trials)
      d                         0     2     4     5     6     8    10    12
      thresholds 0           0.56  0.55  0.39  0.30  0.29  0.17  0.09  0.10
      balanced thresholds    0.96  0.92  0.80  0.72  0.73  0.52  0.30  0.19
    the paper: above 0.9 for d up to 5, falling to 0.2 at d = 12

[6] clipped connections (sign of T only), N = 100, thresholds 0 (20 sets each)
      ordinary, n = 9   exact 0.78   <5 wrong 0.87   mean wrong 4.2
      clipped,  n = 9   exact 0.19   <5 wrong 0.44   mean wrong 20.8
      ordinary, n = 12  exact 0.35   <5 wrong 0.48   mean wrong 19.8
    the paper: clipped with n = 9 makes about as many errors as ordinary with n = 12

[7] 40 random memories added one by one to 100 neurons, balanced thresholds
      ordinary          oldest ........................#............... newest   (1 of 40 recalled with < 5 wrong bits)
      bounded to -3..3  oldest .................................####### newest   (7 of 40 recalled with < 5 wrong bits)
    the paper: with bounded connections only the recent memories are retained
```
