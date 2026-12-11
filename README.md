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

---

Built on Deep-ML.
