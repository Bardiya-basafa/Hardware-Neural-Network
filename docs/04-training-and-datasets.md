# 4. Training: datasets, procedure and results

In [chapter 3](03-fixed-point-and-math.md) you did one training step by hand, and `play3.py` learned XOR. Now we ask bigger questions. What else can this hardware learn? How do we know when it is finished? And how do you teach it something of your own?

**After this chapter you can:**

- explain the five training problems and why each one is there;
- read a training log and say what is happening;
- choose a learning rate and a seed with an experiment, not by guessing;
- add your own dataset and train the real VHDL on it.

**You need from before:** sample, target, epoch and learning rate (chapter 1), the training step (chapter 3), and `play1.py`.

```
 dataset ──► many epochs ──► score ──► good enough? ──yes──► trained network
 (4.1)        (4.2)          (4.3)        │ no
                 ▲                        │
                 └────────────────────────┘
 settings: topology, learning rate, seed (4.4)
```

---

## 4.1 The five problems

A **dataset** is a list of samples. Each sample is an input `x` with its target `t`. All five are in `datasets_pkg.vhd`, and you choose one by name.

| Name | Topology | Parameters | Samples | Task | Why it is here |
|---|---|---|---|---|---|
| `XOR` | 2-4-1 | 12 w + 5 b | 4 | `x0 xor x1` | The smallest problem that needs a hidden layer |
| `PARITY3` | 3-8-8-1 | 96 w + 17 b | 8 | `x0 xor x1 xor x2` | Harder, with **two** hidden layers |
| `CIRCLE` | 2-8-8-1 | 88 w + 17 b | 64 | Inside or outside a circle? | A curved border, many samples |
| `BLOBS3` | 2-6-3 | 30 w + 9 b | 24 | Which of 3 groups? | **Three** possible answers |
| `SEG7` | 7-12-10 | 204 w + 22 b | 10 | Display pattern → digit | **Ten** possible answers |

All of them use ReLU in the hidden layers and sigmoid at the output. Targets are 0.0 or 1.0, stored as 0 or 16.

### XOR: why do we need a hidden layer at all?

Try to solve XOR with a single neuron. It says "1" when `w0·x0 + w1·x1 + b` is positive. Write down what we need for each sample:

```
(0,0) -> 0 :   b < 0                        (A)
(0,1) -> 1 :   w1 + b > 0                   (B)
(1,0) -> 1 :   w0 + b > 0                   (C)
(1,1) -> 0 :   w0 + w1 + b < 0              (D)
```

Add (B) and (C): `w0 + w1 + 2b > 0`. So `w0 + w1 + b > −b`. From (A), `−b` is positive. So `w0 + w1 + b` is positive, but (D) says it is negative. That is impossible!

The picture shows the same thing. One neuron can only draw **one straight line**, and no line separates the ones from the zeros:

```
 x1
  1 │  1           0
    │
    │        ?          <- no single straight line has both 1s on one side
    │                      and both 0s on the other
  0 │  0           1
    └────────────────── x0
       0           1
```

Hidden neurons draw several lines, and the output neuron combines them.

### PARITY3: count the ones

The target is 1 if the number of ones is odd.

```
x = 0 1 1   two ones    -> even -> t = 0
x = 1 1 1   three ones  -> odd  -> t = 1
```

| x | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 |
|---|---|---|---|---|---|---|---|---|
| t | 0 | 1 | 1 | 0 | 1 | 0 | 0 | 1 |

This is hard, because changing *any single* bit always changes the answer. It also tests backprop *between* two hidden layers, which XOR cannot do.

### CIRCLE: a curved border

The inputs are the points of an 8 × 8 grid, from −1.75 to 1.75 in steps of 0.5. The target is 1 if the point is inside the circle `x² + y² < 2`.

**Solve one point.** Sample 11 is column 3, row 1:

```
x = -28 + 8*3 =  -4   (-0.25)
y = -28 + 8*1 = -20   (-1.25)
x*x + y*y = 16 + 400 = 416          in Q.8, and 2.0 in Q.8 is 512
416 < 512  -> inside -> t = 1
```

All 64 targets (`#` = 1, 24 points; `.` = 0, 40 points):

```
 y= 1.75   . . . . . . . .
    1.25   . . . # # . . .
    0.75   . . # # # # . .
    0.25   . # # # # # # .
   -0.25   . # # # # # # .
   -0.75   . . # # # # . .
   -1.25   . . . # # . . .      <- sample 11 is the left # of this row
   -1.75   . . . . . . . .
          x=-1.75 ... 1.75
```

The calculation uses only integers. So the same function can fill the memory in the chip *and* feed the simulation.

### BLOBS3: more than two answers

There are three groups ("classes") of 8 points. Each point is a centre plus a small offset:

| Class | Centre | Target |
|---|---|---|
| A | (−0.5, −0.31) | (1, 0, 0) |
| B | (0.5, −0.31) | (0, 1, 0) |
| C | (0, 0.5) | (0, 0, 1) |

**Solve one point.** Sample 9 is class B (samples 8 to 15), offset number 1:

```
centre (8, -5) + offset (6, 2) = (14, -3)  = (0.875, -0.1875)      t = (0, 1, 0)
```

The target has one place per class, with a single 1. This is called **one-hot**. Why not use one output with the values 0, 1 and 2? Because that would say "C is further from A than B is". That is not true. The classes are only names.

To read the answer, take the position of the largest output. This is called **argmax**: `(0.2, 0.7, 0.4)` → position 1 → class B.

The groups almost touch each other. An early version had them further apart. The network learned it in 2 epochs, which was too easy to be a real test.

### SEG7: ten answers

The 7 inputs are the segments of a digital display. There are 10 outputs, one per digit.

```
 aaa      0: abcdef      5: a cd fg
f   b     1:  bc         6: a cdefg
 ggg      2: ab de g     7: abc
e   c     3: abcd  g     8: abcdefg
 ddd      4:  bc  fg     9: abcd fg
```

**Solve one sample.** Digit 1 lights the segments b and c:

```
        a  b  c  d  e  f  g                 0 1 2 3 4 5 6 7 8 9
x =    (0, 1, 1, 0, 0, 0, 0)          t =  (0,1,0,0,0,0,0,0,0,0)
```

Some digits differ in only one segment. For example, 8 without e is 9. So the network must look carefully.

---

## 4.2 The training procedure

One **epoch** has two passes:

```
          training pass (train = 1)               evaluation pass (train = 0)
 ┌──────────────────────────────────────┐ ┌──────────────────────────────────────┐
 │ s0: learn  s1: learn  s2: ..  s3: .. │ │ s0: ask  s1: ask  s2: ask  s3: ask   │─► score
 └──────────────────────────────────────┘ └──────────────────────────────────────┘
   the weights change after EVERY sample    the weights stay the same
```

1. **Training pass.** Each sample does one forward pass, one backprop and one update.
2. **Evaluation pass.** Each sample is only asked, not learned.
3. **Score.** How many are correct, and how big is the largest error?
4. **Stop**, or start the next epoch.

Because each sample changes the weights at once, this is SGD with **batch size 1**. (A *batch* is the number of samples per weight change.)

## 4.3 When is it good enough?

### Solved: the first epoch of XOR

After epoch 1, the four answers are 8, 7, 8, 7. Score them:

| x | y | t | y ≥ 8? | t ≥ 8? | Correct? | Error \|y − t\| |
|---|---|---|---|---|---|---|
| 0 0 | 8 | 0 | yes | no | ✗ | 8 |
| 0 1 | 7 | 16 | no | yes | ✗ | 9 |
| 1 0 | 8 | 16 | yes | yes | ✓ | 8 |
| 1 1 | 7 | 0 | no | no | ✓ | 7 |

So: 2 of 4 correct, the largest error is 9 (0.5625), and the sum is 32 (2.0). The log prints exactly that:

```
epoch 1: correct 2/4, max|y-t| = 5.625e-1, sum|y-t| = 2.0
```

### Why two conditions?

After epoch 8, the answers are 7, 8, 9, 5. Now **all four are correct**. But 7 is almost 8. The network is right only by a hair. So correct answers are not enough. The errors must be small too.

After epoch 22, the answers are 4, 15, 15, 1. All correct, and the largest error is 4 (0.25). Now we stop.

**The rule:**

```
a sample is correct:    1 output:         (y >= 0.5) = (t >= 0.5)
                        several outputs:  argmax(y) = argmax(t)     (first one wins on a tie)

converged:              correct samples >= ds_goal   (all of them)
                  and   largest error   <= ds_err_tol  (0.25 for XOR, 0.5 for the others)
```

**Converged** means "the training has reached its goal". If `ds_max_epochs` passes first, the run has failed.

This rule exists only once in VHDL, in `datasets_pkg` (`is_correct`, `max_abs_err`). The test bench and the hardware `nn_autotrain` both call it. So they must stop in the same epoch, and `tb_nn_autotrain` checks that they do.

### The learning curve

Here is the sum of all errors after each epoch of XOR. These are real values, and 16 means 1.0:

```
epoch  sum
  1    32  ################################
  4    30  ##############################
  8    27  ###########################
 10    25  #########################
 12    22  ######################
 14    18  ##################
 15    20  ####################          <- it can also get worse for a moment
 16    15  ###############
 17    12  ############
 20     8  ########
 22     7  #######                       <- converged
```

Two things are typical:

- **It starts slowly.** For three epochs almost nothing happens. The changes are there, but they are still smaller than one step of Q4.4.
- **It is not smooth.** Fixing one sample can hurt another one.

---

## 4.4 Hyper-parameters: the settings you choose

The network learns its weights. But *you* choose the topology, the learning rate and the starting point. These are called **hyper-parameters**.

| Name | Learning rate | Initial weights | Max epochs | Tolerance |
|---|---|---|---|---|
| XOR | 1/2 | Hand-picked | 3000 | 0.25 |
| PARITY3 | 1/8 | `init_weights(·, 11)` | 500 | 0.5 |
| CIRCLE | 1/8 | `init_weights(·, 7)` | 500 | 0.5 |
| BLOBS3 | 1/4 | `init_weights(·, 3)` | 500 | 0.5 |
| SEG7 | 1/8 | `init_weights(·, 7)` | 500 | 0.5 |

The second argument of `init_weights` is the **seed**, the start value of the random generator.

### The learning rate

**Simple example.** We are at the wrong place on a line. The goal is 0, we are at 8, and each step is `rate × distance × 2`:

```
rate 1/4:   8 -> 4 -> 2 -> 1 -> ...        gets there, step by step
rate 1/2:   8 -> 0                         perfect here (rare in real life)
rate 1:     8 -> -8 -> 8 -> -8 ...         jumps over the goal forever
```

Too small is slow. Too large never arrives. Now the real measurement on XOR:

| `LR_SHIFT` | Rate | Epochs |
|---|---|---|
| 0 | 1 | Not converged in 3000 |
| **1** | **1/2** | **22** |
| 2 | 1/4 | 46 |
| 3 | 1/8 | 101 |
| 4 | 1/16 | 197 |
| 5 | 1/32 | 388 |

Halving the rate roughly doubles the time. But the best rate depends on the problem. For PARITY3 and SEG7, the rate 1/2 that is best here failed for all 8 seeds (tried for 200 epochs).

### Is it only luck?

A setting that works for *one* seed may be lucky. So we try several. This is called a **sweep**. I ran all of these with seeds 1, 2, 3, 5, 7, 11, 13 and 17:

| Configuration | Converged | Epochs |
|---|---|---|
| PARITY3, 3-8-8-1, rate 1/8 | 8 of 8 | 20 – 113 |
| SEG7, 7-12-10, rate 1/8 | 8 of 8 | 29 – 89 |
| BLOBS3, 2-6-3, rate 1/4 | 8 of 8 | 44 – 55 |
| CIRCLE, 2-8-8-1, rate 1/8 | 8 of 8 | 25 – 95 |
| PARITY3, **3-6-6-1**, rate 1/4 | **4 of 8** | 21 – 56 |

The last line is a rejected configuration. It is smaller and sometimes fast, but half of the seeds never get there. A likely reason is dead ReLUs: in a small network, there are few other neurons to take over. A design that works half of the time is not a good design.

### The fast tool

These sweeps use `tools/nn_model.py`. It is the general version of your `play3.py`: any topology, all datasets, and the same integers as the hardware.

```sh
python3 tools/nn_model.py --all                              # all five, default settings
python3 tools/nn_model.py PARITY3 --layers 3,6,6,1 --lr 2 --seeds 1,2,3,5
```

The first command prints 22, 20, 32, 46 and 29 epochs. The VHDL needs exactly the same numbers.

---

## 4.5 Results

Everything below was measured with GHDL. Every weight was compared with the reference model after every training step.

| Dataset | Epochs | Training steps | Clocks / step | Clocks / inference | Whole run in `nn_autotrain` | At 100 MHz |
|---|---|---|---|---|---|---|
| XOR | 22 | 88 | 37 | 11 | 4 599 clocks | 46 µs |
| PARITY3 | 20 | 160 | 228 | 26 | 41 301 clocks | 0.41 ms |
| CIRCLE | 32 | 2 048 | 219 | 25 | 507 937 clocks | 5.1 ms |
| BLOBS3 | 46 | 1 104 | 79 | 13 | 106 031 clocks | 1.1 ms |
| SEG7 | 29 | 290 | 392 | 24 | 121 830 clocks | 1.2 ms |

**Check one line.** SEG7, with the formula from [chapter 1](01-architecture.md#18-nn_autotrain--the-fpga-trains-itself):

```
one epoch = 10*(392 + 2) + 10*(24 + 2) + 1 = 3940 + 260 + 1 = 4201
29 epochs = 29 * 4201 + 1 = 121830  ✓
```

The last column assumes a 100 MHz clock. Nobody has checked that the design reaches this speed, because no Vivado timing run was possible.

XOR after training (`make train DS=XOR`):

```
x = 0.0 0.0  ->  y = 0.25     (target 0.0)
x = 0.0 1.0  ->  y = 0.9375   (target 1.0)
x = 1.0 0.0  ->  y = 0.9375   (target 1.0)
x = 1.0 1.0  ->  y = 0.0625   (target 0.0)
```

### Watching it learn

- `tb_nn_trainer` prints a line after epoch 1, after every 50th epoch, and at the end.
- In the waveform, look at `epoch`, `n_correct`, `max_err` and `sum_abs_err`. They change once per epoch. `u_dut/wm` shows the weights moving.
- `make train DS=CIRCLE CHECK=false` skips the comparison with the reference model. It saves little time, because simulating the hardware is the slow part. Use it only when you *want* the arithmetic to differ.

---

## 4.6 Full worked example: add your own dataset

We add **MAJ3**, the *majority vote*. Three people vote 0 or 1, and the answer is what most of them said.

```
votes 0 0 1  -> one vote   -> 0
votes 1 0 1  -> two votes  -> 1
```

### Step 1: find good settings in Python

Never start in VHDL. Python is much faster for trying things. Save this as `build/play4.py` and run it **from the project root**:

```python
# play4.py - train a new dataset: learning curve and seed sweep
import sys
sys.path.insert(0, "tools")                              # the general model
from nn_model import init_weights, init_biases, train_step, forward, correct

LAYERS = [3, 4, 1]
X = [[16 * ((s >> 2) & 1), 16 * ((s >> 1) & 1), 16 * (s & 1)] for s in range(8)]
T = [[16 if sum(x) >= 32 else 0] for x in X]             # at least two ones

def train(seed, lr_shift, max_epochs=500, show=False):
    w, b = init_weights(LAYERS, seed), init_biases(LAYERS)
    for epoch in range(1, max_epochs + 1):
        for x, t in zip(X, T):                           # training pass
            train_step(LAYERS, w, b, x, t, lr_shift)
        ys = [forward(LAYERS, w, b, x)[-1:] for x in X]  # evaluation pass
        n_ok = sum(correct(y, t) for y, t in zip(ys, T))
        errors = [abs(y[0] - t[0]) for y, t in zip(ys, T)]
        if show:
            print("epoch %2d  correct %d/8  max %2d  sum %2d  %s"
                  % (epoch, n_ok, max(errors), sum(errors), "#" * (sum(errors) // 2)))
        if n_ok == len(X) and max(errors) <= 8:
            return epoch
    return None

if __name__ == "__main__":
    train(seed=5, lr_shift=2, show=True)
    for lr in (0, 1, 2, 3):
        print("lr 1/%d:" % 2 ** lr, [train(seed, lr) for seed in (1, 2, 3, 5, 7, 11, 13, 17)])
```

It prints:

```
epoch  1  correct 4/8  max 10  sum 56  ############################
epoch  2  correct 4/8  max 11  sum 53  ##########################
epoch  3  correct 5/8  max 10  sum 49  ########################
epoch  4  correct 5/8  max 10  sum 47  #######################
epoch  5  correct 5/8  max 10  sum 43  #####################
epoch  6  correct 5/8  max 10  sum 40  ####################
epoch  7  correct 5/8  max  9  sum 37  ##################
epoch  8  correct 5/8  max  8  sum 34  #################
epoch  9  correct 7/8  max  8  sum 32  ################
epoch 10  correct 8/8  max  7  sum 28  ##############
lr 1/1: [14, None, None, 9, None, None, None, None]
lr 1/2: [13, 12, 11, 10, 12, 9, 10, 11]
lr 1/4: [13, 16, 12, 10, 16, 10, 13, 13]
lr 1/8: [22, 22, 19, 16, 26, 14, 20, 20]
```

Each number in the last lines is the epoch count for one seed. `None` means "did not converge". Rate 1 fails for 6 of 8 seeds. The rates 1/2, 1/4 and 1/8 always work. I take **1/4 with seed 5**, which leaves some distance to the rate that is too large.

Look at epochs 8 and 9. The largest error is already 8, which is allowed. But some samples are still wrong, so the training goes on. Only epoch 10 passes both conditions.

### Step 2: add it to `datasets_pkg.vhd`

Every `ds_*` function has a list of names. Add one branch to each:

```vhdl
-- ds_layers
elsif name = "MAJ3"    then return (3, 4, 1);
-- ds_samples
elsif name = "MAJ3"    then return 8;
-- ds_w_init
elsif name = "MAJ3"    then return init_weights(ds_layers(name), 5);
-- ds_lr_shift
elsif name = "MAJ3"    then return 2;
-- ds_max_epochs
elsif name = "MAJ3"    then return 500;
```

The inputs are the same binary counting as in PARITY3, so in `ds_x` we only extend the condition:

```vhdl
if name = "XOR" or name = "PARITY3" or name = "MAJ3" then       -- binary counting
```

The targets are new. This goes into `ds_t`:

```vhdl
elsif name = "MAJ3" then                       -- 1 when at least two bits are 1
  p := 0;
  for b in 0 to 2 loop p := p + (s / 2 ** b) mod 2; end loop;
  if p >= 2 then
    r(s) := to_signed(ONE, DATA_WIDTH);
  end if;
```

`(s / 2**b) mod 2` is bit `b` of the sample number `s`. For `s = 5` (101) the bits are 1, 0, 1, so `p = 2` and the target is 1. ✓

`ds_b_init`, `ds_goal` and `ds_err_tol` have default values, so they need no change. If you forget one of the other functions, the simulation stops with `unknown dataset "MAJ3"`. If you forget `ds_x` or `ds_t`, there is **no error**. All values stay 0, and the network happily learns nonsense. So check these two carefully.

### Step 3: add the name to the lists

| File | Change |
|---|---|
| `Makefile` | Add `MAJ3` to `DATASETS` |
| `sim/regress.do` | Add `MAJ3` to the default `DATASETS` list (for ModelSim) |
| `tools/nn_model.py` | Add it to `DEFAULTS` and to `dataset()` |

### Step 4: train the real hardware

```sh
make train DS=MAJ3      # with a check of every weight after every step
make auto  DS=MAJ3      # the FPGA trains itself
```

I made these changes in a scratch copy of the project, and this is the result:

```
latency of one inference: 12 clocks
latency of one training step: 42 clocks
converged after 10 epochs (80 training steps): correct 8/8, max|y-t| = 4.375e-1
tb_nn_trainer(MAJ3): PASS (every weight update matched the reference model)
nn_autotrain: finished after 10 epochs, 4651 clocks, converged = '1', correct 8/8
tb_nn_autotrain(MAJ3): PASS (same epoch, weights and answers as the reference model)
```

Python said 10 epochs, and the hardware needs 10 epochs. MAJ3 is not part of the project itself. Adding it is a good exercise for you.

### Step 5: build it into the FPGA

`nn_train_top` with the generic `DATASET => "MAJ3"`. That is all.

**Limits to respect:**

- inputs must be multiples of 1/16 between −8 and 7.9375;
- targets should be 0 or 1 for sigmoid outputs;
- at most 256 inputs per neuron, and at most 256 neurons above a hidden neuron.

---

## 4.7 Common mistakes

| Mistake | What happens | Correct |
|---|---|---|
| Learning rate too large | The error jumps around and never settles | Make `LR_SHIFT` bigger |
| Testing only one seed | The setting may be pure luck | Try at least 5 seeds |
| Scoring during the training pass | You mix answers of different networks | Use a separate evaluation pass |
| Coding classes as 0, 1, 2 in one output | You claim a distance that does not exist | One-hot targets |
| Stopping as soon as all are correct | Answers may be right only by a hair | Also limit the largest error |
| Forgetting a new dataset in `ds_x` or `ds_t` | All zeros, and no error message | Print or check the samples |
| Stopping because one epoch got worse | This is normal with SGD | Look at the trend over many epochs |

## 4.8 Summary

| Remember this | Detail |
|---|---|
| One neuron | One straight line. XOR needs a hidden layer. |
| One-hot | One output per class. Read it with argmax. |
| Epoch | Training pass, then evaluation pass |
| Converged | All correct **and** the largest error is small |
| Learning rate | Half the rate, about twice the epochs. Too large never works. |
| Sweep | Try several seeds before you trust a setting |
| Order of work | Python first, then VHDL |

## 4.9 Exercises

1. What are the one-hot targets for the digit 7 in SEG7?
2. Is CIRCLE sample 10 inside or outside? Calculate it.
3. The outputs of BLOBS3 are `(5, 9, 9)`, and the target is class C. Is the sample correct?
4. After an epoch of XOR, the answers are 5, 13, 14, 1 (targets 0, 16, 16, 0). Give the number correct, the largest error and the sum. Is training finished?
5. How many clocks does `nn_autotrain` need for MAJ3 with 10 epochs? Use 42 and 12 clocks.
6. Change `play4.py` so that it learns "exactly one vote is 1". Is seed 5 with rate 1/4 still good?

**Solutions**

1. `(0,0,0,0,0,0,0,1,0,0)`. The 1 is at position 7, counting from 0.
2. Column 2, row 1: x = −28 + 16 = −12, y = −28 + 8 = −20. 144 + 400 = 544. That is not below 512, so it is **outside**, t = 0.
3. **No.** Two outputs share the maximum, and the first one wins: position 1, class B.
4. All 4 correct. The errors are 5, 3, 2, 1, so the largest is **5** and the sum is **11**. **Not finished**, because XOR allows at most 4. This is the real state after epoch 19.
5. 10 · (8·44 + 8·14 + 1) + 1 = 10 · 465 + 1 = **4651**, as measured above.
6. Change the target to `[16 if sum(x) == 16 else 0]`. **No!** With seed 5 it stays at 7 of 8 correct for all 500 epochs. With rate 1/4, only seeds 2, 7, 11 and 17 converge (17, 30, 53 and 47 epochs). This task is harder than MAJ3: the answer must go up at one vote and *down again* at two. 4 hidden neurons are often too few: with `LAYERS = [3, 8, 1]`, 7 of the 8 seeds converge (seed 5 still fails). Settings that are good for one problem are not automatically good for another one.

**Next:** [chapter 5](05-verification-and-simulation.md). The hardware learned. But does that prove it is *correct*? The answer may surprise you.
