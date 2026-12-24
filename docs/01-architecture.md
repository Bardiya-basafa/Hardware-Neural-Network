# 1. Architecture and module reference

Welcome! In this chapter you meet every hardware block of the project, from one tiny multiplier up to a chip that trains itself.

We go from small to big. Each block is first solved by hand with small numbers. Then you see the real VHDL, and then the general rule.

## 1.0 Course outline

These documents are a small course. Read them in this order:

| Chapter | Question it answers | After it you can … |
|---|---|---|
| **1. Architecture** (this file) | *What* are the blocks? | Compute the output of the network by hand, and name the module that does each step |
| [2. Execution flow](02-execution-flow.md) | *When* does each thing happen? | Say what the hardware does in every clock of one training step |
| [3. Fixed point and math](03-fixed-point-and-math.md) | *Why* does it learn? | Derive the training formulas and compute a weight update by hand, bit for bit |
| [4. Training and datasets](04-training-and-datasets.md) | *What* can it learn? | Read a training log, choose good settings, and add your own dataset |
| [5. Verification](05-verification-and-simulation.md) | *Is it correct?* | Run the tests, inject a bug, and find it |
| [6. Extending](06-extending.md) | *How do I change it?* | Add an activation function, estimate bigger networks, connect a board |
| [7. ModelSim](07-modelsim-tutorial.md) | *How do I watch it?* | Run and read everything in ModelSim |

**What you need first:** binary numbers, basic VHDL (entity, port, signal, clocked process), and a little Python. You do *not* need to know neural networks.

**The running project.** Chapters 1 to 3 use the same small network and the same input, and the later chapters come back to it:

- the network is **2-4-1**: 2 inputs, 4 hidden neurons, 1 output;
- the task is **XOR**: answer 1 when exactly one input is 1;
- the main example is the input `x = (1, 1)`, whose correct answer is `0`.

You will also write a small Python copy of the hardware. It grows from chapter to chapter:

```
chapter 1: play1.py   the forward pass     (inputs -> answer)
chapter 2: play2.py   + a clock counter    (how long it takes)
chapter 3: play3.py   + training           (the network learns XOR)
chapter 4: play4.py   a new dataset        (learning curve, seeds)
chapter 5: play5.py   a bug on purpose     (can you see it?)
chapter 6: play6.py   momentum             (learn in fewer epochs)
```

---

## 1.1 The big picture

### What it is

This project is a **neural network** in VHDL. A neural network is a function with many adjustable numbers inside. The adjustable numbers are called **parameters**: the *weights* and the *biases*.

The hardware can do two things:

1. **Inference** (also called the *forward pass*): take an input, compute an answer.
2. **Training**: compare the answer with the correct one, then change the parameters a little, so that the next answer is better.

```
             ┌──────────────────────────────┐
 x = (1,1) ─►│  neural network              │─► y = 0.5625   (the answer)
             │  12 weights + 5 biases       │        │
             └──────────────▲───────────────┘        ▼
                            │                  compare with t = 0  (the target)
                            └── small changes ◄── error = 0.5625
```

- `x` is the input.
- `y` is the network's output.
- `t` is the **target**, which means the correct answer.

These are real numbers from this project. The untrained network answers 0.5625 for `(1, 1)`, but the target is 0. After one training step it answers 0.3125. That is closer.

### The three designs

The repository contains three complete designs, made from the same small blocks:

| Design | Top entity | Where are the weights? | Who feeds the samples? | Use it for |
|---|---|---|---|---|
| Fixed inference network | `nn_top` | Constants in `weights_pkg` | The outside world (`x_in`) | The simplest example. It can answer, but not learn. |
| Trainable network | `nn_trainer` | Registers | The outside world (`x_in`, `t_in`, `train`) | One training step per `start` pulse |
| Self-training system | `nn_autotrain`, wrapped by `nn_train_top` | Registers inside `nn_trainer` | Its own memory | Pulse `go`, and the FPGA learns a whole dataset alone |

Compare it to a student:

- `nn_top` knows the answers by heart;
- `nn_trainer` is a student who learns one exercise at a time, when a teacher hands it over;
- `nn_autotrain` is a student with their own exercise book.

---

## 1.2 Two ideas you need first

### Idea 1: fractions stored as integers (Q4.4)

**Simple example.** We want to store 0.5 in hardware, but hardware registers hold only bits. So we agree on a trick: *store the number times 16*.

```
0.5    x 16 =  8    -> store the integer  8
1.0    x 16 = 16    -> store the integer 16
0.375  x 16 =  6    -> store the integer  6
-0.25  x 16 = -4    -> store the integer -4
```

To read a number back, divide by 16: `8 / 16 = 0.5`.

**The rule.** This is called **fixed point**. The format here is **Q4.4**: 4 bits for the whole part (with the sign) and 4 bits for the fraction, so 8 bits in total.

```
 bit      7    6   5   4  |  3    2    1     0
 worth   -8    4   2   1  | 1/2  1/4  1/8  1/16
          0    0   0   1  |  0    0    0     0     = 16 = 1.0
          0    0   0   0  |  0    1    1     0     =  6 = 0.375
```

The range is −8.0 to 7.9375, in steps of 1/16. In this chapter I write numbers as `integer (real value)`, for example `6 (0.375)`.

**One thing to watch.** When you multiply two such numbers, you multiply by 16 twice:

```
1.0 x 0.5:    16 x 8 = 128      but 0.5 should be stored as 8
              128 / 16 = 8      so divide by 16 once afterwards
```

The product has 8 fraction bits (we write **Q.8**), and dividing by 16 brings it back to Q4.4. Chapter 3 covers this in detail. For now, this is enough.

### Idea 2: one neuron

**Simple example.** A neuron is a small calculator. Take the first hidden neuron of our network, with the input `(1, 1)`. First in real numbers:

```
input 0 x weight 0 = 1.0 x 0.5    = 0.5
input 1 x weight 1 = 1.0 x 0.375  = 0.375
                             sum  = 0.875
add the bias                      + 0.125
                                  = 1.0
negative? no, so keep it      y   = 1.0
```

Now the same with the integers that the hardware uses:

```
16 x 8                 = 128
16 x 6                 =  96
sum                    = 224
bias 2, moved to Q.8:    2 x 16 = 32
224 + 32               = 256
back to Q4.4:            (256 + 8) / 16 = 16.5, drop the fraction -> 16
negative? no           y = 16   (1.0)
```

The `+ 8` is half of 16. It makes the division *round* and not just cut (chapter 3 explains it).

```
 x0 = 16 ──►( x 8 )──128─┐
                         ├─►( + )──224─►( + bias 32 )──256─►( /16, round )──16─►( ReLU )──► y = 16
 x1 = 16 ──►( x 6 )───96─┘
```

**The rule.**

```
z = x0*w0 + x1*w1 + ... + bias           weighted sum: the "pre-activation"
y = f(z)                                 f is the "activation function"
```

Now the names:

| Name | Meaning |
|---|---|
| **weight** `w` | How strongly one input counts. Negative means "counts against". |
| **bias** `b` | A fixed number added to the sum. It moves the neuron's starting point. |
| **pre-activation** `z` | The sum, before the last step |
| **activation function** `f` | A simple curve applied to `z`. Without it, many layers would collapse into one plain weighted sum, and XOR would be impossible. |
| **MAC** | *Multiply-accumulate*: `acc = acc + a*b`. This is the main job of a neuron. |

The project has two activation functions:

```
ReLU: max(0, z)                          Sigmoid: 1 / (1 + e^-z)

 y │        /                             1 │           ______
   │       /                                │         /
   │      /                             0.5 │........*
   │     /                                  │      /
 0 │────/                                 0 │_____/
   └────┴──────► z                          └────────┴────────► z
        0                                            0
hidden layers: cheap                     output layer: always 0..1
```

**A slightly harder example.** Second hidden neuron, same input. Its weights are `−7 (−0.4375)` and `9 (0.5625)`, and its bias is `1 (0.0625)`:

```
16 x (-7) + 16 x 9 = -112 + 144 = 32
+ bias 1 x 16      = 48
(48 + 8) / 16      = 3.5, drop the fraction -> 3
ReLU(3)            = 3   (0.1875)
```

**Your turn.** Third hidden neuron: weights `10` and `−6`, bias `1`, input `(16, 16)`. What is `y`? (Answer: 160 − 96 = 64, plus 16 = 80, plus 8 = 88, 88/16 = 5.5, so **5**.)

---

## 1.3 From one neuron to the whole system

### Layers and levels

Put several neurons side by side and give all of them the same inputs. That is a **layer**. Put layers one after the other, and you have a **network**.

Here is our 2-4-1 network with the real numbers for `x = (1, 1)`:

```
 level 0            level 1 (hidden)               level 2 (output)
                    ┌─ h0 = 16  (1.0)    ──┐
 x0 = 16 (1.0) ──┬──┼─ h1 =  3  (0.1875) ──┤
                 │  │                      ├──► y = 9  (0.5625)
 x1 = 16 (1.0) ──┴──┼─ h2 =  5  (0.3125) ──┤
                    └─ h3 = 13  (0.8125) ──┘
        └── layer 0 ──┘         └── layer 1 ──┘
          4 neurons, ReLU         1 neuron, sigmoid
```

Keep these two words apart. The code uses both:

- a **level** is a row of *values* (level 0 = inputs, last level = outputs);
- a **layer** is the *neurons and weights* that turn one level into the next.

So a network with 3 levels has 2 layers. The list of level sizes, `(2, 4, 1)`, is called the **topology**.

### Module hierarchy

Each VHDL file does one job, and bigger blocks contain smaller ones:

```mermaid
graph TD
  subgraph packages["Packages (compiled first)"]
    P1["nn_pkg<br/>types, fixed point, topology helpers"]
    P2["datasets_pkg<br/>XOR, PARITY3, CIRCLE, BLOBS3, SEG7"]
    P3["weights_pkg<br/>fixed XOR weights for nn_top"]
  end

  NTT["nn_train_top<br/>(synthesis top, generic DATASET)"] --> NAT["nn_autotrain<br/>sample ROM + epoch sequencer"]
  NAT --> NT["nn_trainer<br/>forward + backprop + SGD"]
  NT -->|"one per layer (2 for 2-4-1)"| L["layer"]
  NT --> AD["activation_deriv x2<br/>(hidden, output)"]
  NTOP["nn_top<br/>(fixed weights)"] --> L
  L -->|"one per neuron (4, then 1)"| N["neuron"]
  N --> M["mac_unit"]
  N --> AR["activation_relu"]
  N --> AS["activation_sigmoid<br/>(256-entry table)"]
```

Read an arrow as "contains". A **package** is a file of shared types, constants and functions, like a Python module that others import.

### Source files

| File | Kind | Content |
|---|---|---|
| `nn_pkg.vhd` | package | Number formats, rounding, topology helpers, initial weights |
| `datasets_pkg.vhd` | package | The five training problems and the success rule |
| `weights_pkg.vhd` | package | Hand-made weights for `nn_top` |
| `mac_unit.vhd` | RTL | `acc = acc + a*b` |
| `activation_relu.vhd` | RTL | `max(0, x)` |
| `activation_sigmoid.vhd` | RTL | Sigmoid as a table |
| `activation_deriv.vhd` | RTL | Slope of the activation, needed for training |
| `neuron.vhd` | RTL | One neuron |
| `layer.vhd` | RTL | Many neurons in parallel |
| `nn_top.vhd` | RTL | 2-layer network with constant weights |
| `nn_trainer.vhd` | RTL | Trainable network of any depth |
| `nn_autotrain.vhd` | RTL | Self-training wrapper |
| `nn_train_top.vhd` | RTL | Top level for the FPGA |

**RTL** (*register-transfer level*) means VHDL that describes real hardware. The test benches in `tb/` are not hardware. They only test it, and [chapter 5](05-verification-and-simulation.md) describes them.

---

## 1.4 Packages

### `nn_pkg`: numbers

```vhdl
constant DATA_WIDTH : positive := 8;
constant FRAC_BITS  : natural  := 4;
constant ACC_GUARD  : natural  := 8;
constant ACC_WIDTH  : positive := 2 * DATA_WIDTH + ACC_GUARD;   -- 24

subtype data_t is signed(DATA_WIDTH - 1 downto 0);
subtype acc_t  is signed(ACC_WIDTH - 1 downto 0);
type data_array_t is array (natural range <>) of data_t;
```

- `signed` is a two's-complement number, so it can be negative.
- `data_t` is our Q4.4 number. `data_array_t` is a list of them, with any length.
- `acc_t` is wide on purpose. One 8-bit × 8-bit product needs 16 bits, and adding many products needs more.

**How many products fit?** Solve it with numbers. The biggest product is `(−128) × (−128) = 16384`. A 24-bit signed number goes up to 8 388 607, and `256 × 16384 = 4 194 304` is below that. So 256 products always fit. With only 16 bits (maximum 32 767), two such products (32 768) would already overflow.

The four formats of the project:

| Type | Bits | Format | Integer for 1.0 | Holds |
|---|---|---|---|---|
| `data_t` | 8 | Q4.4 | 16 | Inputs, outputs, targets, and the weights used in the forward pass |
| `acc_t` | 24 | Q16.8 | 256 | The running sum of a neuron |
| `master_t` | 16 | Q4.12 | 4096 | The precise "master" copy of each weight, used for training |
| `delta_t` | 16 | Q8.8 | 256 | Errors ("deltas") and slopes, used for training |

Why does each weight have a precise copy *and* a rough one? Training makes tiny changes, and the rough format would lose them. Chapter 3 shows it with numbers.

The helper functions:

| Function | Meaning | Example |
|---|---|---|
| `round_shift(x, n)` | `x / 2^n`, rounded | `round_shift(24, 4)` = 24/16 = 1.5 → 2 |
| `saturate(x, width)` | Clamp to the largest or smallest value that fits | 160 in 8 bits → 127 |
| `output_stage(acc, bias)` | Add the bias, round, saturate: gives `z` | acc 224, bias 2 → 16 |
| `to_data(w)` | Master weight (Q4.12) → forward weight (Q4.4) | 2048 (0.5) → 8 (0.5) |
| `q(r)` | Real constant → Q4.4 | `q(0.5)` = 8 |
| `qm(r)` | Real constant → Q4.12 | `qm(0.5)` = 2048 |

`q` and `qm` use the type `real`, so they are for constants only. They run while the design is built, not inside the chip.

### `nn_pkg`: the topology and the flat arrays

All weights of the whole network sit in **one long list**. Why? A VHDL array type cannot easily hold matrices of different sizes, but every layer may have a different size. One flat list plus a table of starting points solves this.

**Simple example: 2-4-1.** Layer 0 has 4 neurons × 2 inputs = 8 weights. Layer 1 has 1 neuron × 4 inputs = 4 weights.

```
index   0  1 | 2  3 | 4  5 | 6  7 || 8  9  10  11
        n0   | n1   | n2   | n3   || n0
        ───────── layer 0 ────────  ── layer 1 ──
        w_base(0) = 0               w_base(1) = 8
```

Question: where is the weight of layer 0, neuron 2, input 1?

```
start of layer 0                    0
skip neurons 0 and 1 (2 each)     + 2 * 2 = 4
input 1                           + 1
                                  = 5
```

**The rule.** For layer `l`, neuron `k`, input `j`, where `N_in` is the number of inputs of that layer:

```
index = w_base(l) + k * N_in + j
```

In Python this is the usual way to put a matrix in a list: `flat[k * n_cols + j]`.

**Harder example: 2-8-8-1.** The helper functions return:

| Function | 2-4-1 | 2-8-8-1 | Meaning |
|---|---|---|---|
| `n_layers(s)` | 2 | 3 | Number of layers |
| `n_weights(s)` | 8 + 4 = 12 | 16 + 64 + 8 = 88 | Number of weights |
| `n_neurons(s)` | 4 + 1 = 5 | 8 + 8 + 1 = 17 | Number of biases |
| `n_values(s)` | 2 + 4 + 1 = 7 | 2 + 8 + 8 + 1 = 19 | Inputs plus all neuron outputs |
| `w_base(s)` | (0, 8) | (0, 16, 80) | First weight of each layer |
| `b_base(s)` | (0, 4) | (0, 8, 16) | First bias of each layer |
| `a_base(s)` | (0, 2, 6) | (0, 2, 10, 18) | First value of each level |
| `max_size(s)` | 4 | 8 | Largest level |

**Your turn.** In 2-8-8-1, where is the weight of layer 1, neuron 3, input 5? (Answer: 16 + 3·8 + 5 = **45**.)

### `nn_pkg`: initial parameters

Training must start somewhere. If all weights started equal, all hidden neurons would compute the same thing and learn the same thing forever. So we need *different* values that look random:

```vhdl
x   := (75 * x + 74) mod 65537;                                       -- next pseudo-random number
mag := 2 ** (MASTER_FRAC - 3) + (x mod 32) * 2 ** (MASTER_FRAC - 6);  -- 512 + (x mod 32) * 64
if (x / 32) mod 2 = 1 then r(n) := to_signed(-mag, MASTER_WIDTH);
else                       r(n) := to_signed( mag, MASTER_WIDTH); end if;
```

The first line is an **LCG** (*linear congruential generator*), a very small random-number formula. One step with seed `x = 7`:

```
x   = (75*7 + 74) mod 65537 = 599
mag = 512 + (599 mod 32) * 64 = 512 + 23*64 = 1984      -> 1984/4096 = 0.484
599 / 32 = 18, which is even                            -> positive
first weight = +0.484
```

- The size is always between 0.125 and 0.61. The lower limit matters: a weight that rounds to 0 in Q4.4 would be a missing wire.
- The same seed always gives the same weights, so every run can be repeated.

`init_biases` gives hidden neurons 0.0625 and output neurons 0. The small positive value helps a ReLU neuron to start "awake". A ReLU neuron with `z ≤ 0` for every input always outputs 0 and cannot learn (a *dead ReLU*).

XOR is the exception. It uses hand-picked weights and biases from `datasets_pkg`. Those are the numbers in our example.

### `datasets_pkg`: training problems

A training problem is chosen by a name, such as `"XOR"`:

| Function | Returns | For `"XOR"` |
|---|---|---|
| `ds_layers(name)` | Topology | (2, 4, 1) |
| `ds_inputs`, `ds_outputs`, `ds_samples` | Sizes | 2, 1, 4 |
| `ds_x(name)`, `ds_t(name)` | All inputs and all targets, as flat lists | 8 inputs, 4 targets |
| `ds_w_init`, `ds_b_init` | Initial parameters (Q4.12) | 12 weights, 5 biases |
| `ds_lr_shift` | Learning rate, as a shift | 1 (rate = 1/2) |
| `ds_max_epochs`, `ds_goal`, `ds_err_tol` | When to stop | 3000, 4, 4 |
| `is_correct`, `max_abs_err`, `argmax` | The success rule | |

A **sample** is one input with its target. An **epoch** is one trip through all samples. The **learning rate** is the size of the training steps.

Everything here uses integers only. So the same code can build the memory in the chip *and* the test inputs in simulation, and the two can never disagree. [Chapter 4](04-training-and-datasets.md) describes the datasets.

### `weights_pkg`: fixed weights for `nn_top`

This package holds a 2-2-1 network that computes XOR exactly. We solve it in section 1.6.

---

## 1.5 Building blocks

### `mac_unit`: multiply and add

**Simple example.** Our first neuron, two clocks of work:

```
clock     a    b    a*b    acc before   acc after
clear     -    -     -         ?            0
1        16    8    128        0          128
2        16    6     96      128          224
```

**The code:**

```vhdl
process (clk)
begin
  if rising_edge(clk) then
    if rst = '1' or clear = '1' then
      acc_r <= (others => '0');
    elsif en = '1' then
      acc_r <= acc_r + resize(a * b, ACC_WIDTH);
    end if;
  end if;
end process;

acc <= acc_r;
```

In Python: `acc = 0`, then `for a, b in pairs: acc += a * b`. The hardware does one loop turn per clock.

- `clear` starts a new sum. Without it, the new neuron result would include the old one.
- `en` means "this clock has valid data". Without it, old values on the inputs would be added again and again.
- `resize` widens the 16-bit product to 24 bits before the addition.

An FPGA has special multiply-add blocks called **DSP slices**. One `mac_unit` is written to fit into one.

### `activation_relu`

```vhdl
y_out <= (others => '0') when x_in(x_in'high) = '1' else x_in;
```

`x_in'high` is the index of the top bit, which is the sign bit. If it is 1, the number is negative and the output is 0. Example: `3 → 3`, `−5 → 0`. No comparison circuit is needed, only one bit.

### `activation_sigmoid`

Computing `e^-z` in hardware is expensive. But `z` has only 8 bits, so only 256 inputs exist. We compute all 256 answers beforehand and look them up. This is a **LUT** (*look-up table*).

**Example.** For `z = 4 (0.25)`:

```
sigmoid(0.25) = 1 / (1 + e^-0.25) = 0.5622
0.5622 x 16   = 8.995 -> 9                    so LUT[4] = 9  (0.5625)
```

```vhdl
y_out <= to_signed(SIGMOID_LUT(to_integer(unsigned(x_in))), DATA_WIDTH);
```

- `unsigned(x_in)` reads the same 8 bits as a positive address. So `−1` becomes address 255. That is why the negative inputs are in the second half of the table.
- The outputs go from 0 to 16 (0.0 to 1.0).
- From `z = 55 (3.4375)` upwards the output is exactly 16, and from `z = −55` downwards it is exactly 0. This has a big effect on training, as you will see in chapter 3.

Both activations have the same ports, so they are interchangeable, like two Python functions with the same signature. Both are **combinational**: they have no register, so the output follows the input within the same clock.

### `activation_deriv`

Training needs the **slope** of the activation: how much does `y` change when `z` changes a little? The slope is also called the *derivative*, `f'`.

This block has a nice trick. It computes the slope from the **output** `y`, so the trainer does not need to store `z`:

| `ACTIVATION` | Slope | Example |
|---|---|---|
| `"RELU"` | 1.0 (integer 256) if `y > 0`, else 0 | y = 16 → 256 |
| `"SIGMOID"` | `y * (16 − y)`, already in Q.8 | y = 9 → 9·7 = 63 (0.246) |

### `neuron`

The neuron combines a MAC, the `output_stage` and one activation. It takes one input per clock:

```
          ┌──────────────── neuron ─────────────────────────────────────┐
 x_in ───►│ ┌──────────┐ acc ┌──────────────┐ act_in ┌────────────┐     │
          │ │ mac_unit │────►│ output_stage │───────►│ activation │─►[y]│─► y_out
 w_in ───►│ └──────────┘ 224 └──────▲───────┘   16   └────────────┘ 16  │
 bias ───►│─────────────────────────┘ 2                                 │
          └─────────────────────────────────────────────────────────────┘
```

The datapath in code:

```vhdl
mac_clear <= '1' when (state = IDLE  and start   = '1') else '0';
mac_en    <= '1' when (state = ACCUM and x_valid = '1') else '0';
...
act_in <= output_stage(acc, bias);
```

The order of work is controlled by an **FSM** (*finite state machine*), a circuit that is always in exactly one named state:

```vhdl
when IDLE   => if start = '1' then state <= ACCUM; end if;
when ACCUM  => if x_valid = '1' and x_last = '1' then state <= FINISH; end if;
when FINISH => y_out <= act_out;  done <= '1';  state <= IDLE;
```

| State | What it waits for or does |
|---|---|
| `IDLE` | Wait for `start`. Clear the sum in the same clock. |
| `ACCUM` | Add one product per clock until `x_last` |
| `FINISH` | Store the result in `y_out` and raise `done` |

Here is the first hidden neuron, copied from a real simulation:

```
clock     0       1        2        3        4
state     IDLE    ACCUM    ACCUM    FINISH   IDLE
x_in      -       16       16       -        -
w_in      -       8        6        -        -
acc       0       0        128      224      224
act_in    -       -        -        16       16
y_out     0       0        0        0        16
done      0       0        0        0        1
          start
```

Notice that `acc` shows 128 one clock *after* the first product. A register shows its new value only after the clock edge. This is the most common source of confusion when you read waveforms.

Why is `FINISH` a separate state? In clock 2 the last product is on its way, but it reaches `acc` only in clock 3. Storing `y_out` in clock 2 would forget the last input.

**The rule.** With `N` inputs, `done` is high **N + 2** clocks after the start clock. Here: 2 + 2 = 4.

### `layer`

A layer is `N_NEURONS` neurons that work at the same time on the same inputs.

```
                 idx = 0, then 1
                      │
 x_in ─►[ x_reg ]─►( select )── x_sel ──┬────────┬────────┬────────┐
                                        ▼        ▼        ▼        ▼
                                     neuron0  neuron1  neuron2  neuron3
 weights when idx = 0                   8       -7       10        5
 weights when idx = 1                   6        9       -6       10
                                        ▼        ▼        ▼        ▼
 y_out                                 16        3        5       13
```

In Python:

```python
for idx in range(n_inputs):            # one clock per turn
    for j in range(n_neurons):         # all in the SAME clock: parallel hardware
        acc[j] += x_reg[idx] * w[j * n_inputs + idx]
```

The inner loop is not a loop in time. It is a `generate`, which makes copies of the hardware:

```vhdl
g_neurons : for j in 0 to N_NEURONS - 1 generate
  w_sel(j) <= w_in(j * N_INPUTS + idx);
  u_neuron : entity work.neuron
    ...
end generate g_neurons;

done <= and n_done;     -- all neurons finish in the same clock
```

- `w_sel(j)` uses the flat-list rule from section 1.4. Each neuron picks its own weight.
- `and n_done` joins all `done` bits with AND.

On `start`, the layer also copies the inputs:

```vhdl
when IDLE =>
  if start = '1' then
    x_reg <= x_in;
    idx   <= 0;
    state <= RUN;
  end if;
```

Because of `x_reg`, the input must be valid only in the start clock. Without this copy, the sender would have to hold the input still during the whole calculation, and one early change would give a wrong result.

**The rule.** The latency (waiting time) of a layer is **N_INPUTS + 2** clocks. It does not depend on the number of neurons. Four neurons take as long as one, but they cost four multipliers. This is the classic hardware trade: *area for time*.

One design choice matters for later. Weights are **ports**, not constants inside the layer. `nn_top` connects them to constants, and `nn_trainer` connects them to registers that change during training. The same `layer` works for both.

---

## 1.6 `nn_top` — fixed-weight inference

**Simple example.** This little network solves XOR exactly:

```
h0 = relu(x0 + x1)
h1 = relu(x0 + x1 - 1)
y  = relu(h0 - 2*h1)
```

All four inputs, step by step:

| x0 | x1 | h0 | h1 | h0 − 2·h1 | y | XOR? |
|---|---|---|---|---|---|---|
| 0 | 0 | 0 | relu(−1) = 0 | 0 | 0 | ✓ |
| 0 | 1 | 1 | 0 | 1 | 1 | ✓ |
| 1 | 0 | 1 | 0 | 1 | 1 | ✓ |
| 1 | 1 | 2 | 1 | 2 − 2 = 0 | 0 | ✓ |

`h0` counts the ones. `h1` detects "both are one", and it pulls the answer back down to 0.

**The hardware** is two `layer` instances in a chain:

```
x_in ─► layer 1 (2→2, ReLU) ─► layer 2 (2→1, ReLU) ─► y_out
start ─► start    done ────────► start    done ──────► done
```

The interesting lines are in the second instance:

```vhdl
start => l1_done,      -- layer 2 starts when layer 1 is finished
x_in  => l1_out,       -- and reads the outputs of layer 1
```

This is a **done → start chain**. No central controller is needed. If layer 2 used the same `start` as layer 1, it would read the outputs before they are ready.

**Latency:** (2 + 2) + (2 + 2) = **8 clocks**.

---

## 1.7 `nn_trainer` — trainable network of any depth

This is the heart of the project. It contains a forward network like `nn_top`, plus everything needed to learn.

### Generics

A **generic** is a setting that is fixed when the hardware is built.

| Generic | XOR example | Meaning |
|---|---|---|
| `LAYER_SIZES` | `(2, 4, 1)` | Topology: inputs, hidden layers, outputs |
| `HIDDEN_ACT` | `"RELU"` | Activation of the hidden layers |
| `OUTPUT_ACT` | `"SIGMOID"` | Activation of the last layer |
| `LR_SHIFT` | `1` | Learning rate = 2^−LR_SHIFT, here 1/2 |
| `W_INIT`, `B_INIT` | `ds_w_init("XOR")` | Initial weights and biases (their lengths are checked) |

### Ports

| Port | Dir | Meaning |
|---|---|---|
| `start` | in | One-clock pulse while `busy = '0'`. `x_in`, `t_in` and `train` are read in that clock. |
| `train` | in | `'1'`: forward pass and learning. `'0'`: forward pass only. |
| `x_in`, `t_in` | in | Input and target (Q4.4) |
| `y_out` | out | Network output, valid at `done` |
| `done` | out | One-clock pulse when everything is finished, including the weight update |
| `busy` | out | `'1'` while working |
| `w_out`, `b_out` | out | Current master parameters (Q4.12) |

### The forward part

```vhdl
lstart(0) <= '1' when state = IDLE and start = '1' else '0';

g_layer : for l in 0 to NL - 1 generate
  ...
  g_w : for n in 0 to LI * LO - 1 generate wq(n) <= to_data(wm(WB(l) + n)); end generate;
  ...
  u_layer : entity work.layer
    generic map (N_INPUTS => LI, N_NEURONS => LO, ACTIVATION => act_of(l))
    port map (clk => clk, rst => rst, start => lstart(l), x_in => xin,
              w_in => wq, b_in => bq, y_out => yo, done => lstart(l + 1));

  acts(AB(l + 1) to AB(l + 1) + LO - 1) <= yo;
end generate g_layer;
```

- `NL` is the number of layers. `LI` and `LO` are the input and output sizes of layer `l`.
- `lstart` is a vector of start signals. The `done` of layer `l` **is** the `start` of layer `l+1`. It is the same chain as in `nn_top`, but for any number of layers.
- `wm` holds the master weights, and `WB` is `w_base`. `to_data` rounds each master to Q4.4 for the layer. For our first weight: `2048 → 8`.
- `acts` stores every value of every level, because learning needs all of them later. For our example it holds `(16, 16, 16, 3, 5, 13, 9)`.

### The learning part, in simple words

You only need the idea here. Chapter 3 derives the formulas.

1. **How wrong is the output?** `y − t = 0.5625 − 0`. This error is called a **delta**.
2. **Who is to blame?** Send the delta backwards. A hidden neuron with a big weight to the output gets more blame. This is **back-propagation** (*backprop*).
3. **Fix it.** Move each weight a little against its blame. Doing this after every sample is called **SGD** (*stochastic gradient descent*).

All of this needs many multiplications. The design uses **one** shared multiplier and does them one after the other:

```mermaid
graph LR
  subgraph fwd["Forward datapath (one layer instance per layer)"]
    X["x_in<br/>(16,16)"] --> L0["layer 0<br/>(16,3,5,13)"] --> L1["layer 1<br/>(9)"]
  end
  WM["wm / bm registers<br/>(Q4.12 masters)"] -->|"to_data: round to Q4.4"| fwd
  fwd -->|"y of every layer"| ACTS["acts array"]
  ACTS --> MUX["operand mux<br/>(by state)"]
  D["d array<br/>(deltas, Q8.8)"] --> MUX
  WM --> MUX
  DER["activation_deriv x2"] --> MUX
  ACTS --> DER
  MUX --> MUL["ONE 16x16 multiplier"]
  MUL --> BACC["bacc (40 bit)<br/>back-sum"]
  BACC --> MUX
  MUL -->|"OUT_DELTA, BP_MUL"| D
  MUL -->|"UPD: sgd_step"| WM
```

A **mux** (*multiplexer*) is a selector switch. The FSM state decides what the multiplier works on:

| State | `mul_a` × `mul_b` | First product in our example | Result goes to |
|---|---|---|---|
| `OUT_DELTA` | (y − t) × slope | 9 × 256 = 2304 | `d` |
| `BP_ACC` | weight × delta | 1843 × 144 = 265 392 | `bacc` (a running sum) |
| `BP_MUL` | rounded `bacc` × slope | 65 × 256 = 16 640 | `d` |
| `UPD` | delta × input value (or 1.0 for the bias) | 144 × 16 = 2304 | the weight in `wm` or `bm` |

Why only one multiplier? One per weight would need 17 for XOR, but 226 for the SEG7 network. Sharing one is slower, but it stays small for every size.

### Addresses without multiplication

The rule `w_base + k*N_in + j` contains a multiplication. The FSM avoids it with a register, `w_addr`, that only ever *adds*:

- in `UPD`, weights are visited in order, so `w_addr` goes up by 1: `8, 9, 10, 11`;
- in `BP_ACC`, the next neuron's weight is one row further, so `w_addr` goes up by `N_in`;
- at a new layer, it is loaded from the constant table `WB`.

This is like walking through an array with a pointer.

### Latency

Count our example, 2-4-1, where `N[0] = 2`, `N[1] = 4`, `N[2] = 1`:

```
forward     (2 + 2) + (4 + 2)              = 10
out delta   1 output                       =  1
hidden      4 hidden neurons x (1 + 1)     =  8
update      1 x (4 + 1)  +  4 x (2 + 1)    = 17
finish                                     =  1
                                     total = 37 clocks
```

The general rule (`Σ` means "add up over all layers `l`"):

```
forward    Σ_l (N[l] + 2)
out delta  N_L
hidden     Σ_{l=1..L-1} N[l] · (N[l+1] + 1)
update     Σ_l N[l+1] · (N[l] + 1)
finish     1                      inference only: forward + 1
```

| Topology | Training step | Inference |
|---|---|---|
| 2-4-1 | 37 | 11 |
| 2-6-3 | 79 | 13 |
| 2-8-8-1 | 219 | 25 |
| 3-8-8-1 | 228 | 26 |
| 7-12-10 | 392 | 24 |

The test bench measures these numbers, and they match the formula.

> **Careful with "latency".** The code counts in two slightly different ways. For `neuron` and `layer`, N + 2 ends in the clock where `done` *is* high. For `nn_trainer`, 37 ends at the edge that *makes* `done` high, so you read `done = '1'` in clock 38. Chapter 2 shows both on a timeline.

---

## 1.8 `nn_autotrain` — the FPGA trains itself

`nn_trainer` needs somebody to hand it samples. `nn_autotrain` does this job in hardware. It has a **ROM** (*read-only memory*) with all samples and a small FSM, the **sequencer**.

In Python the sequencer is:

```python
for epoch in range(1, MAX_EPOCHS + 1):
    for x, t in samples:                        # training pass
        trainer(x, t, train=1)
    n_correct, max_err = 0, 0
    for x, t in samples:                        # evaluation pass: nothing changes
        y = trainer(x, t, train=0)
        n_correct += is_correct(y, t)
        max_err = max(max_err, max_abs_err(y, t))
    if n_correct >= GOAL and max_err <= ERR_TOL:
        converged = True
        break
```

Why a separate evaluation pass? During training the weights change after every sample. A score taken in the middle would mix answers from different networks. The second pass scores *one* finished network.

### Generics

It passes `LAYER_SIZES`, `HIDDEN_ACT`, `OUTPUT_ACT`, `LR_SHIFT`, `W_INIT` and `B_INIT` through to `nn_trainer`. It adds these:

| Generic | XOR | Meaning |
|---|---|---|
| `N_SAMPLES` | 4 | Number of samples |
| `X_ROM`, `T_ROM` | 8 and 4 values | The samples |
| `MAX_EPOCHS` | 3000 | Give up after this many epochs |
| `GOAL` | 4 | Correct samples needed |
| `ERR_TOL` | 4 (0.25) | Largest error allowed |

### Ports

| Port | Dir | Meaning |
|---|---|---|
| `go` | in | Pulse while idle: train from the current weights (`rst` brings back the initial ones) |
| `training` | out | `'1'` during a run |
| `finished` | out | `'1'` after a run, until the next `go` |
| `converged` | out | Valid while `finished`: the goal was reached |
| `epoch` | out | Epochs completed |
| `n_correct`, `max_err` | out | Score of the last evaluation pass |
| `q_start`, `q_x` → `q_y`, `q_done` | in/out | Ask the trained network a question while it is not training |
| `w_out`, `b_out` | out | Parameters from the trainer |

### Sequencer states

```
          go            tr_start         done, more samples
 S_IDLE ─────► S_ISSUE ──────────► S_WAIT ───────────────► S_ISSUE
   │  ▲            ▲                 │
   │  │            └── next epoch ── S_CHECK ◄── end of the evaluation pass
   │  └──────────── finished ────────┘
   └─ q_start ─► S_QUERY ── done ─► S_IDLE
```

| State | Action |
|---|---|
| `S_IDLE` | Wait for `go` or `q_start` |
| `S_ISSUE` | Start the trainer on sample `s_cnt`, with `train = '1'` only in the training pass |
| `S_WAIT` | Wait for `done`. In the evaluation pass, score the sample. Then go to the next sample. |
| `S_CHECK` | End of the epoch: finished, or start the next one |
| `S_QUERY` | An outside question is being answered |

The ROM position is again a register that only adds: `x_base <= x_base + NI`.

### How long does a run take?

For XOR, count one epoch:

```
training pass     4 samples x (37 + 2) = 156
evaluation pass   4 samples x (11 + 2) =  52
S_CHECK                                =   1
                             one epoch = 209 clocks
22 epochs x 209 + 1 = 4599 clocks          (measured in simulation: 4599)
```

The `+ 2` per sample is the handshake: one clock to see `done`, and one to issue the next start. At 100 MHz one clock is 10 ns, so XOR would be learned in 46 µs. (That speed is an assumption. No timing run has been done.)

```
clocks per run = epochs · ( N_samples·(T_train + 2) + N_samples·(T_infer + 2) + 1 ) + 1
```

## 1.9 `nn_train_top` — synthesis top

**Synthesis** turns VHDL into real FPGA hardware. `nn_train_top` is the outer shell for this. It has one main setting, `DATASET`, and takes everything else from `datasets_pkg`:

```vhdl
constant SIZES : integer_vector := ds_layers(DATASET);
...
W_INIT  => ds_w_init(DATASET),
X_ROM   => ds_x(DATASET),
```

- The weights stay inside. Even XOR has 17 parameters of 16 bits, which is 272 wires. A board does not have pins for that.
- `epoch` leaves as a 16-bit number, so it can drive LEDs or a UART (serial port).

## 1.10 What it costs in hardware

- **Multipliers:** one per neuron and one for backprop. For XOR: 5 + 1 = 6.
- **Weights:** they live in flip-flops, because a layer reads the weights of all its neurons in the same clock. A block RAM gives only one or two words per clock. This is fine for hundreds of parameters, but not for thousands. [Chapter 6](06-extending.md) explains how to change it.
- **ROMs:** the sigmoid table (one per sigmoid neuron) and the sample memory.
- **Checked:** `make synth` completes for `nn_top`, and for `nn_train_top` with XOR, PARITY3 and SEG7. Vivado was not available, so there are no real utilisation numbers.

---

## 1.11 Full worked example: from input to answer

We follow `x = (1, 1)` through the untrained XOR network.

**Step 1: the forward weights.** The masters are rounded to Q4.4:

| Neuron | Weights | Bias |
|---|---|---|
| hidden 0 | 8, 6 | 2 |
| hidden 1 | −7, 9 | 1 |
| hidden 2 | 10, −6 | 1 |
| hidden 3 | 5, 10 | −2 |
| output | 7, −6, 6, −5 | 0 |

**Step 2: layer 0.** Four neurons at the same time, `x = (16, 16)`:

| Neuron | Sum of products | + bias·16 | (… + 8)/16, rounded down | ReLU |
|---|---|---|---|---|
| 0 | 128 + 96 = 224 | 256 | 264/16 = 16.5 → 16 | **16** |
| 1 | −112 + 144 = 32 | 48 | 56/16 = 3.5 → 3 | **3** |
| 2 | 160 − 96 = 64 | 80 | 88/16 = 5.5 → 5 | **5** |
| 3 | 80 + 160 = 240 | 208 | 216/16 = 13.5 → 13 | **13** |

**Step 3: layer 1.** One neuron, with inputs `(16, 3, 5, 13)`:

```
16*7 + 3*(-6) + 5*6 + 13*(-5) = 112 - 18 + 30 - 65 = 59
+ bias 0                      = 59
(59 + 8) / 16 = 4.19          -> z = 4
LUT[4]                        -> y = 9   (0.5625)
```

The answer is 0.5625 and the target is 0. The network is wrong, because it has not learned yet.

### Run it yourself: `play1.py`

Save this as `build/play1.py`. (`build/` is ignored by git, but `make clean` deletes it. Use another folder if you want to keep the file.)

```python
# play1.py - the forward pass of the 2-4-1 XOR network, with integers only
import math

SIZES = [2, 4, 1]
# master parameters (Q4.12): the initial values from datasets_pkg
W = [2048, 1638,  -1843, 2253,  2458, -1434,  1229, 2662,     # layer 0
     1843, -1638, 1434, -1229]                                # layer 1
B = [410, 205, 205, -410,  0]

def saturate(v, bits):
    return max(-2 ** (bits - 1), min(2 ** (bits - 1) - 1, v))

def round_shift(v, n):                      # v / 2^n, rounded
    return v if n == 0 else (v + 2 ** (n - 1)) >> n

def to_data(w):                             # Q4.12 -> Q4.4
    return saturate(round_shift(w, 8), 8)

def sigmoid(z):                             # what the look-up table contains
    return math.floor(16 / (1 + math.exp(-z / 16)) + 0.5)

def neuron(xs, ws, bias, act):
    acc = 0
    for x, w in zip(xs, ws):                # mac_unit: one turn per clock
        acc += x * w
    z = saturate(round_shift(acc + bias * 16, 4), 8)     # output_stage
    return max(z, 0) if act == "RELU" else sigmoid(z)

def forward(w, b, x):
    """Returns the values of every level: [inputs, hidden, outputs]."""
    levels, wi, bi = [x], 0, 0
    for l in range(len(SIZES) - 1):
        n_in, n_out = SIZES[l], SIZES[l + 1]
        act = "SIGMOID" if l == len(SIZES) - 2 else "RELU"
        out = []
        for k in range(n_out):              # parallel in hardware
            ws = [to_data(v) for v in w[wi + k * n_in : wi + (k + 1) * n_in]]
            out.append(neuron(levels[l], ws, to_data(b[bi + k]), act))
        levels.append(out)
        wi += n_in * n_out
        bi += n_out
    return levels

if __name__ == "__main__":
    for x in ([0, 0], [0, 16], [16, 0], [16, 16]):
        print(x, "-> hidden", forward(W, B, x)[1], "-> y", forward(W, B, x)[2])
```

Run `python3 build/play1.py`. It prints:

```
[0, 0] -> hidden [2, 1, 1, 0] -> y [8]
[0, 16] -> hidden [8, 10, 0, 8] -> y [7]
[16, 0] -> hidden [10, 0, 11, 3] -> y [10]
[16, 16] -> hidden [16, 3, 5, 13] -> y [9]
```

The last line is our example. The code follows the hardware:

- `saturate`, `round_shift` and `to_data` are the functions of `nn_pkg`;
- `neuron` is `neuron.vhd`, and its loop is `mac_unit.vhd`;
- `forward` is the `g_layer` chain in `nn_trainer.vhd`. `wi` and `bi` play the role of `w_base` and `b_base`.

To test the real blocks, run `make tb_neuron`, `make tb_layer` and `make tb_nn_top`. Each one must print `PASS`.

---

## 1.12 Common mistakes

| Mistake | Why it is wrong | Correct |
|---|---|---|
| Mixing up *layer* and *level* | 2-4-1 has 3 levels but 2 layers | Levels are values, layers are neurons |
| Adding the bias without `× 16` | The sum is Q.8, the bias is Q4.4 | Bring both to the same format first |
| Expecting `acc` to change in the same clock | A register changes only after the clock edge | Look one clock later |
| Thinking a `generate` loop takes time | It makes copies of hardware | All copies work in parallel |
| Changing `x_in` *before* the start clock ends | It is read at that edge | Hold it during the start clock. Afterwards it may change. |
| Pulsing `start` while `busy = '1'` | The FSM looks at `start` only in `IDLE`, so the pulse is lost | Wait for `done` |

## 1.13 Summary

| Remember this | Detail |
|---|---|
| Q4.4 | Stored integer = value × 16. 1.0 is 16. |
| A neuron | `y = f(Σ x·w + bias)` |
| `mac_unit` | One product per clock |
| `neuron`, `layer` | N + 2 clocks for N inputs. More neurons need more area, not more time. |
| done → start chain | Each layer starts the next one |
| Flat list | `index = w_base(l) + k·N_in + j` |
| `nn_top` | Fixed weights, 8 clocks |
| `nn_trainer` | Forward pass and learning, one shared multiplier. 37 clocks for 2-4-1. |
| `nn_autotrain` | ROM and sequencer. Learns XOR in 22 epochs, 4599 clocks. |

## 1.14 Exercises

1. Write 0.75 and −1.5 as Q4.4 integers.
2. Compute hidden neuron 0 for `x = (0, 1)`. Its weights are 8 and 6, and its bias is 2.
3. How many weights and biases does a 3-5-2 network have? What are `w_base` and `b_base`?
4. How long does a layer with 7 inputs and 12 neurons take?
5. Compute the training latency of a 3-5-2 network.
6. The input is `(1, 0)`. Compute all hidden values and `y` by hand.

**Solutions**

1. 0.75 × 16 = **12**. −1.5 × 16 = **−24**.
2. `0·8 + 16·6 = 96`. Plus `2·16` = 128. `(128 + 8)/16 = 8.5` → **8** (0.5).
3. Weights: 3·5 + 5·2 = **25**. Biases: 5 + 2 = **7**. `w_base = (0, 15)`, `b_base = (0, 5)`.
4. 7 + 2 = **9 clocks**. The 12 neurons work in parallel.
5. Forward (3+2) + (5+2) = 12. Out delta 2. Hidden 5·(2+1) = 15. Update 5·(3+1) + 2·(5+1) = 32. Finish 1. Total: **62 clocks**.
6. Hidden: neuron 0: 128 + 32 = 160 → 10.5 → 10. Neuron 1: −112 + 16 = −96 → −5.5 → −6 → ReLU 0. Neuron 2: 160 + 16 = 176 → 11.5 → 11. Neuron 3: 80 − 32 = 48 → 3.5 → 3. Output: 70 + 0 + 66 − 15 = 121 → 129/16 = 8.06 → 8, and LUT[8] = **10** (0.625). `play1.py` prints the same.

**Next:** [chapter 2](02-execution-flow.md) puts these blocks on a timeline and follows them clock by clock.
