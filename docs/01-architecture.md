# 1. Architecture and module reference

Welcome! In this chapter you meet every hardware block of the project, from one tiny multiplier up to a chip that trains itself.

We go from small to big. Each idea follows the same path: why we need it, a figure, a tiny example, the rule, harder examples, and then the questions you probably have. After most ideas there is a **Your turn** exercise. All the solutions are in section 1.15.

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
- the task is **XOR**: answer 1 when exactly one of the two inputs is 1;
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

### What it is, and why

Suppose you want a chip that recognises a handwritten digit. You could try to write rules by hand: "if there is a round part at the top, and …". That gets out of control quickly.

A **neural network** takes another way. It is a function with many adjustable numbers inside. You show it examples with the correct answers, and it adjusts its own numbers until its answers are right. The adjustable numbers are called **parameters**. There are two kinds, *weights* and *biases*, and section 1.2 explains both.

This project builds such a network in VHDL. It can do two things:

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
- `y` is the output of the network, its answer.
- `t` is the **target**, which means the correct answer.

These are real numbers from this project. The untrained network answers 0.5625 for `(1, 1)`, but the target is 0. After one training step it answers 0.3125. That is closer.

**Question:** Why is the first answer 0.5625? Is that a special number?
**Answer:** No. The parameters start with more or less random values, so the first answer is only a guess. Section 1.12 computes this 0.5625 by hand.

**Question:** Why does one training step not simply jump to the correct answer 0?
**Answer:** The same parameters are used for *all* inputs. A big jump that repairs `(1, 1)` would damage `(0, 1)` and `(1, 0)`. Many small steps find values that work for all of them.

**Question:** Why train on an FPGA (a chip whose circuit you can program), and not on a PC?
**Answer:** Usually people do train on a PC and only run inference on the FPGA. That is the first design below. Training on the chip is useful when the chip must learn new data on its own, without a PC. It is also a very good exercise in digital design.

### The three designs

The repository contains three complete designs, made from the same small blocks:

| Design | Top entity | Where are the weights? | Who feeds the samples? | Use it for |
|---|---|---|---|---|
| Fixed inference network | `nn_top` | Constants in `weights_pkg` | The outside world (`x_in`) | The simplest example. It can answer, but not learn. |
| Trainable network | `nn_trainer` | Registers | The outside world (`x_in`, `t_in`, `train`) | One training step per `start` pulse |
| Self-training system | `nn_autotrain`, wrapped by `nn_train_top` | Registers inside `nn_trainer` | Its own memory | Pulse `go`, and the FPGA learns a whole dataset alone |

A **register** is a small memory made of flip-flops. It can change at every clock edge.

Compare the designs to students:

- `nn_top` knows the answers by heart and never learns;
- `nn_trainer` learns one exercise at a time, when a teacher hands it over;
- `nn_autotrain` has its own exercise book and learns alone.

**Question:** Why keep `nn_top`, if `nn_trainer` can do more?
**Answer:** `nn_top` is much smaller and simpler. If you already know good weights, you do not need the learning hardware. It is also the easiest place to see how layers are connected.

---

## 1.2 Two ideas you need first

### Idea 1: fractions stored as integers (Q4.4)

**Why we need it.** A neural network works with fractions such as 0.375. Hardware registers hold only bits, so the simplest hardware works with integers. A real floating-point unit is large and slow. We need a cheap way to store fractions.

**The trick:** store the number **times 16**. To read it back, divide by 16.

```
 real value      0      0.375  0.5         1.0                      2.0
                 |--------|-----|-----------|------------------------|
 stored integer  0        6     8          16                       32
```

**Tiny example.** Store 0.5:

```
0.5 x 16 = 8         store the integer 8
8 / 16   = 0.5       read it back: correct
```

**The rule.** This is called **fixed point**. The format here is named **Q4.4**: 4 bits for the whole part (including the sign) and 4 bits for the fraction, so 8 bits in total.

```
stored integer = value x 16             value = stored integer / 16

 bit      7    6   5   4  |  3    2    1     0
 worth   -8    4   2   1  | 1/2  1/4  1/8  1/16
          0    0   0   1  |  0    0    0     0     = 16 = 1.0
          0    0   0   0  |  0    1    1     0     =  6 = 0.375   (1/4 + 1/8)
```

The factor is 16 because there are 4 fraction bits, and 2⁴ = 16.

**Harder example: a negative number.** Store −1.5:

```
-1.5 x 16 = -24
as bits:    1 1 1 0 . 1 0 0 0
check:      -8 + 4 + 2 + 1/2 = -1.5      correct
```

**Edge case 1: a number between two steps.** Store 0.3:

```
0.3 x 16 = 4.8       not a whole number, so take the nearest one: 5
5 / 16   = 0.3125    read back: a small error of 0.0125
```

**Edge case 2: a number that is too large.** Store 9.0:

```
9.0 x 16 = 144       but 8 signed bits only go up to 127
                     so we store 127 = 7.9375, the largest possible value
```

So the range is −8.0 to 7.9375, in steps of 1/16 = 0.0625. From now on I write numbers as `integer (real value)`, for example `6 (0.375)`.

**Question:** Does the hardware know that 8 means 0.5?
**Answer:** No. The hardware only sees the integer 8. The "divide by 16" is an agreement in our heads. It is like a price stored in cents: 250 means 2.50, but the computer only stores 250.

**Question:** Why 8 bits, and not 32?
**Answer:** Small numbers mean small multipliers and fewer wires. The answers of a network do not need many digits. Training does need more digits, and section 1.4 shows how the project solves that.

**Question:** What changes if we take 5 fraction bits (Q3.5)?
**Answer:** The steps become finer (1/32), but the range becomes smaller (−4 to 3.97). The number of bits is fixed, so you always trade range against precision.

### Multiplying two Q4.4 numbers

There is one trap. When you multiply two stored numbers, you also multiply 16 by 16.

**Tiny example.** 1.0 × 0.5 must be 0.5, which is stored as 8:

```
16 x 8 = 128         too big by a factor of 16
128 / 16 = 8         divide by 16 once: correct
```

**Harder example.** 1.5 × (−0.5) must be −0.75:

```
24 x (-8) = -192
-192 / 16 = -12      and -12 / 16 = -0.75   correct
```

**Edge case.** 0.0625 × 0.0625, the two smallest positive numbers:

```
1 x 1 = 1
1 / 16 = 0.06  ->  0        the exact result 0.0039 is smaller than one step, so it is lost
```

**The rule.** The product has 8 fraction bits (we write **Q.8**, "8 bits after the point"). Dividing by 16 brings it back to 4 fraction bits.

**Question:** Do we divide after every single multiplication?
**Answer:** No. A neuron adds up many products first and divides once at the end. If we divided each time, each small loss (as in the edge case) would happen again and again.

**Your turn 1.** Write 0.75, −2.25 and 0.1 as Q4.4 integers. Then multiply 0.75 by 2.0 using only integers.

### Idea 2: one neuron

**Why we need it.** We need a small decision maker. It should look at several inputs, treat some as more important than others, and give one number as its opinion. That is a **neuron**.

Think of deciding whether to go for a walk. "Sunny" counts a lot in favour, "tired" counts against, and you also have a general mood before you look at anything. Add everything up, and you have your answer.

Here is the first hidden neuron of our network, with its real numbers and the input `(1, 1)`:

```
 x0 = 16 ──►( x 8 )──128─┐
                         ├─►( + )──224─►( + bias 32 )──256─►( /16, round )──16─►( ReLU )──► y = 16
 x1 = 16 ──►( x 6 )───96─┘
```

**Tiny example, in real numbers.** The weights are 0.5 and 0.375, and the bias is 0.125:

```
input 0 x weight 0 = 1.0 x 0.5    = 0.5       how much input 0 counts
input 1 x weight 1 = 1.0 x 0.375  = 0.375     how much input 1 counts
                             sum  = 0.875
add the bias                      + 0.125     the "general mood"
                                  = 1.0
negative? no, so keep it      y   = 1.0
```

**The same example, with the integers the hardware uses:**

```
16 x 8                 = 128
16 x 6                 =  96
sum                    = 224         this is Q.8 (section "Multiplying")
bias 2, moved to Q.8:    2 x 16 = 32
224 + 32               = 256
back to Q4.4:            (256 + 8) / 16 = 16.5  ->  round down to 16
negative? no           y = 16   (1.0)
```

Two steps need an explanation:

- **`2 × 16`:** the bias is Q4.4 but the sum is Q.8. You can only add numbers that use the same unit. Multiplying by 16 moves the bias to Q.8. It is like changing 2 euros into 200 cents before adding it to a price in cents.
- **`+ 8`:** this is half of 16. If you add half and then round *down*, you get the *nearest* whole number. For example 44/16 = 2.75 should become 3: (44 + 8)/16 = 3.25, and down gives 3. Chapter 3 has more about rounding.

**The rule.**

```
z = x0*w0 + x1*w1 + ... + bias           weighted sum: the "pre-activation"
y = f(z)                                 f is the "activation function"
```

| Name | Meaning |
|---|---|
| **weight** `w` | How strongly one input counts. Negative means "counts against". |
| **bias** `b` | A fixed number added to the sum. It moves the neuron's starting point. |
| **pre-activation** `z` | The sum, before the last step |
| **activation function** `f` | A simple curve applied to `z`. Without it, many layers would collapse into one plain weighted sum, and XOR would be impossible. |
| **MAC** | *Multiply-accumulate*: `acc = acc + a*b`. This is the main job of a neuron. |

**Harder example: a negative weight.** Second hidden neuron, same input. Its weights are `−7 (−0.4375)` and `9 (0.5625)`, and its bias is `1 (0.0625)`:

```
16 x (-7)          = -112           this input counts against
16 x   9           =  144
sum                =   32
+ bias 1 x 16      =   48
(48 + 8) / 16      =  3.5  -> 3     (0.1875)
negative? no       y = 3
```

**Edge case: a negative result.** The same neuron, but with the input `(1, 0)`:

```
16 x (-7)          = -112
 0 x   9           =    0
sum                = -112
+ bias 1 x 16      =  -96
(-96 + 8) / 16     = -5.5  -> -6    "down" means towards minus infinity, so -6 and not -5
negative? YES      y = 0            the activation function cuts it to 0
```

The neuron gives 0. We say it is **silent** for this input.

### The two activation functions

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

**ReLU** (*rectified linear unit*) keeps positive numbers and replaces negative ones by 0. **Sigmoid** squeezes every number into the range 0 to 1. The `e` in its formula is the constant 2.718….

**Question:** Why do we need an activation function at all?
**Answer:** Without it, a network of many layers would be no stronger than one neuron. Small proof: let the first neuron compute `h = 2x + 1` and the second `y = 3h + 4`. Then `y = 3(2x + 1) + 4 = 6x + 7`, which is again one simple neuron. The bend in the ReLU breaks this, and only then can the network solve XOR.

**Question:** Why ReLU inside and sigmoid at the end?
**Answer:** ReLU costs almost no hardware, and there are many hidden neurons. At the output we want a yes/no answer between 0 and 1, and sigmoid always gives a value in that range.

**Question:** What is the difference between a weight and a bias?
**Answer:** A weight multiplies an input, so it has no effect when that input is 0. The bias is added always. With all inputs 0, the neuron still gives `f(bias)`.

**Your turn 2.** Third hidden neuron: weights `10` and `−6`, bias `1`, input `(16, 16)`. What is `y`? And what is `y` for the input `(0, 16)`?

---

## 1.3 From one neuron to the whole system

### Layers and levels

**Why we need more than one neuron.** One neuron can answer only very simple questions. XOR is already too hard for it (chapter 4 proves this). So we use a team: several neurons look at the same inputs, and another neuron combines their opinions.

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

The list of level sizes, `(2, 4, 1)`, is called the **topology**. Levels between the inputs and the outputs are called **hidden**, because nobody outside sees them.

**Three examples of counting:**

```
2-4-1       3 levels, 2 layers      weights 2x4 + 4x1       = 12      biases 4 + 1     = 5
3-8-8-1     4 levels, 3 layers      weights 3x8 + 8x8 + 8x1 = 96      biases 8 + 8 + 1 = 17
2-1         2 levels, 1 layer       weights 2x1             =  2      biases 1         = 1
```

Each neuron needs one weight per input, so a layer needs (inputs × neurons) weights. Each neuron has one bias. The last line is the edge case: a network with no hidden level at all.

**Question:** Why do the inputs have no biases?
**Answer:** Level 0 is only a row of values. There are no neurons there, so there is nothing to add a bias to.

**Question:** Who decided on 4 hidden neurons?
**Answer:** The designer did. More neurons can learn harder tasks, but they cost more hardware. Chapter 4 shows how to test such a choice.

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

Read an arrow as "contains". A **package** is a file of shared types, constants and functions, like a Python module that others import. The **epoch sequencer** is the part that repeats the training again and again (section 1.8).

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

**Your turn 3.** How many levels, layers, weights and biases does the network 7-12-10 have?

---

## 1.4 Packages

### `nn_pkg`: numbers

**Why we need it.** Every file must agree on what "a number" is. If the neuron used 4 fraction bits and the trainer 5, everything would be wrong. So the formats are written down once, in one package.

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
- `data_t` is our Q4.4 number. `data_array_t` is a list of them, with any length (`<>` means "decided later").
- `acc_t` is the type of the **accumulator**, the register that collects the running sum of a neuron. It is much wider: 24 bits.

**Why 24 bits? Three examples.** The biggest possible product is `(−128) × (−128) = 16384`.

```
 1 product:     16 384        fits into 16 bits (maximum 32 767)
 2 products:    32 768        does NOT fit into 16 bits any more, by one!
256 products: 4 194 304       fits into 24 bits (maximum 8 388 607)
```

One product needs 2 × 8 = 16 bits. The 8 extra bits (`ACC_GUARD`) allow 2⁸ = 256 products. So the sum can never overflow if a neuron has at most 256 inputs.

The four formats of the project:

| Type | Bits | Format | Integer for 1.0 | Holds |
|---|---|---|---|---|
| `data_t` | 8 | Q4.4 | 16 | Inputs, outputs, targets, and the weights used in the forward pass |
| `acc_t` | 24 | Q16.8 | 256 | The running sum of a neuron |
| `master_t` | 16 | Q4.12 | 4096 | The precise "master" copy of each weight, used for training |
| `delta_t` | 16 | Q8.8 | 256 | Errors ("deltas") and slopes, used for training |

**Question:** Why does each weight have a precise copy *and* a rough one?
**Answer:** Training makes tiny changes, and the rough format would lose them. The smallest step in Q4.4 is 0.0625. If training wants to add 0.01, a Q4.4 weight rounds back to its old value and never moves. The precise copy ("master") collects the tiny steps. The rough copy keeps the multipliers small. Chapter 3 shows it with numbers.

**The helper functions:**

| Function | Meaning | Example |
|---|---|---|
| `round_shift(x, n)` | `x / 2^n`, rounded | `round_shift(24, 4)` = 24/16 = 1.5 → 2 |
| `saturate(x, width)` | Clamp to the largest or smallest value that fits | 160 in 8 bits → 127 |
| `output_stage(acc, bias)` | Add the bias, round, saturate: gives `z` | acc 224, bias 2 → 16 |
| `to_data(w)` | Master weight (Q4.12) → forward weight (Q4.4) | 2048 (0.5) → 8 (0.5) |
| `q(r)` | Real constant → Q4.4 | `q(0.5)` = 8 |
| `qm(r)` | Real constant → Q4.12 | `qm(0.5)` = 2048 |

Three of them step by step:

```
round_shift(24, 4)      24 / 16 = 1.5, exactly in the middle   -> goes up to 2
saturate(160, 8 bits)   160 > 127                              -> 127
saturate(100, 8 bits)   100 fits                               -> 100   (unchanged)
output_stage(224, 2)    224 + 2*16 = 256;  256/16 = 16; fits   -> 16    (our first neuron)
```

`q` and `qm` use the type `real`, so they are for constants only. They run while the design is built, not inside the chip.

### `nn_pkg`: the topology and the flat arrays

**The problem.** Layer 0 has 2 × 4 weights, and layer 1 has 4 × 1. Another network has other sizes. A VHDL array cannot easily hold matrices of different sizes. The solution: put **all weights of the whole network in one long list**, and remember where each layer starts.

```
index   0  1 | 2  3 | 4  5 | 6  7 || 8  9  10  11
        n0   | n1   | n2   | n3   || n0
        ───────── layer 0 ────────  ── layer 1 ──
        w_base(0) = 0               w_base(1) = 8
```

**Tiny example.** Where is the weight of layer 0, neuron 2, input 1?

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

**Harder example: 2-8-8-1.** Where is layer 1, neuron 3, input 5?

```
start of layer 1      = 2*8       = 16       all weights of layer 0 come first
skip neurons 0, 1, 2  = 3 * 8     = 24       now N_in is 8, not 2
input 5                           =  5
                                  = 45
```

**Edge case: the last weight of a layer.** Layer 1, neuron 7, input 7 of the same network:

```
16 + 7*8 + 7 = 79          and layer 2 starts at w_base(2) = 80, the very next place
```

So there are no gaps. A common mistake is to use the `N_in` of the wrong layer. With 2 in place of 8, you would get 16 + 14 + 7 = 37, which is a completely different weight.

The helper functions compute all sizes and starting points:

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

**Question:** Why does counting start at 0 and not at 1?
**Answer:** The index says how many places to *skip*. For the first neuron you skip nothing, so its number is 0.

**Question:** Does the multiplication `k * N_in` cost a multiplier in hardware?
**Answer:** No. In the layer, `k` is fixed when the hardware is built, so it is only wiring. In the trainer, a trick with addition avoids it (section 1.7).

### `nn_pkg`: initial parameters

**Why not start with all weights at 0, or all equal?** Then all hidden neurons would compute the same thing. They would also receive the same corrections. So they would stay equal forever, and four neurons would be worth only one. We need *different* values that look random:

```vhdl
x   := (75 * x + 74) mod 65537;                                       -- next pseudo-random number
mag := 2 ** (MASTER_FRAC - 3) + (x mod 32) * 2 ** (MASTER_FRAC - 6);  -- 512 + (x mod 32) * 64
if (x / 32) mod 2 = 1 then r(n) := to_signed(-mag, MASTER_WIDTH);
else                       r(n) := to_signed( mag, MASTER_WIDTH); end if;
```

The first line is an **LCG** (*linear congruential generator*), a very small random-number formula. `mod` is the remainder of a division, `%` in Python. The start value of `x` is called the **seed**.

**Three steps with seed 7:**

```
step 1   x   = (75*7 + 74) mod 65537 = 599
         size = 512 + (599 mod 32)*64 = 512 + 23*64 = 1984        1984/4096 = 0.484
         sign: 599/32 = 18 (whole part), even  -> plus            weight 0 = +1984

step 2   x   = (75*599 + 74) mod 65537 = 44999
         size = 512 + 7*64 = 960                                  960/4096 = 0.234
         sign: 44999/32 = 1406, even  -> plus                     weight 1 = +960

step 3   x   = (75*44999 + 74) mod 65537 = 32612
         size = 512 + 4*64 = 768                                  768/4096 = 0.1875
         sign: 32612/32 = 1019, odd  -> minus                     weight 2 = -768
```

- The size is always between 0.125 and 0.61.
- We divide by 4096 because the masters are Q4.12, and 2¹² = 4096.

**Question:** Why is there a lower limit of 0.125?
**Answer:** A tiny weight such as 0.02 becomes 0.02 × 16 = 0.32 → 0 in Q4.4. The connection would act as if it were cut.

**Question:** If it looks random, why is every run the same?
**Answer:** The formula has no real randomness. The same seed always gives the same list. That is what we want: a failed run can be repeated and studied.

`init_biases` gives hidden neurons 0.0625 and output neurons 0. The small positive value helps a ReLU neuron to start "awake". A ReLU neuron that is silent for *every* input cannot learn. It is called a **dead ReLU**.

XOR is the exception. It uses hand-picked weights and biases from `datasets_pkg`. Those are the numbers in our example.

### `datasets_pkg`: training problems

**Why we need it.** The simulation and the chip must use exactly the same examples. So they are written down once, and you choose a problem by a name such as `"XOR"`:

| Function | Returns | For `"XOR"` |
|---|---|---|
| `ds_layers(name)` | Topology | (2, 4, 1) |
| `ds_inputs`, `ds_outputs`, `ds_samples` | Sizes | 2, 1, 4 |
| `ds_x(name)`, `ds_t(name)` | All inputs and all targets, as flat lists | 8 inputs, 4 targets |
| `ds_w_init`, `ds_b_init` | Initial parameters (Q4.12) | 12 weights, 5 biases |
| `ds_lr_shift` | Learning rate, as a shift | 1 (rate = 1/2) |
| `ds_max_epochs`, `ds_goal`, `ds_err_tol` | When to stop | 3000, 4, 4 |
| `is_correct`, `max_abs_err`, `argmax` | The success rule | |

New words:

- A **sample** is one input together with its target.
- An **epoch** is one trip through all samples.
- The **learning rate** says how big the training steps are.
- **argmax** is the position of the largest value. For `(3, 9, 5)` it is 1, counting from 0.

**Three samples from the list**, to see how flat lists work here too. Sample `s`, input `i` is at `s × N_inputs + i`:

```
XOR sample 0:  ds_x(0), ds_x(1) = 0, 0       target ds_t(0) = 0
XOR sample 1:  ds_x(2), ds_x(3) = 0, 16      target ds_t(1) = 16  (1.0)
XOR sample 3:  ds_x(6), ds_x(7) = 16, 16     target ds_t(3) = 0        <- our main example
```

Everything here uses integers only. So the same code can build the memory in the chip *and* the test inputs in simulation. [Chapter 4](04-training-and-datasets.md) describes all five datasets.

### `weights_pkg`: fixed weights for `nn_top`

This package holds a 2-2-1 network that computes XOR exactly. We solve it in section 1.6.

**Your turn 4.** In the network 2-6-3, what are `w_base` and `b_base`? Where is the weight of layer 1, neuron 2, input 4?

---

## 1.5 Building blocks

### `mac_unit`: multiply and add

**Why we need it.** The main job of a neuron is `x0*w0 + x1*w1 + …`. We could build one multiplier per input, but that is expensive. Instead we use *one* multiplier again and again, and collect the products in a register. This is a **MAC** (*multiply-accumulate*).

```
 a ──►┐
      ├─►( x )──►( + )──►[ acc ]──┬──► acc
 b ──►┘            ▲              │
                   └──────────────┘   the old sum comes back
```

**Tiny example.** Our first neuron, two products:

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

- `clear` starts a new sum.
- `en` (*enable*) means "this clock has valid data".
- `resize` widens the 16-bit product to 24 bits before the addition.

**Harder example: four products.** The output neuron, with inputs `(16, 3, 5, 13)` and weights `(7, −6, 6, −5)`:

```
clear                 acc =   0
16 *   7  =  112      acc = 112
 3 * (-6) =  -18      acc =  94
 5 *   6  =   30      acc = 124
13 * (-5) =  -65      acc =  59
```

**Common mistake: no `clear`.** Run the tiny example twice and forget to clear in between:

```
first run:   0 + 128 + 96   = 224     correct
second run:  224 + 128 + 96 = 448     wrong: the old sum is still inside
```

**Question:** Why do we need `en`? The unit could simply add in every clock.
**Answer:** Then it would also add while nothing useful is on the inputs. The old `a` and `b` would be added again and again.

**Question:** Why is there both `acc_r` and `acc`?
**Answer:** `acc_r` is the register inside. `acc` is the output port. The process must *read* its old sum, and it reads the internal signal.

An FPGA has special multiply-add blocks called **DSP slices**. One `mac_unit` is written to fit into one.

### `activation_relu`

```vhdl
y_out <= (others => '0') when x_in(x_in'high) = '1' else x_in;
```

`x_in'high` is the index of the top bit, which is the sign bit. If it is 1, the number is negative, and the output is 0.

```
 3    = 0000 0011     top bit 0  ->  3
-5    = 1111 1011     top bit 1  ->  0
 0    = 0000 0000     top bit 0  ->  0       edge case: zero stays zero
```

No comparison circuit is needed, only one bit.

### `activation_sigmoid`

**The problem.** Computing `1 / (1 + e^-z)` in hardware is expensive. But `z` has only 8 bits, so only 256 inputs exist! We compute all 256 answers beforehand and look them up. This is a **LUT** (*look-up table*).

**Three entries, solved:**

```
z =   4 (0.25)     1/(1 + e^-0.25)   = 0.5622    x 16 =  8.995  ->  9     LUT[4]  = 9
z =  16 (1.0)      1/(1 + e^-1)      = 0.7311    x 16 = 11.70   -> 12     LUT[16] = 12
z =  55 (3.4375)   1/(1 + e^-3.4375) = 0.9689    x 16 = 15.50   -> 16     LUT[55] = 16
```

The last one is an edge case. The real sigmoid never reaches 1.0, but our table does, because 0.9689 is nearer to 16/16 than to 15/16. From `z = 55` upwards the output is exactly 16, and from `z = −55` downwards it is exactly 0. This has a big effect on training (chapter 3).

```vhdl
y_out <= to_signed(SIGMOID_LUT(to_integer(unsigned(x_in))), DATA_WIDTH);
```

**Question:** What about negative inputs? A table has no place number −1.
**Answer:** `unsigned(x_in)` reads the same 8 bits as a positive number. The bits of −1 are `1111 1111`, and that is 255. So the answer for −1 is stored at place 255. The negative inputs fill the second half of the table (128 to 255).

**Question:** Why does ReLU not use a table?
**Answer:** It could, but looking at one bit is far cheaper than a table with 256 entries.

Both activations have the same ports, so you can swap one for the other. Both are **combinational**: they have no register, so the output follows the input within the same clock.

### `activation_deriv`

Training needs to know: *if `z` changes a little, how much does `y` change?* This number is the **slope** of the activation, also called the *derivative*, written `f'`.

```
ReLU:  z goes from 1.0 to 1.1   -> y goes from 1.0 to 1.1      slope 1
       z goes from -2.0 to -1.9 -> y stays 0                   slope 0
```

This block has a nice trick. It computes the slope from the **output** `y`, so the trainer does not need to store `z`:

| `ACTIVATION` | Slope | Example |
|---|---|---|
| `"RELU"` | 1.0 (integer 256) if `y > 0`, else 0 | y = 16 → 256 |
| `"SIGMOID"` | `y * (16 − y)`, already in Q.8 | y = 9 → 9·7 = 63 (0.246) |

**Edge case.** For the sigmoid with `y = 16` (1.0): `16 × (16 − 16) = 0`. The slope is zero. The curve is completely flat there. Keep this in mind for chapter 3.

**Question:** How can the ReLU slope come from `y`, if it depends on `z`?
**Answer:** When `z` is positive, `y = z` is positive too. When `z` is negative or 0, `y` is 0. So "is `y` positive?" and "is `z` positive?" always have the same answer.

### `neuron`

Now we put the parts together. The neuron contains a MAC, the `output_stage` function and one activation. It takes one input per clock:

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

Somebody must decide when to clear, when to add and when to stop. This is the job of an **FSM** (*finite state machine*), a circuit that is always in exactly one named state:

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

**Tiny example.** The first hidden neuron, copied from a real simulation:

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

Read it column by column:

- **Clock 0:** `start` is high. The sum is cleared.
- **Clock 1:** 16 × 8 = 128 is computed, but `acc` still shows 0.
- **Clock 2:** now `acc` shows 128. At the same time 16 × 6 = 96 is computed.
- **Clock 3:** `acc` shows 224. Bias, rounding and ReLU give 16 on `act_in`.
- **Clock 4:** `y_out` shows 16, and `done` is high.

**Question:** Why does `acc` show 128 one clock *after* the product?
**Answer:** A register takes over its new value at the clock edge. You see it after that edge, which means in the next clock. This is the most common source of confusion when you read waveforms.

**Question:** Why is `FINISH` a separate state? Could `ACCUM` store `y_out` directly?
**Answer:** In clock 2 the last product is still on its way. It reaches `acc` only in clock 3. If we stored `y_out` in clock 2, we would forget the last input.

**The rule.** With `N` inputs, `done` is high **N + 2** clocks after the start clock.

```
tiny        N = 2:   2 + 2 = 4 clocks      (the trace above)
harder      N = 7:   7 + 2 = 9 clocks
edge case   N = 1:   1 + 2 = 3 clocks      x_last is high together with the only input
```

The 2 extra clocks are the `FINISH` clock, and the clock after it, in which the registers `y_out` and `done` show their new values.

### `layer`

**Why we need it.** Several neurons need the same inputs at the same time. The layer keeps a copy of the inputs, hands them out one by one, and gives each neuron its own weight.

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

The inner loop is not a loop in time. In VHDL it is a `generate`, which makes copies of the hardware:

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

**Follow the numbers.** In the clock with `idx = 1`, neuron 2 picks `w_in(2·2 + 1) = w_in(5) = −6`. This matches the figure: neuron 2 has −6 in the row "weights when idx = 1".

On `start`, the layer also copies the inputs:

```vhdl
when IDLE =>
  if start = '1' then
    x_reg <= x_in;
    idx   <= 0;
    state <= RUN;
  end if;
```

**The rule.** The **latency** (waiting time) of a layer is **N_INPUTS + 2** clocks.

```
2 inputs,   4 neurons:   2 + 2 = 4 clocks
4 inputs,   1 neuron:    4 + 2 = 6 clocks      fewer neurons, but slower!
2 inputs, 100 neurons:   2 + 2 = 4 clocks      many neurons, but not slower
```

**Question:** How can 100 neurons be as fast as 4?
**Answer:** They all work at the same time, each with its own multiplier. You pay with *area* (100 multipliers) and not with *time*. This is the classic trade in hardware.

**Question:** Why copy the inputs into `x_reg`? They are already on `x_in`.
**Answer:** The layer needs them for several clocks, but the sender may change `x_in` right after the start clock. With the copy, the sender is free. Chapter 5 removes this copy on purpose, and the big training test does not even notice. A small test does.

**Question:** Why are the weights *ports* and not constants inside the layer?
**Answer:** `nn_top` connects constants to them, and `nn_trainer` connects registers that change during training. So the same `layer` works for both.

**Your turn 5.** A layer has 12 inputs and 10 neurons. How many clocks does it take, and how many multipliers does it use? Which weight index does neuron 3 use when `idx = 5`?

---

## 1.6 `nn_top` — fixed-weight inference

**Why it is here.** It is the smallest complete network. You can check every number by hand, and it shows how layers are chained.

This little network solves XOR exactly:

```
h0 = relu(x0 + x1)            counts the ones
h1 = relu(x0 + x1 - 1)        is positive only if both are one
y  = relu(h0 - 2*h1)          the count, but pulled down to 0 if both are one
```

**All four inputs, step by step:**

| x0 | x1 | h0 | h1 | h0 − 2·h1 | y | XOR? |
|---|---|---|---|---|---|---|
| 0 | 0 | 0 | relu(−1) = 0 | 0 | 0 | ✓ |
| 0 | 1 | 1 | 0 | 1 | 1 | ✓ |
| 1 | 0 | 1 | 0 | 1 | 1 | ✓ |
| 1 | 1 | 2 | 1 | 2 − 2 = 0 | 0 | ✓ |

**The same with hardware integers, for `(1, 1)`.** The weights are 1.0 = 16 and −2.0 = −32, and the bias of h1 is −1.0 = −16:

```
h0:  16*16 + 16*16             = 512      (512 + 8)/16 = 32.5 -> 32   (2.0)
h1:  16*16 + 16*16 - 16*16     = 256      (256 + 8)/16 = 16.5 -> 16   (1.0)
y:   32*16 + 16*(-32) = 512 - 512 = 0     ->  0                       (0.0)  correct
```

**Edge case: an input that is not 0 or 1.** Give it `(1, 0.5)`:

```
h0 = 1.5      h1 = 0.5      y = 1.5 - 2*0.5 = 0.5
```

The network does not complain. It computes the formula for any numbers. "0.5" is neither yes nor no, because the network was never made for this input.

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

This is a **done → start chain**. Each layer wakes up the next one, like runners who hand over a baton.

**Question:** What would happen if layer 2 used the same `start` as layer 1?
**Answer:** It would copy its inputs immediately, before layer 1 has finished. It would compute with old values, or with zeros after a reset.

**Latency:** (2 + 2) + (2 + 2) = **8 clocks**.

**Your turn 6.** Compute `h0`, `h1` and `y` for the input `(0.5, 0.5)`.

---

## 1.7 `nn_trainer` — trainable network of any depth

This is the heart of the project. It contains a forward network like `nn_top`, plus everything needed to learn.

### Generics

A **generic** is a setting that is fixed when the hardware is built, like an argument of a Python constructor.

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
- `wm` holds the master weights, and `WB` is `w_base`. `wq` holds the rounded copies.
- `xin` is the input of the layer: the port `x_in` for layer 0, and the outputs of the layer before for all others.
- `acts` stores every value of every level, because learning needs all of them later. `AB` is `a_base`, the starting points.

**Three masters, rounded for the forward pass.** `to_data` divides by 256, because Q4.12 has 8 more fraction bits than Q4.4:

```
W0  =  2048 (0.5)       (2048 + 128)/256  =  8.5   ->  8     exactly 0.5
W1  =  1638 (0.3999)    (1638 + 128)/256  =  6.9   ->  6     0.375: a little too small
W2  = -1843 (-0.45)     (-1843 + 128)/256 = -6.7   -> -7     -0.4375
```

**Following `acts` for our example.** It holds `(16, 16, 16, 3, 5, 13, 9)`. The bases `(0, 2, 6)` tell us: places 0–1 are the inputs, places 2–5 are the hidden values, and place 6 is the output.

**Question:** Why does the FSM not need to know how many layers there are?
**Answer:** It only starts layer 0 and waits for the last `done`. The chain does the rest. So the same code works for any depth.

### The learning part, in simple words

You only need the idea here. Chapter 3 derives the formulas.

1. **How wrong is the output?** `y − t = 0.5625 − 0`. This error is called a **delta**.
2. **Who is to blame?** Send the delta backwards. A hidden neuron with a big weight to the output gets more blame. This is **back-propagation** (*backprop*).
3. **Fix it.** Move each weight a little against its blame. Doing this after every sample is called **SGD** (*stochastic gradient descent*).

Think of a team that made a mistake. First you measure the mistake. Then you ask how much each person contributed. Then each person changes a little, and those who contributed more change more.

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

**Question:** Why is there only one multiplier for learning?
**Answer:** With one multiplier per parameter, XOR would need 17, but the SEG7 network (7-12-10) would need 226. Sharing one is slower, but it stays small for every network size.

**Question:** The forward pass has one multiplier per neuron. Why not share there too?
**Answer:** You could. But the forward pass is used more often: it also runs in every inference. So this design spends more hardware there.

### Addresses without multiplication

**The problem.** The rule `w_base + k*N_in + j` contains a multiplication, and we do not want to spend hardware on finding addresses. The solution is a register, `w_addr`, that only ever *adds*. It is like walking through an array with a pointer.

Three cases in 2-8-8-1, layer 1, which starts at 16:

```
UPD, along a row:        16, 17, 18, 19, ...        add 1: next input, same neuron
BP_ACC, down a column:   16, 24, 32, 40, ...        add 8 = N_in: same input, next neuron
new layer:               load 0 from the table WB   no calculation at all
```

### Latency

**Why count it?** The clock count tells you how long training takes, and it is an easy way to find bugs: if the number is wrong, something in the control is wrong.

**Tiny example: 2-4-1.** Here `N[0] = 2`, `N[1] = 4`, `N[2] = 1`:

```
forward     (2 + 2) + (4 + 2)              = 10
out delta   1 output                       =  1
hidden      4 hidden neurons x (1 + 1)     =  8
update      1 x (4 + 1)  +  4 x (2 + 1)    = 17
finish                                     =  1
                                     total = 37 clocks
```

**The rule** (`Σ` means "add up over all layers `l`", and `L` is the number of layers):

```
forward    Σ_l (N[l] + 2)
out delta  N_L
hidden     Σ_{l=1..L-1} N[l] · (N[l+1] + 1)
update     Σ_l N[l+1] · (N[l] + 1)
finish     1                      inference only: forward + 1
```

**Harder example: 2-8-8-1.**

```
forward     (2+2) + (8+2) + (8+2)                              =  24
out delta   1                                                  =   1
hidden      8 x (1 + 1)  +  8 x (8 + 1)     = 16 + 72          =  88
update      8 x (2+1)  +  8 x (8+1)  +  1 x (8+1) = 24 + 72 + 9 = 105
finish                                                         =   1
                                                         total = 219 clocks
```

**Edge case: 2-1, no hidden level.**

```
forward 4  +  out delta 1  +  hidden 0  +  update 1 x (2+1) = 3  +  finish 1   =  9 clocks
```

Nobody is hidden, so nobody needs blame, and that part is 0.

| Topology | Training step | Inference |
|---|---|---|
| 2-4-1 | 37 | 11 |
| 2-6-3 | 79 | 13 |
| 2-8-8-1 | 219 | 25 |
| 3-8-8-1 | 228 | 26 |
| 7-12-10 | 392 | 24 |

The test bench measures these numbers, and they match the formula.

> **Careful with "latency".** The code counts in two slightly different ways. For `neuron` and `layer`, N + 2 ends in the clock where `done` *is* high. For `nn_trainer`, 37 ends at the edge that *makes* `done` high, so you read `done = '1'` in clock 38. Chapter 2 shows both on a timeline.

**Question:** Training takes 37 clocks and inference takes 11. Where does the difference come from?
**Answer:** The forward pass (10) and the finish clock (1) are in both. Learning adds the other 26: 1 for the output delta, 8 for the hidden deltas, and 17 for the 17 parameters, one clock each.

**Your turn 7.** Compute the training latency of a 3-4-1 network.

---

## 1.8 `nn_autotrain` — the FPGA trains itself

**Why we need it.** `nn_trainer` needs somebody to hand it samples and to decide when to stop. In simulation the test bench does this. In a real chip there is no test bench. `nn_autotrain` does this job in hardware. It has a **ROM** (*read-only memory*) with all samples and a small FSM, the **sequencer**.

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

`GOAL` is the number of correct samples we want, and `ERR_TOL` is the largest error we allow.

**Three epochs scored (XOR, `GOAL` = 4, `ERR_TOL` = 4):**

```
epoch 1:   answers  8  7  8  7     2 correct, largest error 9    -> continue
epoch 8:   answers  7  8  9  5     4 correct, largest error 8    -> continue: not sure enough
epoch 22:  answers  4 15 15  1     4 correct, largest error 4    -> both conditions met: stop
```

The targets are 0, 16, 16, 0. An answer counts as "1" if it is at least 8 (0.5).

**Question:** Why is there a separate evaluation pass? The training pass also computes answers.
**Answer:** During training the weights change after every sample. A score taken there would mix answers from four different networks. The second pass scores *one* finished network.

**Question:** What happens if the network never learns?
**Answer:** After `MAX_EPOCHS` the sequencer stops anyway. Then `finished` is `'1'` but `converged` is `'0'`. Without this limit, the chip could run forever.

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

The ROM position is again a register that only adds: `x_base <= x_base + NI`. For XOR it goes 0, 2, 4, 6.

### How long does a run take?

**Tiny example: XOR.** Count one epoch:

```
training pass     4 samples x (37 + 2) = 156
evaluation pass   4 samples x (11 + 2) =  52
S_CHECK                                =   1
                             one epoch = 209 clocks
22 epochs x 209 + 1 = 4599 clocks          (measured in simulation: 4599)
```

The `+ 2` per sample is the handshake: one clock to see `done`, and one to issue the next start.

**The rule:**

```
clocks per run = epochs · ( N_samples·(T_train + 2) + N_samples·(T_infer + 2) + 1 ) + 1
```

(Read `T_train` as 37 and `T_infer` as 11 for XOR. The `1` inside the brackets is `S_CHECK`. The `1` at the end is the clock in which you can first see `finished = '1'`.)

**Harder example: PARITY3** (network 3-8-8-1, 8 samples, 20 epochs):

```
one epoch   8 x (228 + 2)  +  8 x (26 + 2)  +  1  =  1840 + 224 + 1  =  2065
whole run   20 x 2065 + 1                         =  41301 clocks        (measured: 41301)
```

**Edge case: XOR that never converges.** It stops after 3000 epochs: 3000 × 209 + 1 = **627 001 clocks**.

**Question:** How long is that in seconds?
**Answer:** At 100 MHz (100 million clocks per second), one clock is 10 ns. XOR needs 4599 × 10 ns = 46 µs. This speed is an assumption. Nobody has checked yet that the design really reaches 100 MHz.

---

## 1.9 `nn_train_top` — synthesis top

**Synthesis** turns VHDL into real FPGA hardware. `nn_train_top` is the outer shell for this. It has one main setting, `DATASET`, and takes everything else from `datasets_pkg`:

```vhdl
constant SIZES : integer_vector := ds_layers(DATASET);
...
W_INIT  => ds_w_init(DATASET),
X_ROM   => ds_x(DATASET),
```

**Question:** Why do the weights not leave the chip?
**Answer:** Even XOR has 17 parameters of 16 bits. That is 272 wires, and a board does not have so many pins to spare. SEG7 would need 226 × 16 = 3616.

**Question:** Then how do I see that it worked?
**Answer:** The outputs `training`, `finished` and `converged` can drive LEDs. After training, you put an input on `q_x`, pulse `q_start`, and read the answer on `q_y`. `epoch` leaves as a 16-bit number, so you can show it or send it over a UART (serial port).

## 1.10 What it costs in hardware

- **Multipliers:** one per neuron and one for backprop. XOR: 5 + 1 = **6**. PARITY3: 17 + 1 = **18**. SEG7: 22 + 1 = **23**.
- **Weights:** they live in flip-flops. XOR: 17 × 16 = 272 flip-flops.
- **ROMs:** the sigmoid table (one per sigmoid neuron) and the sample memory.
- **Checked:** `make synth` completes for `nn_top`, and for `nn_train_top` with XOR, PARITY3 and SEG7. Vivado was not available, so there are no real utilisation numbers.

**Question:** Why flip-flops, and not a block RAM (a ready-made memory block in the FPGA)?
**Answer:** A layer reads one weight for *each* of its neurons in the same clock. A block RAM gives only one or two words per clock. Flip-flops can all be read at once. This is fine for hundreds of parameters, but not for thousands. [Chapter 6](06-extending.md) explains how to change it.

---

## 1.11 All blocks in one sentence each

Before the big example, check that each line makes sense to you. If one does not, go back to its section.

| Block | One sentence |
|---|---|
| `mac_unit` | Adds one product per clock to a running sum |
| `activation_*` | Bends the sum: cut at 0, or squeeze into 0…1 |
| `neuron` | MAC + bias + rounding + activation |
| `layer` | Many neurons, same inputs, same time |
| `nn_top` | Two layers with fixed weights |
| `nn_trainer` | Any number of layers, plus learning |
| `nn_autotrain` | The trainer, plus samples and a stop rule |
| `nn_train_top` | The shell with few pins |

---

## 1.12 Full worked example: from input to answer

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

- `saturate`, `round_shift` and `to_data` are the functions of `nn_pkg`. `>> n` divides by 2ⁿ and rounds down;
- `neuron` is `neuron.vhd`, and its loop is `mac_unit.vhd`;
- `forward` is the `g_layer` chain in `nn_trainer.vhd`. `wi` and `bi` play the role of `w_base` and `b_base`.

**Question:** All four answers are near 8 (0.5). Is that a coincidence?
**Answer:** No. With small random weights, `z` is near 0, and the sigmoid of 0 is 0.5. An untrained network says "I do not know" to everything.

To test the real blocks, run `make tb_neuron`, `make tb_layer` and `make tb_nn_top`. Each one must print `PASS`.

---

## 1.13 Common mistakes

| Mistake | Why it is wrong | Correct |
|---|---|---|
| Mixing up *layer* and *level* | 2-4-1 has 3 levels but 2 layers | Levels are values, layers are neurons |
| Adding the bias without `× 16` | The sum is Q.8, the bias is Q4.4 | Bring both to the same format first |
| Expecting `acc` to change in the same clock | A register changes only after the clock edge | Look one clock later |
| Thinking a `generate` loop takes time | It makes copies of hardware | All copies work in parallel |
| Changing `x_in` *before* the start clock ends | It is read at that edge | Hold it during the start clock. Afterwards it may change. |
| Pulsing `start` while `busy = '1'` | The FSM looks at `start` only in `IDLE`, so the pulse is lost | Wait for `done` |

## 1.14 Summary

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

## 1.15 Exercises

1. Write 0.75 and −1.5 as Q4.4 integers. Which bits does −1.5 have?
2. Compute hidden neuron 0 for `x = (0, 1)`. Its weights are 8 and 6, and its bias is 2.
3. How many weights and biases does a 3-5-2 network have? What are `w_base` and `b_base`?
4. How long does a layer with 7 inputs and 12 neurons take?
5. Compute the training latency of a 3-5-2 network.
6. The input is `(1, 0)`. Compute all hidden values and `y` by hand.

### Solutions to "Your turn"

1. 0.75 × 16 = **12**. −2.25 × 16 = **−36**. 0.1 × 16 = 1.6 → **2** (= 0.125, so the error is 0.025). Product: 12 × 32 = 384, and 384/16 = **24** = 1.5. ✓
2. For `(16, 16)`: 160 − 96 = 64, plus 16 = 80, plus 8 = 88, and 88/16 = 5.5 → **5**. For `(0, 16)`: −96 + 16 = −80, plus 8 = −72, and −72/16 = −4.5 → −5 → ReLU **0**.
3. **3 levels, 2 layers**, 7·12 + 12·10 = 84 + 120 = **204 weights**, 12 + 10 = **22 biases**.
4. Layer 0 has 2·6 = 12 weights and 6 biases. So `w_base = (0, 12)` and `b_base = (0, 6)`. The index is 12 + 2·6 + 4 = **28**.
5. 12 + 2 = **14 clocks**, and **10 multipliers**. The index is 3·12 + 5 = **41**.
6. h0 = 0.5 + 0.5 = **1.0**. h1 = relu(1 − 1) = **0**. y = 1.0 − 0 = **1.0**. The network thinks that two halves are the same as "exactly one".
7. Forward (3+2) + (4+2) = 11. Out delta 1. Hidden 4·(1+1) = 8. Update 1·(4+1) + 4·(3+1) = 21. Finish 1. Total **42 clocks**. You will meet this network again in chapter 4.

### Solutions to the exercises

1. 0.75 × 16 = **12**. −1.5 × 16 = **−24**, with the bits `1110 1000`.
2. `0·8 + 16·6 = 96`. Plus `2·16` = 128. `(128 + 8)/16 = 8.5` → **8** (0.5).
3. Weights: 3·5 + 5·2 = **25**. Biases: 5 + 2 = **7**. `w_base = (0, 15)`, `b_base = (0, 5)`.
4. 7 + 2 = **9 clocks**. The 12 neurons work in parallel.
5. Forward (3+2) + (5+2) = 12. Out delta 2. Hidden 5·(2+1) = 15. Update 5·(3+1) + 2·(5+1) = 32. Finish 1. Total: **62 clocks**.
6. Hidden: neuron 0: 128 + 32 = 160 → 10.5 → 10. Neuron 1: −112 + 16 = −96 → −5.5 → −6 → ReLU 0. Neuron 2: 160 + 16 = 176 → 11.5 → 11. Neuron 3: 80 − 32 = 48 → 3.5 → 3. Output: 70 + 0 + 66 − 15 = 121 → 129/16 = 8.06 → 8, and LUT[8] = **10** (0.625). `play1.py` prints the same.

**Next:** [chapter 2](02-execution-flow.md) puts these blocks on a timeline and follows them clock by clock.
