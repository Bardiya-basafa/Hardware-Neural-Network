# 2. Execution and data flow: the road map

In [chapter 1](01-architecture.md) you met the blocks. Now we press "play".

This chapter follows one run from the command you type to the final `PASS`. Then it zooms in, level by level, until you see one single multiplication in one single clock. Each step names the source line that does it, as `file:line`.

**After this chapter you can:**

- say which state the hardware is in at any clock of a training step;
- read a waveform of `nn_trainer` without getting lost;
- predict how long any network takes.

**You need from chapter 1:** neuron, layer, level, Q4.4, the done → start chain, and the 2-4-1 example.

---

## 2.0 The big picture

Think of a map with a zoom button:

```
LEVEL 0  tools         make ─► ghdl -a ─► ghdl --elab-run ─► simulator ─► PASS/FAIL
LEVEL 1  test bench    reset ─► epochs { train all samples ─► evaluate all ─► converged? } ─► finish
LEVEL 2  one sample    start ─► FWD ─► OUT_DELTA ─► BP_ACC/BP_MUL ─► UPD ─► FINISH ─► done
LEVEL 3  forward pass  layer 0 ─► layer 1 ─► ...
LEVEL 4  one layer     copy x ─► one input per clock into all neurons ─► bias, round, activate ─► done
LEVEL 5  one clock     choose two numbers ─► multiply ─► store the result
```

Here are real numbers for XOR at each level, so you can feel the sizes:

| Level | One unit | Time |
|---|---|---|
| 1 | The whole training: 22 epochs, 88 training steps | About 4600 clocks |
| 1 | One epoch: 4 training steps and 4 evaluations | About 200 clocks |
| 2 | One training step | 37 clocks |
| 3 | One forward pass | 10 clocks |
| 4 | Layer 0 (2 inputs) | 4 clocks |
| 5 | One multiplication | 1 clock |

The complete run as a flow chart:

```mermaid
flowchart TD
  A(["you: make train DS=XOR"]) --> B["ghdl -a: compile every .vhd<br/>(packages first)"]
  B --> C["ghdl --elab-run tb_nn_trainer -gDATASET=XOR"]
  C --> D["ELABORATION<br/>build the circuit: 2 layers, 5 neurons"]
  D --> E["SIMULATION starts at 0 ns"]
  E --> F["test bench: reset, measure latency, reset again"]
  F --> G{"epoch loop<br/>e = 1 .. 3000"}
  G --> H["training pass: 4 samples, train=1"]
  H --> I["nn_trainer: forward, backprop, update<br/>(37 clocks per sample)"]
  I --> J["test bench: a software model does the same step,<br/>all 17 parameters are compared bit by bit"]
  J --> H
  H -->|"all samples done"| K["evaluation pass: 4 samples, train=0"]
  K --> L["score: n_correct, max_err"]
  L --> M{"4 of 4 correct and<br/>max error <= 0.25?"}
  M -->|"no"| G
  M -->|"yes, in epoch 22"| N["print predictions, report PASS"]
  G -->|"out of epochs"| O["report FAIL"]
  N --> P(["std.env.finish: simulation ends"])
  O --> P
```

---

## 2.1 Level 0: where everything starts (tools)

You type one command:

```sh
make train DS=XOR
```

`make` is a program that runs commands from a recipe file, the `Makefile`. **GHDL** is the VHDL simulator. This happens:

| Step | What happens | Where |
|---|---|---|
| 1 | `make` finds the rule `train` | `Makefile` (`train:`) |
| 2 | `ghdl -a` **analyses** (compiles) every file | `Makefile` (`build/.analyzed:`) |
| 3 | `ghdl --elab-run … tb_nn_trainer -gDATASET=XOR` **elaborates** (builds) the circuit and runs it | `Makefile` (`train:`) |

**The order in step 2 matters.** A file can only use things that are already compiled, like a Python import. So it goes bottom-up:

```
nn_pkg ─► datasets_pkg, weights_pkg ─► mac_unit, activations ─► neuron ─► layer
       ─► nn_top, nn_trainer ─► nn_autotrain ─► nn_train_top ─► tb_ref_pkg ─► test benches
```

If `neuron.vhd` came before `mac_unit.vhd`, GHDL would report that `mac_unit` does not exist.

**Three details:**

- `--std=08` selects VHDL-2008. The code needs it.
- `-gDATASET=XOR` sets the generic `DATASET` from the command line, without editing a file.
- `--ieee-asserts=disable-at-0` hides warnings at time 0. Before reset, some signals are `'U'` ("uninitialised"), and that is normal at this moment.

ModelSim (`sim/modelsim.do`) and Vivado (`sim/vivado.tcl`) do the same three steps: compile, elaborate, run.

## 2.2 Elaboration: what exists before time 0

**Elaboration** builds the circuit before the clock starts. It is like a constructor in Python: `__init__` runs once, and then the object lives.

For XOR, this is built, step by step:

1. **The test bench asks for the dataset** (`tb/tb_nn_trainer.vhd:42-62`):
   ```
   SIZES = ds_layers("XOR") = (2, 4, 1)
   X_ALL = the 4 inputs     T_ALL = the 4 targets
   W0, B0 = initial weights and biases      LR = 1      EPOCHS = 3000
   ```
2. **`nn_trainer` computes its tables** (`nn_trainer.vhd:85-95`):

   | Constant | Value | Meaning |
   |---|---|---|
   | `NL` | 2 | Number of layers |
   | `N_W`, `N_B` | 12, 5 | Weights, biases |
   | `WB` | (0, 8) | First weight of each layer |
   | `BB` | (0, 4) | First bias (and first delta) of each layer |
   | `AB` | (0, 2, 6) | First value of each level |

3. **The loop `g_layer` creates the layers** (`nn_trainer.vhd:175`). `act_of` (`nn_trainer.vhd:102`) chooses the activation:
   ```
   g_layer(0): layer 2→4, ReLU
   g_layer(1): layer 4→1, Sigmoid
   ```
4. **Each layer creates its neurons** (`layer.vhd:72`). Each neuron contains one MAC and one activation (`neuron.vhd:57-79`).
5. **The registers get their start values:** `wm = W_INIT` and `bm = B_INIT`.

Now the harder example, PARITY3. Its topology is (3, 8, 8, 1). It becomes 3 layers with 8 + 8 + 1 = 17 neurons, so 17 MACs, one backprop multiplier, and 96 + 17 = 113 parameter registers. No VHDL file changed. Only the generic did.

## 2.3 Level 1: the test-bench process (`tb/tb_nn_trainer.vhd`)

A **test bench** is VHDL that plays the outside world. It creates the clock, feeds inputs and checks outputs. This one has two parallel parts:

```vhdl
clk <= not clk after T / 2 when running;      -- T = 10 ns: one clock is 10 ns
```

This line flips the clock every 5 ns, until `running` becomes false. The second part is the main process (`tb/tb_nn_trainer.vhd:126`):

| Step | What happens | Line |
|---|---|---|
| 1 | Print the dataset summary. `rst = '1'`. | `:157` |
| 2 | Wait a few clocks, then release reset | `:160-163` |
| 3 | **Measure latency:** one inference and one training step on sample 0 | `:165-178` |
| 4 | Reset again, because step 3 changed the weights. Reset the software model too. | `:179-185` |
| 5 | **Epoch loop** | `:187` |
| 5a | Training pass: `run_sample(s, '1')` for every sample | `:190-191` |
| 5b | After each step: do the same step in software (`ref_train_step`) and compare every weight | `:193-194` |
| 5c | Evaluation pass: `run_sample(s, '0')`, then score | `:199-206` |
| 5d | Put the score on signals, so you see it in the waveform | `:207-209` |
| 5e | Good enough? Then leave the loop | `:216` |
| 6 | Print the predictions (at most 10 samples) | `:226` |
| 7 | Report PASS or FAIL | `:233-243` |
| 8 | Stop the clock and end the simulation | `:244-245` |

The procedure `run_sample` (`:134`) is how the epoch loop talks to the hardware:

```vhdl
x_in  <= x_of(s);
t_in  <= t_of(s);
train <= tr;
start <= '1';
wait until rising_edge(clk);                  -- the trainer reads the inputs HERE
start <= '0';
wait until rising_edge(clk) and done = '1';   -- the weights are already updated
```

```
clk    ‾‾\__/‾‾\__/‾‾\__/‾‾ ...  /‾‾\__/‾‾\__/‾‾
start  ___/‾‾‾‾‾\__________ ...  _______________
x_in   ───<(1,1)>────────── ...
done   ____________________ ...  ____/‾‾‾‾‾\____
          ▲ edge 0                         ▲ edge 38: done is seen
          trainer reads x_in, t_in, train
```

Why must `start` go back to `'0'`? If it stayed high, the trainer would begin the same sample again as soon as it is idle.

**What you see for XOR:**

```
latency of one inference: 11 clocks
latency of one training step: 37 clocks
epoch 1: correct 2/4, max|y-t| = 5.625e-1, sum|y-t| = 2.0
converged after 22 epochs (88 training steps): correct 4/4, max|y-t| = 2.5e-1
x = 0.0 0.0  ->  y = 2.5e-1   (target 0.0)
x = 0.0 1.0  ->  y = 9.375e-1   (target 1.0)
x = 1.0 0.0  ->  y = 9.375e-1   (target 1.0)
x = 1.0 1.0  ->  y = 6.25e-2   (target 0.0)
tb_nn_trainer(XOR): PASS (every weight update matched the reference model)
```

88 training steps = 22 epochs × 4 samples.

---

## 2.4 Level 2: one sample inside `nn_trainer`

Now we go inside the trainer. It is controlled by one FSM with seven states:

```mermaid
stateDiagram-v2
  [*] --> IDLE
  IDLE --> FWD: start = 1 (copy x, t, train)
  FWD --> OUT_DELTA: last layer done, train = 1
  FWD --> FINISH: last layer done, train = 0
  OUT_DELTA --> OUT_DELTA: next output k
  OUT_DELTA --> BP_ACC: all outputs, hidden layers exist
  OUT_DELTA --> UPD: all outputs, single-layer net
  BP_ACC --> BP_ACC: next k (sum over the layer above)
  BP_ACC --> BP_MUL: sum complete
  BP_MUL --> BP_ACC: next j, or next layer down
  BP_MUL --> UPD: deltas of layer 0 done
  UPD --> UPD: next weight / bias / layer
  UPD --> FINISH: layer 0 bias done
  FINISH --> IDLE: done = 1
```

### The states in plain words

Three counters remember the position:

| Counter | Counts | Example |
|---|---|---|
| `l_cnt` (l) | The layer | 1 = the output layer of 2-4-1 |
| `k_cnt` (k) | The neuron in that layer (its output side) | 0 |
| `j_cnt` (j) | The input of that layer. In `UPD`, one step past the last input means "the bias". | 0…3, then 4 = bias |

| State | In plain words | Code |
|---|---|---|
| `IDLE` | Wait. On `start`, copy the sample. Layer 0 starts in the **same** clock (`nn_trainer.vhd:172`). | `nn_trainer.vhd:281` |
| `FWD` | Wait until the last layer is done | `nn_trainer.vhd:290` |
| `OUT_DELTA` | How wrong is output k? | `nn_trainer.vhd:302` |
| `BP_ACC` | Collect the blame for hidden neuron j, one term per clock | `nn_trainer.vhd:320` |
| `BP_MUL` | Multiply the collected blame by the slope. Store it as a delta. | `nn_trainer.vhd:331` |
| `UPD` | Correct one weight or one bias per clock | `nn_trainer.vhd:353` |
| `FINISH` | Raise `done` for one clock | `nn_trainer.vhd:374` |

As Python loops, everything after the forward pass looks like this. Each comment marks what costs one clock:

```python
for k in outputs:                                 # OUT_DELTA
    d[last][k] = (y[k] - t[k]) * slope_out        #   1 clock

for l in reversed(range(1, n_layers)):            # from the top layer down
    for j in range(size[l]):
        bacc = 0
        for k in range(size[l + 1]):              # BP_ACC
            bacc += W[l][k][j] * d[l][k]          #   1 clock
        d[l - 1][j] = bacc * slope(a[l][j])       # BP_MUL: 1 clock

for l in reversed(range(n_layers)):               # UPD
    for k in range(size[l + 1]):
        for j in range(size[l]):
            W[l][k][j] -= lr * d[l][k] * a[l][j]  #   1 clock
        B[l][k] -= lr * d[l][k]                   #   1 clock
```

**Why this order?** All deltas are computed before any weight changes. Suppose we changed the output weights first. Then the hidden blame would be computed with the *new* weights, although the *old* ones made the mistake. The result would no longer be the correct gradient (chapter 3).

### The complete timeline for our example

This is a real trace: XOR, `x = (1, 1)`, `t = 0`, initial weights.

**How I count clocks:** clock 0 is the one where the trainer sees `start = '1'`. "Clock n" shows the values just before rising edge n, so it shows what that edge will use.

```
clock    0      1 ......... 10     11          12 ............. 19     20 ... 24     25 ... 36     37       38
state    IDLE   FWD                OUT_DELTA   BP_ACC / BP_MUL  x4     UPD layer 1   UPD layer 0   FINISH   IDLE
                layer 0   layer 1  y - t       4 hidden neurons        4 w + 1 b     8 w + 4 b
                                                                                                            done=1
length   -      10 clocks          1           8                       5             12            1
```

Check the sum: 10 + 1 + 8 + 5 + 12 + 1 = **37** ✓

Here is every multiplication of the learning part. `prod` is `mul_a × mul_b`:

| Clock | State | l k j | `mul_a` | `mul_b` | `prod` | What it is |
|---|---|---|---|---|---|---|
| 11 | `OUT_DELTA` | 1 0 0 | 9 | 256 | 2304 | (y − t) × 1.0 |
| 12 | `BP_ACC` | 1 0 0 | 1843 | 144 | 265392 | output weight 0 × output delta |
| 13 | `BP_MUL` | 1 0 0 | 65 | 256 | 16640 | blame × slope → delta of hidden 0 |
| 14 | `BP_ACC` | 1 0 1 | −1638 | 144 | −235872 | output weight 1 × output delta |
| 15 | `BP_MUL` | 1 0 1 | −58 | 256 | −14848 | → delta of hidden 1 |
| 16 | `BP_ACC` | 1 0 2 | 1434 | 144 | 206496 | |
| 17 | `BP_MUL` | 1 0 2 | 50 | 256 | 12800 | → delta of hidden 2 |
| 18 | `BP_ACC` | 1 0 3 | −1229 | 144 | −176976 | |
| 19 | `BP_MUL` | 1 0 3 | −43 | 256 | −11008 | → delta of hidden 3 |
| 20 | `UPD` | 1 0 0 | 144 | 16 | 2304 | output delta × h0: changes `wm(8)` |
| 21 | `UPD` | 1 0 1 | 144 | 3 | 432 | × h1: `wm(9)` |
| 22 | `UPD` | 1 0 2 | 144 | 5 | 720 | × h2: `wm(10)` |
| 23 | `UPD` | 1 0 3 | 144 | 13 | 1872 | × h3: `wm(11)` |
| 24 | `UPD` | 1 0 4 | 144 | 16 | 2304 | × 1.0: the output bias `bm(4)` |
| 25 | `UPD` | 0 0 0 | 65 | 16 | 1040 | hidden delta 0 × x0: `wm(0)` |
| 26 | `UPD` | 0 0 1 | 65 | 16 | 1040 | × x1: `wm(1)` |
| 27 | `UPD` | 0 0 2 | 65 | 16 | 1040 | × 1.0: `bm(0)` |
| 28–30 | `UPD` | 0 1 · | −58 | 16 | −928 | hidden neuron 1: 2 weights, 1 bias |
| 31–33 | `UPD` | 0 2 · | 50 | 16 | 800 | hidden neuron 2 |
| 34–36 | `UPD` | 0 3 · | −43 | 16 | −688 | hidden neuron 3 |

Look at clocks 21 and 20. The inputs were 3 and 16, so the change of `wm(9)` is much smaller. **A weight whose input was small did little harm, so it changes little.** That is the whole spirit of training.

You do not need to know yet *why* 1843 × 144 is the right product. Chapter 3 explains it. Here, just see *when* it happens.

**Two ways to count "latency".** The number 37 ends at edge 37, where `FINISH` sets `done`. `done` is a register, so you *see* it high in clock 38. The test bench prints 37 because it measures up to the moment `done` rises.

### A harder example: PARITY3 (3-8-8-1)

Now there are two hidden layers, so the blame travels down twice:

| Phase | Calculation | Clocks |
|---|---|---|
| Forward | (3+2) + (8+2) + (8+2) | 25 |
| `OUT_DELTA` | 1 output | 1 |
| Blame through layer 2 | 8 neurons × (1 + 1) | 16 |
| Blame through layer 1 | 8 neurons × (**8** + 1) | 72 |
| `UPD` | 1·9 + 8·9 + 8·4 | 113 |
| `FINISH` | | 1 |
| **Total** | | **228** |

Why 72 the second time? A neuron in the lower hidden layer feeds *eight* neurons above it, so it collects eight terms of blame. In 2-4-1, each hidden neuron feeds only one output, so there is one term.

The general formula is in [chapter 1](01-architecture.md#17-nn_trainer--trainable-network-of-any-depth).

**Your turn.** How many clocks does the update of a 2-6-3 network take? (Answer: 3·(6+1) + 6·(2+1) = 21 + 18 = **39**.)

---

## 2.5 Level 3–4: the forward pass

Now zoom into clocks 0 to 10. `lstart` is the vector of start signals:

- `lstart(0)` starts layer 0;
- `lstart(1)` is the done of layer 0 **and** the start of layer 1;
- `lstart(2)` is the done of the last layer.

```
clock     0       1       2       3       4       5       6       7       8       9       10
lstart    100     000     000     000     010     000     000     000     000     000     001
layer 0   start   idx=0   idx=1   finish  done
layer 1                                   start   idx=0   idx=1   idx=2   idx=3   finish  done
```

Clock 4 is the last clock of layer 0 and the first clock of layer 1. No clock is lost between them.

The same clocks with the numbers inside the neurons:

```
hidden neuron 0 (weights 8, 6, bias 2)        output neuron (weights 7, -6, 6, -5, bias 0)
clock  x_in  w_in   acc                       clock  x_in  w_in   acc
  1     16     8      0                         5     16     7      0
  2     16     6    128                         6      3    -6    112
  3      -     -    224  -> y = 16              7      5     6     94
  4    done = 1, y_out = 16                     8     13    -5    124
                                                9      -     -     59  -> z = 4, y = LUT[4] = 9
                                               10    done = 1, y_out = 9
```

Follow the right side: 112, then 112 − 18 = 94, then 94 + 30 = 124, then 124 − 65 = 59. ✓

Now the general picture for a layer with N inputs. The layer FSM and the neuron FSM run side by side:

```
clock      0            1           2          ...  N            N+1               N+2
layer FSM  IDLE         RUN idx=0   RUN idx=1       RUN idx=N-1  WAIT_DONE         WAIT_DONE -> IDLE
           copy x_in
neuron     IDLE: clear  ACCUM       ACCUM           ACCUM        FINISH:           done = 1
           acc          add x0*w0   add x1*w1       add last     store y_out       y_out valid
```

Where this is in the code:

- `x_valid` and `x_last` come from the layer FSM (`layer.vhd:65-66`).
- Each neuron picks its weight `w_in(j·N + idx)` (`layer.vhd:73`).
- `output_stage` (`nn_pkg.vhd:114`) adds the bias, rounds and saturates.
- The activation works in the same clock, without a register (`neuron.vhd:70-78`).
- The layers are chained in `nn_trainer.vhd:191-194`.

**Why no central controller?** The trainer FSM simply waits in `FWD` for `lstart(NL)`. It does not know how many layers there are, or how long they take. So the same FSM works for every topology.

---

## 2.6 Level 5: one clock of back-propagation

Now the smallest level: clocks 12 and 13 of the table above. We compute the delta of hidden neuron 0.

**Clock 12, state `BP_ACC`** (l = 1, k = 0, j = 0, `w_addr = 8`)

```
 wm(8) = 1843 ──►┐
                 ├─►( × )──► prod = 265392 ──►( + )──►[ bacc ]
 d(4)  =  144 ──►┘                              ▲
                                       old bacc = 0
```

1. The mux (`nn_trainer.vhd:228`) sees the state `BP_ACC` and selects the operands:
   ```vhdl
   when BP_ACC =>
     if w_addr < N_W then
       mul_a <= wm(w_addr);
     end if;
     mul_b <= d_k;
   ```
2. The multiplier (`nn_trainer.vhd:258`) is one line, used by all states: `prod <= mul_a * mul_b;`
3. At the rising edge, the FSM stores the sum (`nn_trainer.vhd:320`):
   ```vhdl
   bacc <= bacc + resize(prod, BACC_W);
   ```
   There is only one output neuron, so the sum is already complete. The next state is `BP_MUL`.

The check `if w_addr < N_W` protects against reading outside the array. In clock 24, after the last weight, `w_addr` is 12, but the last valid index is 11.

**Clock 13, state `BP_MUL`**

```
 bacc = 265392 ─►( /4096, round )─ 65 ─►┐
                                        ├─►( × )─ 16640 ─►( /256, round )─ 65 ─►[ d(0) ]
 h0 = 16 ─►( slope )─────────────  256 ─►┘
```

1. `265392 / 4096 = 64.79`, which rounds to 65.
2. `h0 = 16` is positive, so the ReLU slope is 1.0, stored as 256.
3. `65 × 256 = 16640`, and `16640 / 256 = 65`. At the edge, `d(0)` becomes 65.
4. At the same edge, `bacc` becomes 0, `j_cnt` becomes 1 and `w_addr` becomes 9. The FSM goes back to `BP_ACC` for hidden neuron 1.

**An important detail:** `bacc` is stored at the *end* of clock 12, so clock 13 can use it. If you look for 265392 in `bacc` during clock 12, you will find 0. `prod` has it already, `bacc` not yet.

---

## 2.7 Data flow: where every value lives

So far we followed time. Now we follow the data, with our example's numbers:

```mermaid
flowchart LR
  XS["x_in port<br/>(16,16)"] -->|"copied on start"| XL["x_lat<br/>= acts level 0"]
  XS -->|"layer 0 copies it too"| LAY["layer instances"]
  WM["wm / bm registers<br/>Q4.12: 2048, 1638, ..."] -->|"to_data()"| WQ["wq / bq wires<br/>Q4.4: 8, 6, ..."] --> LAY
  LAY -->|"y_out of each layer"| ACTS["acts<br/>16,16 / 16,3,5,13 / 9"]
  ACTS -->|"last level"| YO["y_out port<br/>9"]
  TS["t_in<br/>0"] -->|"copied"| TL["t_lat"]
  ACTS --> MUX{"operand mux"}
  TL --> MUX
  WM --> MUX
  DD["d, Q8.8<br/>65,-58,50,-43 / 144"] --> MUX
  ACTS --> DER["activation_deriv"] --> MUX
  MUX --> MUL["prod<br/>32 bit"]
  MUL -->|"BP_ACC"| BACC["bacc<br/>40 bit"] --> MUX
  MUL -->|"OUT_DELTA / BP_MUL"| DD
  MUL -->|"UPD: sgd_step"| WM
  WM -->|"w_out / b_out"| OUT["test bench /<br/>nn_autotrain"]
```

There is a loop: `wm → layers → acts → multiplier → wm`. **That loop is the learning.** Each turn makes the weights a little better.

| Value | Signal | Format | Written in | Read in |
|---|---|---|---|---|
| Input | `x_lat` = `acts` level 0 | Q4.4 | `IDLE` | `UPD` of layer 0 |
| Target | `t_lat` | Q4.4 | `IDLE` | `OUT_DELTA` |
| Neuron outputs | `acts` | Q4.4 | `FWD`, by the layers | Next layer, `OUT_DELTA`, `BP_MUL`, `UPD` |
| Master weights | `wm`, `bm` | Q4.12 | `UPD` | Forward pass (rounded), `BP_ACC` |
| Forward weights | `wq`, `bq` | Q4.4 | Wires, always equal to `to_data(wm)` | The layers |
| Deltas | `d` (same order as the biases) | Q8.8 | `OUT_DELTA`, `BP_MUL` | `BP_ACC`, `UPD` |
| Blame sum | `bacc` | Q.20, 40 bit | `BP_ACC` | `BP_MUL` |

**Why the copies `x_lat` and `t_lat`?** The sample is needed again at the end: `x` in clocks 25–36, `t` in clock 11. The outside world promised to hold it only in clock 0.

---

## 2.8 The self-training flow (`nn_autotrain`, `tb/tb_nn_autotrain.vhd`)

In section 2.3 the test bench ran the epoch loop. In a real FPGA there is no test bench. So `nn_autotrain` runs the same loop in hardware:

```mermaid
sequenceDiagram
  participant TB as tb_nn_autotrain
  participant AT as nn_autotrain (sequencer + ROM)
  participant TR as nn_trainer
  TB->>TB: train a software model (result: 22 epochs, final weights)
  TB->>AT: rst = 0, go pulse
  loop every epoch (22 times)
    loop sample s = 0..3 (training pass)
      AT->>TR: S_ISSUE: start, train=1, x and t from ROM
      TR-->>AT: done (weights updated)
    end
    loop sample s = 0..3 (evaluation pass)
      AT->>TR: S_ISSUE: start, train=0
      TR-->>AT: done, y_out
      AT->>AT: score: corr_cnt, err_max
    end
    AT->>AT: S_CHECK: converged? out of epochs? next epoch
  end
  AT-->>TB: finished = 1, converged = 1, epoch = 22
  TB->>TB: compare epoch, score and all weights with the software model
  loop every sample
    TB->>AT: q_start, q_x
    AT->>TR: start, train=0, x = q_x
    TR-->>AT: done
    AT-->>TB: q_done, q_y (compared too)
  end
  TB->>TB: PASS, std.env.finish
```

### Time for one sample

```
clock      0         1 ........ 37       38            39
sequencer  S_ISSUE   S_WAIT              S_WAIT        S_ISSUE (next sample)
           start=1                       sees done=1
trainer    IDLE      working ... FINISH  IDLE, done=1  IDLE, start again
```

From one `S_ISSUE` to the next: **39 clocks = 37 + 2**. An evaluation takes 11 + 2 = 13.

```
one epoch   4*39 + 4*13 + 1 (S_CHECK) = 209
22 epochs   22 * 209 + 1              = 4599 clocks     (simulation prints 4599)
```

### Where it is in the code

| What | Line |
|---|---|
| Read the sample from ROM | `nn_autotrain.vhd:106-107` |
| Choose: ROM sample or outside question | `nn_autotrain.vhd:110-113` |
| `S_IDLE`, `S_ISSUE`, `S_WAIT`, `S_CHECK` | `nn_autotrain.vhd:149`, `:168`, `:171`, `:202` |
| Test bench: software run | `tb/tb_nn_autotrain.vhd:110` |
| Test bench: `go`, wait for the end | `tb/tb_nn_autotrain.vhd:137`, `:141` |
| Test bench: questions | `tb/tb_nn_autotrain.vhd:155` |

This is a strong test. Hardware and software must stop in the *same epoch* with *identical weights*. One wrong rounding anywhere in 88 training steps would very probably show up.

## 2.9 Where it ends

| Run | It ends when | What you see |
|---|---|---|
| `tb_nn_trainer` | Converged, or out of epochs | `converged after 22 epochs`, predictions, `PASS` or `FAIL`, `simulation finished @…` |
| `tb_nn_autotrain` | `finished = '1'`, then checks and questions | `nn_autotrain: finished after 22 epochs, 4599 clocks`, `PASS` or `FAIL` |
| Real hardware (`nn_train_top`) | The sequencer is back in `S_IDLE` | `finished` and `converged` are high. Then the question port works. |
| One `start` pulse | State `FINISH` | `done` for one clock. The weights are already updated. |
| Unit test benches | All vectors checked | `tb_neuron: PASS (200 vectors)` |

## 2.10 Inference-only path (`nn_top`)

`nn_top` has no trainer and no central FSM. It is just two chained layers. For `x = (1, 1)`:

```
clock      0      1        2        3        4       5        6         7        8
layer 1    start  add      add      finish   done
                                             h = (32, 16)  = (2.0, 1.0)
layer 2                                      start   add      add       finish   done
                                                     32*16    16*(-32)           y = 0
```

The sum in layer 2 is 512 − 512 = 0, so `y = 0`. That is correct: 1 XOR 1 = 0. It takes **8 clocks**.

---

## 2.11 Full worked example: a clock counter

We now add time to the Python project. `play1.py` knew *what* is computed. `play2.py` also knows *when*. Save it as `build/play2.py`, next to `play1.py`:

```python
# play2.py - which state is nn_trainer in, clock by clock?
from collections import Counter
from play1 import SIZES, W, B, forward

def trainer_states(s, train=True):
    """One entry per clock, starting at clock 1."""
    n_layers = len(s) - 1
    for l in range(n_layers):                       # the done -> start chain
        yield from ["FWD"] * (s[l] + 2)
    if train:
        yield from ["OUT_DELTA"] * s[-1]
        for l in range(n_layers - 1, 0, -1):        # top layer down
            for j in range(s[l]):
                yield from ["BP_ACC"] * s[l + 1]
                yield "BP_MUL"
        for l in range(n_layers - 1, -1, -1):
            for k in range(s[l + 1]):
                yield from ["UPD"] * (s[l] + 1)     # weights + 1 bias
    yield "FINISH"

def autotrain_clocks(s, samples, epochs):
    train = len(list(trainer_states(s))) + 2
    infer = len(list(trainer_states(s, train=False))) + 2
    return epochs * (samples * train + samples * infer + 1) + 1

if __name__ == "__main__":
    states = list(trainer_states(SIZES))
    print("y =", forward(W, B, [16, 16])[2], "after", states.count("FWD"), "clocks")
    print("clocks 11..14:", states[10:14])
    print(dict(Counter(states)), "total", len(states))
    for s in ([2, 6, 3], [2, 8, 8, 1], [3, 8, 8, 1], [7, 12, 10]):
        print(s, len(list(trainer_states(s))), len(list(trainer_states(s, train=False))))
    print("XOR run:", autotrain_clocks(SIZES, 4, 22), "clocks")
```

Run `python3 build/play2.py`:

```
y = [9] after 10 clocks
clocks 11..14: ['OUT_DELTA', 'BP_ACC', 'BP_MUL', 'BP_ACC']
{'FWD': 10, 'OUT_DELTA': 1, 'BP_ACC': 4, 'BP_MUL': 4, 'UPD': 17, 'FINISH': 1} total 37
[2, 6, 3] 79 13
[2, 8, 8, 1] 219 25
[3, 8, 8, 1] 228 26
[7, 12, 10] 392 24
XOR run: 4599 clocks
```

Every number equals the one from the VHDL simulation. In Python, `yield` hands out one value at a time. Here, one `yield` is one clock.

To see the real thing, run `make train DS=XOR` and `make auto DS=XOR`. For a waveform, run `make wave TB=tb_nn_trainer DS=XOR` and open `build/tb_nn_trainer.ghw` in GTKWave. Look at `u_dut/state`, `lstart`, `prod` and `bacc`.

## 2.12 Common mistakes

| Mistake | What happens | Correct |
|---|---|---|
| Looking for a register's new value in the same clock | You see the old value and suspect a bug | Look one clock later |
| Looking at the *first* training step in the test bench | It is only the latency test, followed by a reset | The real run starts after the second reset |
| Keeping `start` high | The sample runs again and trains twice | Pulse it for exactly one clock |
| Updating weights before all deltas are ready | The hidden deltas use wrong weights | Backprop first, then `UPD` |
| Thinking that more neurons make the *forward* pass slower | Neurons in a layer work in parallel | Only the number of *inputs* costs time |
| Forgetting that training *does* slow down with more neurons | One multiplier handles every weight | Look at the `UPD` and hidden terms |

## 2.13 Summary

| Remember this | Detail |
|---|---|
| Order of a run | Analyse → elaborate → simulate |
| One epoch | All samples with `train=1`, then all samples with `train=0` |
| State order | `IDLE → FWD → OUT_DELTA → BP_ACC/BP_MUL → UPD → FINISH` |
| Forward pass | done → start chain, Σ (N + 2) clocks |
| XOR training step | 10 + 1 + 8 + 17 + 1 = 37 clocks |
| Golden rule | All deltas first, then all weights |
| One clock | Mux selects → multiplier multiplies → register stores |
| `nn_autotrain` | The same epoch loop, but in hardware. +2 clocks per sample. |

## 2.14 Exercises

1. In the XOR step, what does the trainer do in clock 22? Give the state, both operands and the changed register.
2. In which clock is `wm(0)` updated? In which clock can you first *see* the new value?
3. How many clocks does an inference take in a 4-3-2 network?
4. Count the clocks of each phase of a 4-3-2 training step.
5. A dataset has 10 samples on a 2-4-1 network and needs 5 epochs in `nn_autotrain`. How many clocks is that?
6. Why does the network `(2, 1)` never enter `BP_ACC`?

**Solutions**

1. State `UPD`, operands 144 (output delta) × 5 (h2) = 720. It changes `wm(10)`.
2. It is updated at the edge that ends clock **25**. The new value, 1528, is visible in clock **26**.
3. (4+2) + (3+2) + 1 = **12 clocks**.
4. Forward 11. `OUT_DELTA` 2. Hidden 3·(2+1) = 9. `UPD` 2·(3+1) + 3·(4+1) = 23. `FINISH` 1. Total **46 clocks**.
5. 5 · (10·39 + 10·13 + 1) + 1 = 5 · 521 + 1 = **2606 clocks**. Check it with `autotrain_clocks([2, 4, 1], 10, 5)`.
6. It has one layer and no hidden neurons, so nobody needs blame. `OUT_DELTA` goes directly to `UPD` (`if NL > 1`).

**Next:** [chapter 3](03-fixed-point-and-math.md) answers the open question: *why* are these the right multiplications?
