# 7. Tutorial: running the project on ModelSim

This tutorial takes you from an empty ModelSim window to a trained network that you can watch while it learns. It also works for Questa, the bigger brother of ModelSim.

**After this chapter you can:**

- compile and run any test bench, with and without the window;
- find a value in the waveform and check it by hand;
- change the dataset, the learning rate and the signals you see;
- repair the usual problems.

**You need from before:** the test benches ([chapter 5](05-verification-and-simulation.md)) and the timeline of one training step ([chapter 2](02-execution-flow.md#24-level-2-one-sample-inside-nn_trainer)).

> **How well is this tested?** On 2026-12-10, with ModelSim – Intel FPGA Edition 2020.1 on Windows, all 20 files compiled without errors, and all 14 regression runs printed PASS. That check covered the two scripts, `sim/modelsim.do` and `sim/regress.do`. ModelSim is not installed on the Ubuntu machine where this chapter was rewritten. So the few commands that are not in the scripts (such as `wave zoom range`) were not run again, and the *times and values* in the solved examples were measured with GHDL. The window pictures are drawings, not screenshots.

---

## 7.1 What ModelSim does, and what you need

A **simulator** runs your VHDL on the PC, so you do not need an FPGA. The work has three steps:

```
 .vhd files ──vcom──► library "work" ──vsim──► loaded design ──run──► waveforms, messages
              compile   (a folder)      load                 simulate      PASS / FAIL
```

| Command | Meaning | Same thing in GHDL |
|---|---|---|
| `vlib work` | Create the library folder `work` | `mkdir build` |
| `vcom -2008 file.vhd` | Compile one file | `ghdl -a` |
| `vsim work.tb_name` | Load a test bench | `ghdl --elab-run` (first half) |
| `run -all` | Simulate until it stops | `ghdl --elab-run` (second half) |

You need ModelSim or Questa with **VHDL-2008**, and the project folder. Nothing has to be generated first.

ModelSim is controlled by **Tcl**, a small script language. A file with Tcl commands ends in `.do`, and you run it with `do file.do`.

---

## 7.2 Quick start (GUI)

```mermaid
flowchart TD
    A["1. Open ModelSim"] --> B["2. Go to the project folder<br/>File → Change Directory"]
    B --> C["3. Type in the Transcript window:<br/><b>do sim/modelsim.do</b>"]
    C --> D{"Last message<br/>says PASS?"}
    D -- yes --> E["4. Look at the Wave window<br/>(section 7.4)"]
    D -- "no, or an error" --> F["See Troubleshooting<br/>(section 7.8)"]
```

**Step 1. Open ModelSim in the project root.** This is the folder with `nn_pkg.vhd` and `sim/`. The script uses paths relative to it.

- From a terminal: `cd` into the project root, then type `vsim`.
- If ModelSim is already open: **File → Change Directory…**, or type `cd {C:/path/to/MiniProj1}` in the Transcript window.

```
  ┌───────────────────────────────────────────┐
  │ File   Edit   View   Compile   Simulate   │  ◄── click "File"
  ├─────────────────────────┬─────────────────┘
  │ New                  ►  │
  │ Open...                 │
  │ Change Directory...     │  ◄── then this. Pick the folder
  │ ...                     │      that contains nn_pkg.vhd
  └─────────────────────────┘
```

Check it: type `pwd` (where am I?) and `ls` (which files are here?). You must see `nn_pkg.vhd`.

**Step 2. Run the script.** Type in the Transcript window:

```tcl
do sim/modelsim.do
```

These are the parts of the window. Your version may look a little different:

```
┌──────────────────────────────────────────────────────────────────────┐
│ File  Edit  View  Compile  Simulate  ...                   [toolbar] │
├──────────────────┬──────────────────┬────────────────────────────────┤
│ Structure (sim)  │ Objects          │ Wave                           │
│                  │                  │                                │
│ ▼ tb_nn_trainer  │ clk              │ clk    ┐_┌─┐_┌─┐_┌─┐_┌─┐_      │
│   ▼ u_dut        │ rst              │ epoch  ══ 1 ═══╳═══ 2 ═══╳══   │
│     ► g_layer(0) │ start            │                                │
│     ► g_layer(1) │ epoch            │    ③ the signals appear here   │
│                  │ ...              │                                │
├──────────────────┴──────────────────┴────────────────────────────────┤
│ Transcript                                                           │
│ # ** Note: tb_nn_trainer(XOR): PASS (...)    ◄── ② check for PASS    │
│                                                                      │
│ VSIM> do sim/modelsim.do                     ◄── ① type the command  │
└──────────────────────────────────────────────────────────────────────┘
```

| Window | Shows |
|---|---|
| **Structure** | The design as a tree. `u_dut` is the trainer (DUT = *design under test*). |
| **Objects** | The signals of the block that you selected in the tree |
| **Wave** | Values over time |
| **Transcript** | Messages, and the place to type commands |

The prompt is `ModelSim>` when nothing is loaded, and `VSIM>` when a design is loaded.

**Step 3. Read the result.** Look for these messages in the Transcript:

```
tb_nn_trainer: dataset XOR, 4 samples, 12 weights + 5 biases, lr = 2^-1
latency of one inference: 11 clocks
latency of one training step: 37 clocks
epoch 1: correct 2/4, ...
converged after 22 epochs (88 training steps): correct 4/4, ...
tb_nn_trainer(XOR): PASS (every weight update matched the reference model)
```

ModelSim puts `# ** Note:` before each message. The last one must say **PASS**.

You can do all steps with one command in a terminal:

```sh
vsim -do sim/modelsim.do
```

### What the script does

```tcl
if {![info exists TB]} { set TB tb_nn_trainer }
if {![info exists DS]} { set DS XOR }
```

`TB` is the test bench and `DS` the dataset. If you did not set them, they get these default values. In Python: `TB = globals().get("TB", "tb_nn_trainer")`.

```tcl
if {[file exists work]} { vdel -lib work -all }
vlib work
vcom -2008 -work work \
  nn_pkg.vhd datasets_pkg.vhd weights_pkg.vhd mac_unit.vhd activation_relu.vhd \
  ...
```

It deletes the old library and compiles everything again. So you never simulate old code by accident. The order is packages first, then small blocks, then big ones.

```tcl
vsim -onfinish stop -voptargs=+acc -gDATASET=$DS work.$TB
```

| Part | Meaning | Without it |
|---|---|---|
| `-onfinish stop` | When the test bench calls `finish`, only pause | ModelSim closes, and your waveform is gone |
| `-voptargs=+acc` | Keep all signals visible | Many signals are optimised away |
| `-gDATASET=$DS` | Set the generic | It would always be XOR |

At the end, `run -all` simulates until the test bench stops, and `wave zoom full` shows the whole run.

---

## 7.3 Choosing a dataset or test bench

In the Transcript window:

```tcl
quit -sim
set TB tb_nn_trainer
set DS PARITY3
do sim/modelsim.do
```

`quit -sim` closes the loaded design, not ModelSim.

**Careful:** `TB` and `DS` keep their values until you close ModelSim. If you ran SEG7 before, the next `do` runs SEG7 again. So always set both.

From a terminal:

```sh
vsim -do "set DS PARITY3; do sim/modelsim.do"
vsim -do "set TB tb_nn_autotrain; set DS SEG7; do sim/modelsim.do"
vsim -do "set TB tb_layer; do sim/modelsim.do"
```

| `DS` | Task | Network | Converges after |
|---|---|---|---|
| `XOR` | XOR of 2 bits | 2-4-1 | 22 epochs |
| `PARITY3` | Odd number of ones? | 3-8-8-1 | 20 epochs |
| `CIRCLE` | Inside a circle? | 2-8-8-1 | 32 epochs (slow to simulate) |
| `BLOBS3` | Which of 3 groups? | 2-6-3 | 46 epochs |
| `SEG7` | Display pattern to digit | 7-12-10 | 29 epochs |

| `TB` | Checks | Uses `DS`? |
|---|---|---|
| `tb_activation` | ReLU, sigmoid and their slopes | No |
| `tb_neuron` | One neuron | No |
| `tb_layer` | One layer | No |
| `tb_nn_top` | The fixed XOR network | No |
| `tb_nn_trainer` | Training, every weight compared | Yes |
| `tb_nn_autotrain` | The self-training hardware | Yes |

---

## 7.4 Reading the waveform

If the Wave window is hidden, choose **View → Wave**. Click into it and press `f` to see the whole run.

### First example: the easiest waveform

Start with `tb_activation`. It has no clock. It just tries one input every 10 ns:

```tcl
quit -sim
set TB tb_activation
do sim/modelsim.do
```

**Question:** when is the input 4, and what are the outputs?

The inputs start at −128, so 4 is number 4 + 128 = 132. It begins at 132 × 10 ns = **1320 ns**. Zoom in to 1320 ns:

```
time (ns)    1310      1320      1330      1340
x         ───╳    3    ╳    4    ╳    5    ╳──
y_relu    ───╳    3    ╳    4    ╳    5    ╳──
y_sig     ───╳    9    ╳    9    ╳    9    ╳──
d_relu    ───╳   256   ╳   256   ╳   256   ╳──
d_sig     ───╳   63    ╳   63    ╳   63    ╳──
```

Check it by hand: LUT[4] = 9 (chapter 1), and the sigmoid slope is 9 · (16 − 9) = 63 ✓.

You have now read a waveform *and checked it*. That is the whole skill. The rest is only more signals.

### Second example: one training step

Now load the trainer:

```tcl
quit -sim
set TB tb_nn_trainer
set DS XOR
do sim/modelsim.do
```

The script sorts the signals into groups:

```
 Signal name       │ Waveform (time goes to the right)
───────────────────┼────────────────────────────────────────────────────
 clk, rst, ...     │  test bench signals
 ── learning progress ─────────────────────────────────────────────────
 sum_abs_err       │  ▇▇▇▇▇▇▇▇▇▆▆▆▆▅▅▄▄▃▂▂      goes down = learning
 ── trainer FSM / counters ────────────────────────────────────────────
 state             │ ╳idle╳fwd╳out_delta╳bp_acc╳bp_mul╳upd╳finish╳idle╳
 l_cnt, k_cnt, ... │  which layer, neuron and weight is being handled
 ── forward values, deltas, weights ───────────────────────────────────
 acts, d, ...      │  numbers used by the forward and backward pass
 wm, bm            │  weights and biases, changing during "upd"
```

The first real training step starts at **595 ns**. (Everything before it is the latency test and a second reset.) The sample is `x = (0, 0)` with `t = 0`. These are the values to find:

| Time (ns) | `state` | `prod` | What you see |
|---|---|---|---|
| 595 | `idle` → `fwd` | 0 | `start` was high at this edge |
| 695 – 705 | `out_delta` | 2048 | y = 8 (0.5), t = 0, so 8 × 256 |
| 705 – 715 | `bp_acc` | 235904 | 1843 × 128 |
| 715 – 725 | `bp_mul` | 14848 | `bacc` is now 235904 |
| 785 – 795 | `upd` | 256 | 128 × h0, with h0 = 2 |
| from 795 | `upd` | 128 | `wm(8)` has changed from 1843 to **1715** |
| 965 – 975 | `idle` | 0 | `done` is high |

**Check two of them by hand:**

```
output delta:   round(2048 / 16) = 128          so prod in bp_acc = 1843 * 128 = 235904  ✓
new weight:     1843 - round(256 / 2) = 1843 - 128 = 1715                                ✓
```

To go to a time, click into the Wave window and use the zoom buttons, or type:

```tcl
wave zoom range 590ns 980ns
```

Because `x = (0, 0)`, `prod` is 0 for all weights of layer 0. That is right: a weight with input 0 does not change.

### The learning curve

`sum_abs_err` is drawn as a curve. For XOR it should look like this:

![Step chart of sum_abs_err for XOR, falling from 32 at epoch 1 to 7 at epoch 22](img/xor-learning-curve.svg)

### Real numbers from raw integers

ModelSim shows raw integers. Divide to get the real value:

| Signal | Format | Divide by | Example |
|---|---|---|---|
| Inputs, outputs, `acts`, `sum_abs_err` | Q4.4 | 16 | 9 → 0.5625 |
| `d` | Q8.8 | 256 | 128 → 0.5 |
| `wm`, `bm` | Q4.12 | 4096 | 1715 → 0.419 |

If a value looks strange, such as `11111001`, the display is set to binary. Right-click the signal and choose **Radix → Decimal**.

### Adding your own signals

Example: look inside hidden neuron 0.

1. In **Structure**, open `u_dut` → `g_layer(0)` → `u_layer` → `g_neurons(0)` → `u_neuron`.
2. Drag `acc` and `state` from **Objects** to **Wave**.
3. A new signal has no history. So simulate again:
   ```tcl
   restart -f
   run -all
   ```

For `tb_nn_autotrain`, the script adds other signals: the sequencer (`state`, `eval_pass`, `s_cnt`, `ep_cnt`, `corr_cnt`, `err_max`) and the trainer's `state`, `acts` and `wm`.

---

## 7.5 Changing the learning rate or epoch limit

`tb_nn_trainer` has four generics:

| Generic | Meaning | Default |
|---|---|---|
| `DATASET` | Dataset name | `XOR` |
| `LR_SHIFT` | Learning rate 2^−`LR_SHIFT` | −1 = use the value of the dataset |
| `MAX_EPOCHS` | Give up after this many | −1 = use the value of the dataset |
| `CHECK` | Compare with the reference model | `true` |

The script sets only `DATASET`. For the others, run the script once, so that everything is compiled. Then load the test bench yourself:

```tcl
quit -sim
vsim -onfinish stop -voptargs=+acc -gDATASET=XOR -gLR_SHIFT=3 -gMAX_EPOCHS=500 work.tb_nn_trainer
add wave -radix decimal /tb_nn_trainer/*
run -all
```

**Expected:** with `LR_SHIFT = 3` (rate 1/8), it converges after **101 epochs**, not 22.

`restart` is not enough here, because generics are fixed when the design is *loaded*. To change one, use `quit -sim` and a new `vsim`.

---

## 7.6 Running without the GUI

Without a window and waveforms, the simulation is faster. This is called **batch mode**, and the option is `-c`:

```sh
vsim -c -do "do sim/modelsim.do; quit -f"                        # XOR
vsim -c -do "set DS PARITY3; do sim/modelsim.do; quit -f"        # another dataset
```

Do not forget `quit -f`. The script uses `-onfinish stop`, so ModelSim would stay open and wait for you.

By hand, without the script:

```sh
vlib work
vcom -2008 -work work \
  nn_pkg.vhd datasets_pkg.vhd weights_pkg.vhd mac_unit.vhd activation_relu.vhd \
  activation_sigmoid.vhd activation_deriv.vhd neuron.vhd layer.vhd \
  nn_top.vhd nn_trainer.vhd nn_autotrain.vhd nn_train_top.vhd \
  tb/tb_ref_pkg.vhd tb/tb_activation.vhd tb/tb_neuron.vhd tb/tb_layer.vhd \
  tb/tb_nn_top.vhd tb/tb_nn_trainer.vhd tb/tb_nn_autotrain.vhd

vsim -c -gDATASET=XOR work.tb_nn_trainer -do "run -all; quit -f"
vsim -c work.tb_neuron -do "run -all; quit -f"                   # no -gDATASET here
```

In the Windows Command Prompt, write each command on one line, without `\`.

### Running every test at once (`sim/regress.do`)

A **regression** runs all tests again, to be sure that a change has not broken something old.

```sh
vsim -c -do sim/regress.do                                 # all 14 runs, about 45 s
vsim -c -do "set QUICK 1; do sim/regress.do"               # unit tests + XOR, a few seconds
vsim -c -do "set DATASETS {XOR SEG7}; do sim/regress.do"   # unit tests + only these
```

The end looks like this:

```
# ==================== regression summary ====================
#   PASS  tb_activation                 1 s   build/modelsim/tb_activation.log
#   ...
#   PASS  tb_nn_autotrain(SEG7)         2 s   build/modelsim/tb_nn_autotrain_SEG7.log
#   14 of 14 runs passed in 43 s
#   REGRESSION PASSED
```

Why 14? Four unit tests, plus 5 datasets × 2 test benches = 4 + 10.

How does the script know that a run passed? It reads the log file:

```tcl
if {[string match "*: PASS*" $text] && ![regexp {\*\* (Failure|Error|Fatal)} $text]} {
```

There must be a `PASS` **and** no error. Both parts are needed. A run that crashes early has no error message about wrong values, but it also has no `PASS`.

- If a run fails, open its log in `build/modelsim/`.
- The **exit code** is the number of failed runs: 0 is perfect, and 99 means that it did not compile. You read it with `$LASTEXITCODE` in PowerShell, or `%ERRORLEVEL%` in the Command Prompt.
- In the GUI, the script closes ModelSim at the end. So use `sim/modelsim.do` there.

---

## 7.7 Creating a ModelSim project (optional)

You do not need this, because the script does everything. But if you like the project window:

1. **File → New → Project…** Give it a name and a folder.
2. **Add Existing File**: all `.vhd` files from the project root and from `tb/`. Together 20 files.
3. Select all files, right-click → **Properties → VHDL** → **1076-2008**. **Do not skip this.** New projects use VHDL-2002, and then every file fails.
4. Right-click → **Compile → Compile Order…** Use the order of the `vcom` command in 7.6. **Auto Generate** also works.
5. **Compile → Compile All**.
6. **Simulate → Start Simulation…** → `work` → `tb_nn_trainer`.
7. Type `run -all`. If ModelSim asks whether to finish, answer **No**, and the window stays open.

---

## 7.8 Troubleshooting

Always read the **first** error. The later ones are often only a result of it.

| Problem | Reason and solution |
|---|---|
| `couldn't read file "sim/modelsim.do"`, or `nn_pkg.vhd` cannot be opened | You are in the wrong folder. Type `pwd`. See step 1 in 7.2. |
| Syntax errors at `process(all)`, `integer_vector` or `and n_done` | Not compiled as VHDL-2008. Use `vcom -2008`. |
| `Cannot find design unit`, or a missing package | Wrong order, or a file is missing. Run the script again. |
| The `DATASET` value is rejected | Versions differ in how they want text. Try `-gDATASET="CIRCLE"`, or change the default in the test bench and compile again. |
| ModelSim closes at the end, or asks to finish | Load it with `-onfinish stop`, as the script does |
| The wrong dataset runs | `DS` or `TB` still has an old value. Set both. |
| A signal shows "No Data" | You added it after the run. `restart -f`, `run -all`. |
| `CIRCLE` takes very long | It needs about 500 000 clocks. Use batch mode (about 8 s), or start with `XOR`. |
| `metavalue detected` warnings at `Time: 0 ps` | Harmless. Before reset, signals have no value yet. Up to about 55 per run are normal. |
| `metavalue detected` at a **later** time | A real problem! A signal has no driver, or a reset is missing. |
| Every file fails in the project window | They are set to VHDL-2002. See step 3 in 7.7. |

ModelSim creates `work/`, `transcript` and `*.wlf` files, and a project adds `*.mpf` and `*.cr.mti`. Git ignores all of them, and you can delete them at any time.

---

## 7.9 Full worked example: an experiment from start to end

**Question:** does XOR learn faster with rate 1/2 or 1/4?

```tcl
cd {C:/path/to/MiniProj1}
do sim/modelsim.do
```

1. The Transcript says `converged after 22 epochs`. That is rate 1/2.
2. Load it again with rate 1/4:
   ```tcl
   quit -sim
   vsim -onfinish stop -voptargs=+acc -gDATASET=XOR -gLR_SHIFT=2 work.tb_nn_trainer
   add wave -radix decimal /tb_nn_trainer/*
   run -all
   ```
3. Now it says `converged after 46 epochs`.
4. Both runs end with `PASS`. So the arithmetic was right both times, and only the speed is different.

**Answer:** rate 1/2 is about twice as fast here. It is the same result as in [chapter 4](04-training-and-datasets.md), but now you did it yourself.

## 7.10 Common mistakes

| Mistake | Correct |
|---|---|
| Starting ModelSim in `sim/` | Start in the project root |
| Editing a file and typing only `restart` | Compile again: `quit -sim`, then `do sim/modelsim.do` |
| Changing a generic with `restart` | `quit -sim` and a new `vsim -g…` |
| Reading 1715 as a weight of 1715 | Divide by 4096 |
| Reading the first `done` pulse as training | It is the latency test. Start at 595 ns. |
| Forgetting `quit -f` in batch mode | The terminal hangs |

## 7.11 Summary

| Task | Command |
|---|---|
| Run XOR with waveform | `do sim/modelsim.do` |
| Another dataset | `quit -sim`, `set DS PARITY3`, `do sim/modelsim.do` |
| Another test bench | `set TB tb_layer`, `do sim/modelsim.do` |
| Simulate again | `restart -f`, `run -all` |
| Go to a time | `wave zoom range 590ns 980ns` |
| Everything, without window | `vsim -c -do sim/regress.do` |

## 7.12 Exercises

1. In `tb_activation`, at which time does x = −1 begin? What is `y_relu`?
2. `d` shows −58 and `wm` shows −1379. What are the real values?
3. Which command runs the self-training hardware with BLOBS3 in batch mode?
4. In the step at 595 ns, at which time does `upd` begin? How many clocks does it take?
5. How many runs does `set DATASETS {XOR SEG7}; do sim/regress.do` start?

**Solutions**

1. −1 + 128 = 127, so at **1270 ns**. `y_relu` is **0**, because the input is negative.
2. −58/256 = **−0.227**, and −1379/4096 = **−0.337**.
3. `vsim -c -do "set TB tb_nn_autotrain; set DS BLOBS3; do sim/modelsim.do; quit -f"`
4. At **785 ns**. It takes 17 clocks (4 + 1 for layer 1, 8 + 4 for layer 0), so it ends at 955 ns.
5. 4 unit tests + 2 × 2 = **8**.

**You have finished the course!** You started with one multiplication, and now you can explain, test, change and run a chip that teaches itself. Try this next: add the MAJ3 dataset from [chapter 4](04-training-and-datasets.md), and watch it learn in the Wave window. 
