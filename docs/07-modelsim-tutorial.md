# 7. Tutorial: running the project on ModelSim

This tutorial takes you from a fresh copy of the project to a trained network in the ModelSim waveform window. It also applies to Questa.

> **Tested with ModelSim – Intel FPGA Edition 2020.1 on Windows.** `sim/modelsim.do` compiles all 20 files with no errors. All 14 regression runs print PASS, with the same results as GHDL: the 4 unit test benches, and `tb_nn_trainer` and `tb_nn_autotrain` for each of the 5 datasets. In batch mode the whole set takes about 34 s. The window pictures are simplified drawings, not screenshots. If a step fails, see [7.8 Troubleshooting](#78-troubleshooting).

## 7.1 What you need

- ModelSim or Questa with **VHDL-2008** support. The code uses `integer_vector` generics, `process(all)`, unary `and` and `std.env.finish`, so older language modes will not compile it.
- The project folder. Nothing has to be generated first.

## 7.2 Quick start (GUI)

The whole process at a glance:

```mermaid
flowchart TD
    A["1. Open ModelSim"] --> B["2. Go to the project folder<br/>File → Change Directory"]
    B --> C["3. Type in the Transcript window:<br/><b>do sim/modelsim.do</b>"]
    C --> D{"Last message<br/>says PASS?"}
    D -- yes --> E["4. Look at the Wave window<br/>(section 7.4)"]
    D -- "no, or an error" --> F["See Troubleshooting<br/>(section 7.8)"]
```

**Step 1. Open ModelSim in the project root**, the folder that contains `nn_pkg.vhd` and `sim/`. The script uses paths relative to that folder.

- From a terminal: `cd` into the project root, then run `vsim`.
- From an already open ModelSim: choose **File → Change Directory…** and select the project root, or type `cd {C:/path/to/MiniProj1}` in the Transcript window.

```
  ┌───────────────────────────────────────────┐
  │ File   Edit   View   Compile   Simulate   │  ◄── click "File"
  ├───────────────────────────────────────────┘
  │ New                  ►  │
  │ Open...                 │
  │ Change Directory...     │  ◄── then click this, and pick the
  │ ...                     │      folder that contains nn_pkg.vhd
  └─────────────────────────┘
```

Use `pwd` and `ls` in the Transcript window to check where you are.

**Step 2. Run the script.** Type this in the Transcript window:

```tcl
do sim/modelsim.do
```

This is where things are in the ModelSim window. The exact layout depends on your version.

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

Before a simulation is loaded, the prompt reads `ModelSim>` instead of `VSIM>`.

The script does four things:

1. creates a fresh `work` library;
2. compiles all sources with `vcom -2008`, packages first;
3. loads `tb_nn_trainer` with the XOR dataset and adds signals to the Wave window;
4. runs until the test bench stops itself, then zooms to the whole run.

**Step 3. Check the result in the Transcript window.** The test bench reports its progress as notes. Look for these messages:

```
tb_nn_trainer: dataset XOR, 4 samples, 12 weights + 5 biases, lr = 2^-1
latency of one inference: 11 clocks
latency of one training step: 37 clocks
...
converged after 22 epochs (88 training steps): correct 4/4, ...
...
tb_nn_trainer(XOR): PASS (every weight update matched the reference model)
```

ModelSim puts `# ** Note:` in front of each message and adds the simulation time on a separate line. The last message must say **PASS**.

You can also do steps 1 and 2 in one command from a terminal in the project root:

```sh
vsim -do sim/modelsim.do
```

## 7.3 Choosing a dataset or test bench

The script reads two Tcl variables: `TB` (test bench, default `tb_nn_trainer`) and `DS` (dataset, default `XOR`).

From the Transcript window:

```tcl
quit -sim
set TB tb_nn_trainer
set DS PARITY3
do sim/modelsim.do
```

The variables **keep their values** until you close ModelSim, so set both each time you want to change one.

From a terminal:

```sh
vsim -do "set DS PARITY3; do sim/modelsim.do"
vsim -do "set TB tb_nn_autotrain; set DS SEG7; do sim/modelsim.do"
vsim -do "set TB tb_layer; do sim/modelsim.do"
```

**Datasets** (used by `tb_nn_trainer` and `tb_nn_autotrain`):

| `DS` | Task | Network | Should converge in |
|---|---|---|---|
| `XOR` | XOR of 2 bits | 2-4-1 | 22 epochs |
| `PARITY3` | 3-bit parity | 3-8-8-1 | 20 epochs |
| `CIRCLE` | point inside or outside a circle | 2-8-8-1 | 32 epochs (slow to simulate) |
| `BLOBS3` | 3 classes of points | 2-6-3 | 46 epochs |
| `SEG7` | 7-segment pattern to digit | 7-12-10 | 29 epochs |

**Test benches** (`TB`):

| `TB` | What it checks |
|---|---|
| `tb_nn_trainer` | Training, with every weight update compared with the reference model |
| `tb_nn_autotrain` | The self-training hardware: only `go` is driven |
| `tb_activation` | ReLU, sigmoid and their derivatives |
| `tb_neuron` | One neuron |
| `tb_layer` | One layer |
| `tb_nn_top` | The fixed-weight XOR network |

Each one ends with a `PASS` or `FAIL` message.

## 7.4 Reading the waveform

Open the Wave window with **View → Wave** if it is not visible. Press `f` in that window to fit the whole run.

For `tb_nn_trainer`, the script adds these groups below the test bench signals:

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

The `state` row is simplified: `bp_acc`, `bp_mul` and `upd` repeat many times in one training step.

The `sum_abs_err` curve for XOR should have this shape:

![Step chart of sum_abs_err for XOR, falling from 32 at epoch 1 to 7 at epoch 22](img/xor-learning-curve.svg)

| Group | Signals | What to look for |
|---|---|---|
| learning progress | `sum_abs_err` (drawn as a curve) | The total error. It falls as the network learns. |
| trainer FSM / counters | `state`, `l_cnt`, `k_cnt`, `j_cnt`, `w_addr` | `idle → fwd → out_delta → bp_acc / bp_mul → upd → finish` |
| forward values, deltas, weights | `lstart`, `acts`, `d`, `bacc`, `mul_a`, `mul_b`, `prod`, `wm`, `bm` | The backprop arithmetic and the weights changing |

For `tb_nn_autotrain` it adds the sequencer signals (`state`, `eval_pass`, `s_cnt`, `ep_cnt`, `corr_cnt`, `err_max`) and the trainer's `state`, `acts` and `wm`.

Values are shown as raw integers. To get the real number, divide:

| Signal | Format | Divide by |
|---|---|---|
| inputs, `acts`, outputs, `sum_abs_err` | Q4.4 | 16 |
| `d` (deltas) | Q8.8 | 256 |
| `wm`, `bm` (weights, biases) | Q4.12 | 4096 |

To see one training step, zoom in between two `done` pulses. [Chapter 2](02-execution-flow.md#24-level-2-one-sample-inside-nn_trainer) explains it clock by clock.

To add more signals, select an instance in the **Structure** (`sim`) window, drag signals from the **Objects** window into the Wave window, then run again:

```tcl
restart -f
run -all
```

## 7.5 Changing the learning rate or epoch limit

`tb_nn_trainer` has more generics than the script sets:

| Generic | Meaning | Default |
|---|---|---|
| `DATASET` | Dataset name | `XOR` |
| `LR_SHIFT` | Learning rate is 2^-`LR_SHIFT` | -1 (use the dataset's value) |
| `MAX_EPOCHS` | Give up after this many epochs | -1 (use the dataset's value) |
| `CHECK` | Compare weights with the reference model | `true` |

To set them, run the script once so that everything is compiled, then load the test bench again yourself:

```tcl
quit -sim
vsim -onfinish stop -voptargs=+acc -gDATASET=XOR -gLR_SHIFT=3 -gMAX_EPOCHS=500 work.tb_nn_trainer
add wave -radix decimal /tb_nn_trainer/*
run -all
```

`restart` keeps the old generic values. To change a generic, use `quit -sim` and a new `vsim` command.

## 7.6 Running without the GUI

This is faster, because no waveform is recorded. Run these commands in a terminal in the project root:

```sh
vlib work
vcom -2008 -work work \
  nn_pkg.vhd datasets_pkg.vhd weights_pkg.vhd mac_unit.vhd activation_relu.vhd \
  activation_sigmoid.vhd activation_deriv.vhd neuron.vhd layer.vhd \
  nn_top.vhd nn_trainer.vhd nn_autotrain.vhd nn_train_top.vhd \
  tb/tb_ref_pkg.vhd tb/tb_activation.vhd tb/tb_neuron.vhd tb/tb_layer.vhd \
  tb/tb_nn_top.vhd tb/tb_nn_trainer.vhd tb/tb_nn_autotrain.vhd

vsim -c -gDATASET=XOR work.tb_nn_trainer -do "run -all; quit -f"
```

For a test bench without a dataset, leave out `-gDATASET`:

```sh
vsim -c work.tb_neuron -do "run -all; quit -f"
```

On Windows Command Prompt, write each command on one line, without the `\` characters.

### Running every test at once (`sim/regress.do`)

To check everything, use the regression script. It does the same as `make` with GHDL: it compiles once, runs the test benches without waveforms, and prints a summary.

```sh
vsim -c -do sim/regress.do                                 # all 14 runs, about 45 s
vsim -c -do "set QUICK 1; do sim/regress.do"               # unit tests + XOR training, a few seconds
vsim -c -do "set DATASETS {XOR SEG7}; do sim/regress.do"   # unit tests + only these datasets
```

The end of the output looks like this:

```
# ==================== regression summary ====================
#   PASS  tb_activation                 1 s   build/modelsim/tb_activation.log
#   ...
#   PASS  tb_nn_autotrain(SEG7)         2 s   build/modelsim/tb_nn_autotrain_SEG7.log
#   14 of 14 runs passed in 43 s
#   REGRESSION PASSED
```

- Every run writes its messages to `build/modelsim/`. If a run fails, open its log to see why.
- The exit code is the number of failed runs: 0 means all passed, and 99 means compilation failed. In PowerShell read it with `$LASTEXITCODE`; in Command Prompt, with `%ERRORLEVEL%`.
- From the ModelSim GUI, type `do sim/regress.do` in the Transcript window. The script closes ModelSim when it finishes, so in the GUI it is better to use `sim/modelsim.do` for single runs.

## 7.7 Creating a ModelSim project (optional)

If you prefer the project interface to the script:

1. **File → New → Project…**, give it a name, and choose a location.
2. **Add Existing File**, and add all `.vhd` files from the project root and from `tb/`.
3. Select all files, right-click **Properties → VHDL**, and set the language to **1076-2008**. Do not skip this step. New projects default to VHDL-2002 (`VHDL93 = 2002` in the `.mpf` file), and then every file fails to compile.
4. Right-click **Compile → Compile Order…** and use the order of the `vcom` command in 7.6. **Auto Generate** also works.
5. **Compile → Compile All**.
6. **Simulate → Start Simulation…**, open `work`, and select `tb_nn_trainer`.
7. In the Transcript window, type `run -all`. If ModelSim asks whether to finish, answer **No** to keep the window open.

## 7.8 Troubleshooting

| Problem | Cause and fix |
|---|---|
| `couldn't read file "sim/modelsim.do"`, or `vcom` cannot open `nn_pkg.vhd` | ModelSim is not in the project root. See step 1 in 7.2. |
| Syntax errors at `process(all)`, `integer_vector` or unary `and` | A file was compiled without VHDL-2008. Use `vcom -2008`. |
| `Cannot find design unit` or errors about a missing package | Files were compiled in the wrong order, or not all of them. Run the script again. |
| The `DATASET` value is rejected | Quoting of string generics can differ between versions. Try `-gDATASET="CIRCLE"`, or change the default of `DATASET` in the test bench and compile again. |
| ModelSim closes, or asks to finish, at the end | The test bench calls `std.env.finish`. Load it with `-onfinish stop`, as the script does. |
| The wrong dataset or test bench runs | `DS` or `TB` is still set from an earlier run. Set both again. |
| `CIRCLE` takes very long | It needs about 500 000 clocks (about 8 s without the GUI, longer with waveforms). Use the run without the GUI (7.6), or try `XOR` first. |
| Warnings about `'U'` or metavalues at time 0 | Harmless. Signals are not initialised before reset. Up to about 55 `NUMERIC_STD ... metavalue detected` warnings per run, all at `Time: 0 ps`, are normal. A metavalue warning at a later time is a real problem. |
| Every file fails in the project interface | The files are compiled as VHDL-2002. See step 3 in 7.7. |

ModelSim creates `work/`, `transcript` and `*.wlf` files in the project root, and a project adds `*.mpf` and `*.cr.mti` files. Git ignores all of them, and you can delete them at any time.
