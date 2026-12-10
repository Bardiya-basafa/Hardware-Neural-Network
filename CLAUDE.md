# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A fixed-point neural network written in VHDL-2008 that trains itself on an FPGA. It does the forward pass, backpropagation and the SGD weight update in hardware, and the network can have any depth. The RTL sources are in the repository root, the test benches in `tb/`, and the simulator scripts in `sim/`.

Full documentation is in `docs/`. Start with `docs/02-execution-flow.md`, which follows a run from start to end. `docs/07-modelsim-tutorial.md` covers ModelSim.

## Two environments

The project was developed on **Ubuntu with GHDL + make**, and the GHDL numbers in `docs/` come from there. It is now also checked out on **Windows**, where it was verified with ModelSim. The Vivado script is still untested. The two machines have different tools:

| | Ubuntu (original) | Windows (this checkout) |
|---|---|---|
| Simulator | GHDL (`make …`) | Intel ModelSim ASE 2020.1 (`vsim`, `vcom` on `PATH`) |
| `make`, `ghdl`, `gtkwave` | yes | **not installed** |
| Python | `python3` | `python` (here `python3` only opens the Microsoft Store) |
| Line endings | LF | LF, enforced by `.gitattributes` (`* text=auto eol=lf`), even with `core.autocrlf=true` |

Check which environment you are in before you run anything. On Windows, use the ModelSim commands below, not `make`.

## Commands — ModelSim (Windows)

Run these from the repository root (`sim/modelsim.do` uses relative paths):

```sh
vsim -c -do sim/regress.do                                                 # full regression: 14 runs, ~45 s, exit code = number of failures
vsim -c -do "set QUICK 1; do sim/regress.do"                               # unit TBs + XOR training (like make quick)
vsim -c -do "set DATASETS {XOR SEG7}; do sim/regress.do"                   # unit TBs + only these datasets
vsim -c -do "do sim/modelsim.do; quit -f"                                  # tb_nn_trainer, XOR
vsim -c -do "set DS PARITY3; do sim/modelsim.do; quit -f"                  # another dataset
vsim -c -do "set TB tb_nn_autotrain; set DS SEG7; do sim/modelsim.do; quit -f"
vsim -c -do "set TB tb_layer; do sim/modelsim.do; quit -f"                 # a unit test bench
vsim -do sim/modelsim.do                                                   # GUI with the prepared wave groups
```

- The script deletes and rebuilds the `work` library on every run, then compiles all 20 files with `vcom -2008`.
- It starts `vsim -onfinish stop`, so `std.env.finish` breaks into the simulator instead of exiting. In batch mode (`-c`) you must add `quit -f` yourself.
- Look for `PASS` / `FAIL` in the `** Note` / `** Failure` lines. `NUMERIC_STD ... metavalue detected` warnings are harmless when they are at `Time: 0 ps` (up to 55 per run); GHDL hides the same ones with `--ieee-asserts=disable-at-0`. A metavalue warning at any later time is a real problem.
- **Verified on 2026-12-10:** with ModelSim ASE 2020.1, all 14 runs (4 unit test benches, plus `tb_nn_trainer` and `tb_nn_autotrain` for each of the 5 datasets) print PASS. The whole set takes about 34 s; CIRCLE is the slowest, at about 8 s per run.
- `sim/regress.do` is the ModelSim counterpart of `make`:
  - It compiles once, then runs each test bench with `-assertfile build/modelsim/<tb>[_<DS>].log`. A run passes only if its log contains `: PASS` and no `** Failure` / `** Error` / `** Fatal`.
  - It ends with a summary table. The exit code is the number of failed runs, or 99 if compilation fails.
  - `onbreak {resume}` keeps the loop going after `std.env.finish` and after failures.
- The local ModelSim GUI project `HardwareNeuralNetwork.mpf` is git-ignored, along with `*.cr.mti`, because it contains absolute paths. It holds all 20 files in compile order, each set to VHDL-2008 (`vhdl_use93 2008`). Check it with `vsim -c -do "project open HardwareNeuralNetwork.mpf; project compileall; quit -f"`, which should report "20 compiles, 0 failed". A new project defaults to VHDL-2002, and then every file fails to compile.

## Commands — GHDL + make (Ubuntu / WSL)

```sh
make                        # full regression: 14 runs, every one must print PASS (~100 s)
make quick                  # unit test benches + XOR training (~1 s)
make tb_layer               # one unit test bench (tb_activation, tb_neuron, tb_layer, tb_nn_top)
make train DS=PARITY3 [LR=3] [EPOCHS=200] [CHECK=false]   # tb_nn_trainer on one dataset
make auto DS=SEG7           # tb_nn_autotrain: the self-training run, checked against software
make wave TB=tb_nn_trainer DS=PARITY3   # writes build/<TB>.ghw for GTKWave (CIRCLE makes a very large file)
make synth DS=PARITY3       # ghdl --synth of nn_top and nn_train_top
```

- Datasets: `XOR`, `PARITY3`, `CIRCLE`, `BLOBS3`, `SEG7`.
- `make` only re-analyses when a source file changes. If GHDL reports "file has changed and must be reanalysed", run `make analyze`.
- Files must keep LF line endings, which `.gitattributes` enforces. A `Makefile` with CRLF would put a trailing `\r` into its variables and recipes.

## Python model (both environments)

```sh
python tools/nn_model.py --all                    # all 5 datasets: 22, 20, 32, 46, 29 epochs (matches the hardware)
python tools/nn_model.py PARITY3 --layers 3,6,6,1 --lr 2
python tools/nn_model.py SEG7 --seeds 1,3,5,7,11   # seed sweep
```

It is a bit-exact port of `tb_ref_pkg`, and runs in seconds. Use it for hyper-parameter sweeps, then confirm the result in VHDL.

## Architecture

- **Module chain:** `nn_train_top` → `nn_autotrain` (sample ROM + epoch sequencer) → `nn_trainer` (forward + backprop + SGD) → `layer` → `neuron` → `mac_unit` + activation.
- **`nn_top`** is a separate inference-only network with fixed weights. Its weights come from `weights_pkg`.
- **Topology and parameter layout:**
  - A topology is an `integer_vector` generic, e.g. `(2, 8, 8, 1)`.
  - All parameters live in two flat arrays, with layer 0 first: weight `W(neuron*N_in + input)`.
  - The offset tables come from `nn_pkg`: `w_base`, `b_base` and `a_base`.
- **`datasets_pkg`** chooses everything by a name string: topology, samples, initial weights, learning rate and success criterion. It uses integers only, because the same code also builds the on-chip ROM.
- **`nn_trainer`'s datapath:**
  - All backprop arithmetic shares one multiplier; a state machine selects its operands each clock (`IDLE, FWD, OUT_DELTA, BP_ACC, BP_MUL, UPD, FINISH`).
  - Addresses come from incrementing registers, so there is no run-time multiply in the address path.
  - All deltas are computed before any weight is updated.

## Invariants (break these and the checks fail)

- **Number formats:**
  - forward values are Q4.4 (`data_t`);
  - master weights are Q4.12 (`master_t`), and the forward pass uses them rounded to Q4.4 with `to_data`;
  - deltas are Q8.8 (`delta_t`).

  Two relations are checked by assertions: `MASTER_FRAC = DELTA_FRAC + FRAC_BITS` and `DELTA_FRAC = 2*FRAC_BITS`.
- **Rounding:** round half up (`round_shift`), and every narrowing step saturates.
- **Sigmoid output:** the output delta is `y - t` (cross-entropy), not `(y - t)·y(1-y)`. The sigmoid look-up table saturates to exactly 0 or 1.
- **Keep the copies of the arithmetic identical.** Any change to the arithmetic in `nn_trainer` must be mirrored in `tb/tb_ref_pkg.vhd` (`ref_train_step`) and in `tools/nn_model.py`. `tb_nn_trainer` compares every weight bit for bit after every training step.
- **Shared success criterion:** `is_correct` / `max_abs_err` in `datasets_pkg` are used by both the testbench and `nn_autotrain`. `tb_nn_autotrain` requires that both stop in the same epoch.
- **File lists:** a new source file must be added in compile order (packages first) to four places — the `Makefile` (`RTL`/`TBS`), `sim/modelsim.do`, `sim/regress.do` and `sim/vivado.tcl`. A new self-checking test bench must also be added to the run list in `sim/regress.do` and must print `<name>: PASS`. A new dataset also goes into the default `DATASETS` list in `sim/regress.do`.
- **Datasets are defined twice.** A new or changed dataset needs an `if name = "…"` branch in every `ds_*` function of `datasets_pkg.vhd` (an unknown name falls through to `unknown(name)`). It also needs the same entry in the `DATASETS` table and `dataset()` in `tools/nn_model.py`, and in `DATASETS` in the `Makefile`.
- **Design limits** (`docs/06-extending.md`): `LAYER_SIZES` needs at least 2 entries; at most 256 inputs per neuron (`ACC_GUARD = 8`); at most 256 neurons in the layer above any hidden neuron. All weights are kept in flip-flops, so the design suits hundreds of parameters, not thousands.

## VHDL / GHDL gotchas

- Always use VHDL-2008 (`--std=08`). The code relies on `integer_vector` generics, `process(all)`, unary `and` and `std.env.finish`.
- VHDL names are case-insensitive. A loop variable `n` clashes with a generic `N`, and `t` with a constant `T`.
- A `declare` block inside a subprogram is VHDL-2019. Size variables with functions instead.
- `ghdl --synth` rejects integer `abs` computed at run time. Use `numeric_std` `abs` on `signed` instead.
- Make targets are `.PHONY`, so they use static pattern rules (`$(addprefix train-,…): train-%:`), not implicit `%` rules.
- Simulations run with `--ieee-asserts=disable-at-0` to hide warnings about `'U'` values at time 0.
