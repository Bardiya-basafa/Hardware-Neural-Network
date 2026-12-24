# 5. Verification and simulation

In [chapter 4](04-training-and-datasets.md) all five datasets converged. So the hardware is correct, right?

**No!** In this chapter you will see a broken trainer that learns XOR even *faster* than the correct one. **Verification** means proving that a design does what it should. "It seems to learn" is not a proof.

**After this chapter you can:**

- explain why learning is a bad test for a learning machine;
- read, run and trust the six test benches;
- inject a bug on purpose, and find out which test catches it;
- find the interesting signals in a waveform.

**You need from before:** the training step (chapter 3), the test bench loop (chapter 2), and `play1.py` and `play3.py`.

---

## 5.1 Why "it learns" is not enough

### Solved: one missing rounding

In chapter 3, the blame for hidden neuron 0 was 265392, and we divided it by 4096:

```
correct:  (265392 + 2048) / 4096 = 65.29  -> 65
bug:       265392         / 4096 = 64.79  -> 64          someone forgot to add the half
```

Only 1 unit of 1/256 is wrong. Now train XOR with this bug. This Python program does it. Save it as `build/play5.py`, next to `play1.py` and `play3.py`:

```python
# play5.py - can a broken trainer still "learn"? Compare it with the reference.
import play3
from play1 import W, B, forward, round_shift
from play3 import SAMPLES, train_step

def cut_shift(v, n):                         # the bug: no rounding when n = 12
    return v >> 12 if n == 12 else round_shift(v, n)

def broken_step(w, b, x, t):
    play3.round_shift = cut_shift            # swap in the bug ...
    train_step(w, b, x, t)
    play3.round_shift = round_shift          # ... and take it out again

def run(step):
    w, b = list(W), list(B)                  # the "hardware"
    rw, rb = list(W), list(B)                # the reference model
    steps = wrong = 0
    for epoch in range(1, 3001):
        for x, t in SAMPLES:
            step(w, b, x, t)
            train_step(rw, rb, x, t)
            steps += 1
            if (w, b) != (rw, rb):
                wrong += 1
                if wrong == 1:
                    bad = sum(p != q for p, q in zip(w + b, rw + rb))
                    print("  first difference: step", steps, "-", bad, "parameters differ")
        errors = [abs(forward(w, b, x)[2][0] - t) for x, t in SAMPLES]
        if max(errors) <= 4:
            print("  learned XOR in", epoch, "epochs;", wrong, "of", steps, "steps wrong")
            return
    print("  did NOT learn XOR;", wrong, "of", steps, "steps wrong")

if __name__ == "__main__":
    print("correct trainer:")
    run(train_step)
    print("broken trainer:")
    run(broken_step)
```

It prints:

```
correct trainer:
  learned XOR in 22 epochs; 0 of 88 steps wrong
broken trainer:
  first difference: step 1 - 3 parameters differ
  learned XOR in 21 epochs; 84 of 84 steps wrong
```

The broken trainer converges in 21 epochs, and the correct one needs 22. If we only looked at the result, the *broken* one would win! But every single step has wrong weights.

Why does it still learn? Training corrects itself. If a step goes slightly in the wrong direction, the next step sees the error and pulls back. This is great for learning, and terrible for finding bugs.

**The rule of this project:** compare **every number, bit for bit, after every step**, with a second implementation.

```
              same sample
           ┌───────┴────────┐
           ▼                ▼
   nn_trainer (VHDL)   ref_train_step (plain integers)
           │                │
      17 parameters    17 parameters
           └──► equal? ◄────┘
                  │ no -> report an error with epoch and sample
```

### The levels

Small blocks are tested first. If a big test fails, you then know that the small blocks are fine.

```
unit level      activation, neuron, layer        vs. ref_relu / ref_sigmoid / ref_neuron
network level   nn_top (fixed weights)           vs. the XOR truth table
training level  nn_trainer, every SGD step       vs. ref_train_step   (all weights)
system level    nn_autotrain, whole run          vs. a software run   (epoch, score, weights, answers)
```

---

## 5.2 The reference model (`tb/tb_ref_pkg.vhd`)

A **reference model** is a second, simpler implementation that we trust. In hardware projects it is also called a *golden model*.

It must be independent. Imagine that `round_shift` in `nn_pkg` had a bug, and the reference used the same function. Then both sides would make the same mistake, and the test would pass. So the reference does its own rounding, with plain integers:

```vhdl
function floor_div (a, b : integer) return integer is
  variable q : integer := a / b;
begin
  if (a mod b) /= 0 and ((a < 0) /= (b < 0)) then
    q := q - 1;
  end if;
  return q;
end function;
```

Why is this needed? VHDL's `/` cuts towards zero, but the hardware shift rounds *down*:

```
-24 / 16 = -1.5     VHDL "/"  gives -1
                    a shift   gives -2      so floor_div subtracts 1
```

| Subprogram | What it does |
|---|---|
| `ref_neuron(x, w, b, act)` | One neuron |
| `ref_forward(…)` | The whole network, any depth |
| `ref_train_step(…)` | Forward, backprop and update. Changes `w` and `b` in place. |
| `ref_predict(…)` | Only the outputs |
| `ref_sat`, `ref_rshift`, `ref_deriv` | Saturate, round, slope |

One surprise: the back-sum uses the type `real` (floating point). A 32-bit integer could overflow when many products are added. A `real` is exact for whole numbers up to 2^53, so nothing is lost.

---

## 5.3 The test benches

All six check themselves. They print `PASS` or `FAIL` and then stop with `std.env.finish`. You never have to compare waves by eye.

| Test bench | What is checked |
|---|---|
| `tb_activation` | ReLU, sigmoid and both slopes, for **all 256** inputs |
| `tb_neuron` | 200 random cases, some with extreme values. `done` comes exactly N + 2 clocks after `start`. |
| `tb_layer` | 100 random cases. The latency. And that the layer really copied its input. |
| `tb_nn_top` | The four XOR patterns |
| `tb_nn_trainer` | A whole training. All parameters after every step. Must converge. |
| `tb_nn_autotrain` | Only `go` is pressed. Same epoch, score, weights and answers as a software run. |

Three ideas are worth copying into your own test benches.

**Idea 1: test everything if you can.** `tb_activation` simply tries all inputs:

```vhdl
for v in -128 to 127 loop
  x <= to_signed(v, DATA_WIDTH);
  wait for 10 ns;
```

An 8-bit input has only 256 values, so there is no reason to pick a few.

**Idea 2: random, but with extreme cases.** A neuron has far too many input combinations to try them all. So `tb_neuron` uses random numbers. But small random numbers only rarely reach the saturation limits. So every tenth test uses the full range:

```vhdl
if tc mod 10 = 0 then
  rand_int(s1, s2, -128, 127, xs(m)); rand_int(s1, s2, -128, 127, ws(m));
```

The random numbers come from a fixed seed. So a failing test fails again in the next run, and you can study it.

**Idea 3: be mean.** Right after `start`, `tb_layer` destroys the input:

```vhdl
start <= '0';
x_in  <= (others => to_signed(-1, DATA_WIDTH));   -- must not affect the result
```

If the layer had not copied its input, the result would now be wrong. You will see below how valuable these two lines are.

---

## 5.4 Do the tests really work? Mutation tests

A smoke detector that never beeps is either lucky or broken. To find out, you make smoke. In verification, this is called a **mutation test**: put a bug in on purpose, and see if a test fails.

I changed one line at a time in a scratch copy and ran the test benches again:

| Bug | Changed line |
|---|---|
| **A** ReLU slope is always 1 | `d_out <= ONE_D;` in `activation_deriv` |
| **B** `round_shift` forgets the half | no `+ shift_left(…)` in `nn_pkg` |
| **C** Only the back-sum is not rounded (the bug of 5.1) | `shift_right` in `BP_MUL` of `nn_trainer` |
| **D** The layer uses `x_in` and not its copy | `x_sel <= x_in(idx);` in `layer` |

The result:

| Test bench | A | B | C | D |
|---|---|---|---|---|
| `tb_activation` | **FAIL** (129 errors) | pass | pass | pass |
| `tb_neuron` | pass | **FAIL** (63) | pass | pass |
| `tb_layer` | pass | **FAIL** (101) | pass | **FAIL** (383) |
| `tb_nn_top` | pass | pass | pass | pass |
| `tb_nn_trainer`, XOR | **FAIL** (step 1) | **FAIL** | **FAIL** (step 1) | **pass!** |

Every bug is caught by at least one test. Now read the table slowly. It teaches three things:

1. **Bug C converged after 21 epochs in VHDL too.** Only the bit-exact comparison failed. This is section 5.1 in real hardware.
2. **Bug D passes the biggest test.** `tb_nn_trainer` keeps `x_in` still during the whole calculation, so the missing copy does not matter there. Only the mean `tb_layer` sees it. *Big tests do not replace small ones.*
3. **`tb_nn_top` catches none of them.** It uses only round numbers such as 1.0 and 2.0, so rounding never matters. *Easy numbers make weak tests.*

For bug A, 129 errors is exactly right: 128 negative inputs plus the zero should have slope 0.

### More evidence from the project's history

- **Second hidden layer.** A bug placed only in the slope of the *second* hidden layer was caught by PARITY3 and CIRCLE, but not by XOR. That is correct, because XOR has only one hidden layer. It is the reason why the project has deep datasets.
- **Old against new.** When `nn_trainer` was changed from 2 layers to any depth, all 88 weight snapshots of the XOR run were identical to the old version.
- **Other topologies.** No dataset uses a network without a hidden layer, or with three of them. I tested (2, 1) and (4, 16, 8, 8, 3) with a scratch test bench, 200 training steps each: no difference from the reference.
- **Python.** `tools/nn_model.py` gives the same epoch counts as the VHDL for all five datasets: 22, 20, 32, 46, 29.

---

## 5.5 Running with GHDL (Ubuntu)

```sh
make                     # everything: 4 unit tests + 5 datasets x 2, about 100 s
make -j4                 # the same, four runs at a time
make quick               # unit tests + XOR, about 1 s
make tb_neuron           # one unit test
make train DS=PARITY3    # train one dataset
make train DS=XOR LR=3 EPOCHS=500      # with other settings
make auto DS=SEG7        # self-training run
make synth DS=SEG7       # can it become hardware?
make clean               # deletes build/ (your play*.py files too!)
```

A good habit: run `make quick` after every small change, and `make` before every commit.

The full run must print 14 lines with `PASS`:

```
tb_activation: PASS (256 inputs)
tb_neuron: PASS (200 vectors)
tb_layer: PASS (100 vectors)
tb_nn_top: PASS
tb_nn_trainer(XOR): PASS (every weight update matched the reference model)
...
tb_nn_autotrain(SEG7): PASS (same epoch, weights and answers as the reference model)
```

### What `make` does for you

By hand, it is these commands:

```sh
mkdir -p build
ghdl -a --std=08 --workdir=build nn_pkg.vhd datasets_pkg.vhd weights_pkg.vhd mac_unit.vhd \
     activation_relu.vhd activation_sigmoid.vhd activation_deriv.vhd neuron.vhd layer.vhd \
     nn_top.vhd nn_trainer.vhd nn_autotrain.vhd nn_train_top.vhd tb/tb_ref_pkg.vhd \
     tb/tb_activation.vhd tb/tb_neuron.vhd tb/tb_layer.vhd tb/tb_nn_top.vhd \
     tb/tb_nn_trainer.vhd tb/tb_nn_autotrain.vhd
ghdl --elab-run --std=08 --workdir=build tb_nn_trainer -gDATASET=XOR --ieee-asserts=disable-at-0
```

`make` also remembers what is already compiled. It compiles again only when a source file has changed.

### How to read a failure

Bug C printed this:

```
weights differ from reference model after epoch 1, sample 0
```

Read it like a detective:

- *epoch 1, sample 0*: it is wrong from the very first step, so it is a basic mistake and not a rare case;
- do the unit tests pass? Then the neuron and the layer are fine, and the bug is in the training part;
- now open the waveform, go to the first training step after the second reset, and compare it with the table in [chapter 2](02-execution-flow.md#24-level-2-one-sample-inside-nn_trainer). That table was made for the input (1, 1), which is sample **3**. For sample 0, calculate the values with `play3.py`.

---

## 5.6 Reading the waveform

```sh
make wave TB=tb_nn_trainer DS=XOR
gtkwave build/tb_nn_trainer.ghw
```

The file is about 0.4 MB for XOR and about 4 MB for PARITY3. For CIRCLE it would be very large.

**Solved example: find the first real training step.**

1. Add `clk`, `rst`, `start`, `train`, `done`, `epoch` and, from `u_dut`, `state`.
2. Ignore everything before the *second* time `rst` is high. That was only the latency test.
3. Look for the next `start`. `epoch` is 1 and `train` is 1.
4. Zoom in until you can read the state names:

```
clk     _|‾|_|‾|_|‾|_ ... _|‾|_|‾|_|‾|_|‾|_ ...
start   _|‾‾|________ ... _________________
state    idle |fwd            |out_|bp_a|bp_m|bp_a ...  |upd        |fini|idle
prod     0                     ....  <- one product per clock
```

| Question | Signals (inside `u_dut`) |
|---|---|
| Is it learning? | In the test bench: `epoch`, `n_correct`, `max_err`, `sum_abs_err` |
| Where is the trainer? | `state` |
| Which weight is it working on? | `l_cnt`, `k_cnt`, `j_cnt`, `w_addr` |
| Values of the forward pass | `acts` (first the inputs, last the outputs) |
| When does each layer start? | `lstart` |
| Backprop | `mul_a`, `mul_b`, `prod`, `bacc`, `d` |
| Weights | `wm`, `bm` |
| Inside one neuron | `g_layer(0)/u_layer/g_neurons(0)/u_neuron/acc` |

Show the values as **signed decimal**. Then divide: `acts` by 16, `d` by 256, `wm` by 4096. Example: `wm(0) = 1528` means 1528/4096 = 0.373.

---

## 5.7 ModelSim and Vivado

**ModelSim / Questa.** [Chapter 7](07-modelsim-tutorial.md) is a step-by-step tutorial. The full test is `vsim -c -do sim/regress.do`. See [7.6](07-modelsim-tutorial.md#76-running-without-the-gui). On 2026-12-10, all 14 runs passed with ModelSim – Intel FPGA Edition 2020.1 on Windows, with the same results as GHDL.

**Vivado.** The script `sim/vivado.tcl` has **never been run**, because Vivado was not available:

```
vivado -mode gui   -source sim/vivado.tcl -tclargs tb_nn_trainer CIRCLE
vivado -mode batch -source sim/vivado.tcl                       # tb_nn_trainer, XOR
```

It creates `build/vivado_proj`, sets every file to VHDL 2008, sets the `DATASET` generic, and runs the simulation. If Vivado rejects the text `DATASET=CIRCLE`, try `DATASET=\"CIRCLE\"`, or change the default value of `DATASET` in the test bench.

The synthesis top is `nn_top`. For the self-training system:

```tcl
set_property top nn_train_top [current_fileset]
set_property generic {DATASET=PARITY3} [current_fileset]
```

## 5.8 What is *not* proven

An honest engineer also lists what was not checked:

- **No timing.** We do not know the highest clock speed, or how much of an FPGA the design fills. `make synth` only shows that the code *can* become hardware.
- **Vivado is untested.**
- **One author.** The reference model was written by the same author as the design. If the *idea* was wrong, both would be wrong in the same way. The Python model is a translation of the reference, so it is not a third opinion either.
- **Tests do not prove everything.** They show that these cases work.

## 5.9 Common mistakes

| Mistake | Why it is wrong | Correct |
|---|---|---|
| "It converges, so it is correct" | Training hides small errors | Compare bit for bit |
| The reference uses functions of the design | A shared bug stays hidden | Write it independently |
| Only easy numbers in tests | Rounding is never used | Random and extreme values |
| Only running the big test | Bug D passes it | Keep the unit tests |
| Never seeing a test fail | You do not know if it works | Inject a bug |
| Studying the first step in the waveform | It is the latency test | Start after the second reset |

## 5.10 Summary

| Remember this | Detail |
|---|---|
| Learning hides bugs | A broken trainer needed 21 epochs, the correct one 22 |
| Reference model | Independent, simple, compared after every step |
| Unit → network → training → system | Small tests tell you *where* the bug is |
| Mutation test | Break it on purpose, and a test must fail |
| `make quick` / `make` | After every change / before every commit |
| 14 × PASS | The result you need |

## 5.11 Exercises

1. `ref_rshift(-40, 4)`: calculate it with `floor_div`.
2. Someone breaks saturation: large values now wrap around. Which test benches do you expect to catch it, and why?
3. Why can `tb_nn_autotrain` find errors that `tb_nn_trainer` cannot?
4. In `play5.py`, make another bug: set the slope to 256 even for silent neurons. (Hint: write your own copy of `train_step`.) How many steps are wrong?
5. Copy the project to another folder. Inject bug D, and run `make tb_layer` and `make train DS=XOR`.

**Solutions**

1. (−40 + 8) = −32, and −32/16 = −2 with no remainder, so the result is **−2**.
2. I tried it. `tb_neuron` fails with 31 errors and `tb_layer` with 12, because their random sums sometimes leave the 8-bit range. `tb_activation` and `tb_nn_top` pass, because their values never overflow. And `tb_nn_trainer` with XOR **passes too**: its numbers stay small. Again, the big test does not replace the small ones.
3. It also tests the sequencer: the ROM addresses, the order of the samples, the scoring and the stop rule. In `tb_nn_trainer`, the test bench does those jobs.
4. **All of them**, and this time the network does not learn XOR even in 3000 epochs. The first difference is in step 1, in only 1 parameter. So some bugs destroy the learning and some hide behind it. You cannot know beforehand which kind you have.
5. `tb_layer` prints `FAIL, 383 errors`, but `tb_nn_trainer(XOR)` prints `PASS`.

**Next:** [chapter 6](06-extending.md). Now that you have tests you can trust, you can change the design without fear.
