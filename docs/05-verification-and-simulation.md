# 5. Verification and simulation

In [chapter 4](04-training-and-datasets.md) all five datasets converged. So the hardware is correct, right?

**No!** In this chapter you will see a broken trainer that learns XOR even *faster* than the correct one. **Verification** means checking carefully that a design does what it should. "It seems to learn" is not enough.

**After this chapter you can:**

- explain why learning is a bad test for a learning machine;
- read, run and trust the six test benches;
- inject a bug on purpose, and find out which test catches it;
- find the interesting signals in a waveform.

**You need from before:** the training step (chapter 3), the test bench loop (chapter 2), and `play1.py` and `play3.py`.

The solutions to all **Your turn** exercises are in section 5.11.

---

## 5.1 Why "it learns" is not enough

**The problem.** Think of a person who walks home with a slightly wrong map. At every corner they look around and correct their way. They arrive, perhaps even faster. But the map is still wrong. Training works the same way: it corrects itself, and so it hides errors.

### Tiny example: one missing rounding

In chapter 3, the blame for hidden neuron 0 was 265392, and we divided it by 4096:

```
correct:  (265392 + 2048) / 4096 = 65.29  -> 65
bug:       265392         / 4096 = 64.79  -> 64          someone forgot to add the half
```

Only 1 unit of 1/256 is wrong. Which numbers does this change after one training step?

```
                    correct delta    bug       (without the half)
hidden neuron 0           65          64       265392/4096  =  64.79  cut
hidden neuron 1          -58         -58      -235872/4096  = -57.59  down gives -58: no difference!
hidden neuron 2           50          50       206496/4096  =  50.41  no difference
hidden neuron 3          -43         -44      -176976/4096  = -43.21  down gives -44
```

So the bug is not even visible in every neuron.

### Harder example: train with this bug

This Python program trains XOR twice, once correctly and once with the bug. Save it as `build/play5.py`, next to `play1.py` and `play3.py`:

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

**Question:** The program says "3 parameters differ" after step 1. Why only 3?
**Answer:** The first sample is `(0, 0)`. Its inputs are 0, so the hidden *weights* do not change at all. Only the hidden *biases* can show a wrong delta, and three of the four neurons are active for this sample.

### Edge case: a bug that does destroy the learning

Set the ReLU slope to 1 even for silent neurons. Now XOR is not learned in 3000 epochs, and all 12000 steps are wrong. So some bugs destroy the learning, and others hide behind it. **You cannot know beforehand which kind you have.**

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

**Question:** Why "bit for bit"? A difference of 1/4096 does not matter for the result.
**Answer:** If you allow small differences, you must decide how small. Then the bug above would pass, because its first error is tiny. "Exactly equal" is a rule that needs no judgement, and it works because both sides use only integers.

### The levels

Small blocks are tested first. If a big test fails, you then know that the small blocks are fine.

```
unit level      activation, neuron, layer        vs. ref_relu / ref_sigmoid / ref_neuron
network level   nn_top (fixed weights)           vs. the XOR truth table
training level  nn_trainer, every SGD step       vs. ref_train_step   (all weights)
system level    nn_autotrain, whole run          vs. a software run   (epoch, score, weights, answers)
```

**Your turn 1.** The blame sum is −206496, and the bug cuts without the half. Does the delta differ from the correct one?

---

## 5.2 The reference model (`tb/tb_ref_pkg.vhd`)

**Why we need it.** To say "this number is wrong", you must know the right one. A **reference model** is a second, simpler implementation that we trust. In hardware projects it is also called a *golden model*. ("Trust" is a careful word here. See section 5.8.)

It must be independent:

```
 good:   design uses round_shift            reference has its own rounding     a bug shows up
 bad:    design uses round_shift  ◄── same function ──►  reference             both make the same
                                                                               mistake: test passes!
```

So the reference does its own rounding, with plain integers:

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

VHDL's `/` cuts towards zero, but the hardware shift rounds *down*. Three examples:

```
 37 / 16  =  2.31     "/" gives  2     down gives  2      the same: nothing to do
-24 / 16  = -1.5      "/" gives -1     down gives -2      different: floor_div subtracts 1
-32 / 16  = -2        "/" gives -2     down gives -2      no remainder: nothing to do (edge case)
```

This is exactly what the `if` says: there is a remainder, *and* the two signs are different.

| Subprogram | What it does |
|---|---|
| `ref_neuron(x, w, b, act)` | One neuron |
| `ref_forward(…)` | The whole network, any depth |
| `ref_train_step(…)` | Forward, backprop and update. Changes `w` and `b` in place. |
| `ref_predict(…)` | Only the outputs |
| `ref_sat`, `ref_rshift`, `ref_deriv` | Saturate, round, slope |

**Question:** Why is the back-sum in `ref_train_step` computed with the type `real` (floating point)?
**Answer:** A 32-bit integer could overflow when many products are added. A `real` is exact for whole numbers up to 2^53, so nothing is lost.

**Question:** If the reference model is right and simple, why not put *it* on the chip?
**Answer:** It is written like a program. It does a whole training step "at once", with loops and divisions. As hardware it would be huge and very slow. A reference must be simple to *read*, not good to build.

**Your turn 2.** Compute `floor_div(-7, 2)` and `floor_div(7, 2)`.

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

### Idea 1: test everything, if you can

`tb_activation` simply tries all inputs:

```vhdl
for v in -128 to 127 loop
  x <= to_signed(v, DATA_WIDTH);
  wait for 10 ns;
```

When is this possible?

```
one 8-bit input                          256 cases           easy
two 8-bit inputs                      65 536 cases           still easy
a neuron: 5 inputs, 5 weights, 1 bias    2^88 cases          impossible, for ever
```

**Question:** Why wait 10 ns after changing `x`?
**Answer:** The block has no clock, but the simulator must have time to compute the new output. Without the `wait`, the test would read the old one.

### Idea 2: random, but with extreme cases

A neuron has far too many cases, so `tb_neuron` uses random numbers. But small random numbers only rarely reach the saturation limits. So every tenth test uses the full range:

```vhdl
if tc mod 10 = 0 then
  rand_int(s1, s2, -128, 127, xs(m)); rand_int(s1, s2, -128, 127, ws(m));
```

With 200 tests, 20 of them are extreme:

```
a normal test:    x and w between -32 and 32         the largest product is 32*32 = 1024
an extreme test:  x and w between -128 and 127       products up to 16384: the result often saturates
```

**Question:** If the numbers are random, can the test pass today and fail tomorrow?
**Answer:** No. They come from a fixed seed. So a failing test fails again in the next run, and you can study it.

### Idea 3: be mean

Right after `start`, `tb_layer` destroys the input:

```vhdl
start <= '0';
x_in  <= (others => to_signed(-1, DATA_WIDTH));   -- must not affect the result
```

If the layer had not copied its input, the result would now be wrong. You will see below how valuable this line is.

**Question:** Is this fair? A normal user would not do that.
**Answer:** The interface promises that `x_in` is read only in the start clock. A test must check the *promise*, not only the usual use.

**Your turn 3.** A block has two 4-bit inputs. Would you test it with random numbers or completely?

---

## 5.4 Do the tests really work? Mutation tests

**Why we need them.** A smoke detector that never beeps is either lucky or broken. To find out, you make smoke. In verification, this is called a **mutation test**: put a bug in on purpose, and see if a test fails.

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

The number in brackets is the number of errors that were reported.

**Read three cases:**

- **Bug A (tiny).** `tb_activation` tries 256 inputs. 128 are negative and one is zero. For these 129 the slope should be 0, and the bug gives 1. So 129 errors is exactly right.
- **Bug C (harder).** All unit tests pass, because the bug is inside the trainer. In VHDL too, the network converged after 21 epochs. Only the bit-exact comparison failed. This is section 5.1 in real hardware.
- **Bug D (the surprise).** It passes the biggest test! `tb_nn_trainer` keeps `x_in` still during the whole calculation, so the missing copy does not matter there. Only the mean `tb_layer` sees it.

Two lessons:

1. *Big tests do not replace small ones.*
2. **`tb_nn_top` catches none of the four.** It uses only round numbers such as 1.0 and 2.0, so rounding never matters. *Easy numbers make weak tests.*

**Question:** Should I then delete `tb_nn_top`?
**Answer:** No. It finds other bugs, for example layers that are connected wrongly, or a wrong weight in `weights_pkg`. It is only weak against *these* four.

**Question:** All four bugs were caught. Does this prove that every bug will be caught?
**Answer:** No. It shows that these four kinds are caught. But a test bench that has failed at the right moment deserves more trust than one that has never failed.

### More evidence from the project's history

- **Second hidden layer.** A bug placed only in the slope of the *second* hidden layer was caught by PARITY3 and CIRCLE, but not by XOR. That is correct, because XOR has only one hidden layer. It is the reason why the project has deep datasets.
- **Old against new.** When `nn_trainer` was changed from 2 layers to any depth, all 88 weight snapshots of the XOR run were identical to the old version.
- **Other topologies.** No dataset uses a network without a hidden layer, or with three of them. I tested (2, 1) and (4, 16, 8, 8, 3) with a scratch test bench, 200 training steps each: no difference from the reference.
- **Python.** `tools/nn_model.py` gives the same epoch counts as the VHDL for all five datasets: 22, 20, 32, 46, 29.

**Your turn 4.** Somebody writes `idx <= 1` instead of `idx <= 0` in the start clock of the layer. Which test benches should fail?

---

## 5.5 Running with GHDL (Ubuntu)

```sh
make                     # everything: 4 unit tests + 5 datasets x 2, about 100 s
make -j4                 # the same, four runs at a time: 47 s in my last run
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

**Question:** Why 14?
**Answer:** 4 unit tests, plus 5 datasets in `tb_nn_trainer`, plus 5 datasets in `tb_nn_autotrain`. 4 + 5 + 5 = 14.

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

**Tiny example.** `tb_activation` with bug A printed lines like this one:

```
derivative mismatch at x = -128
```

One block, one input. You know immediately where to look.

**Harder example.** Bug C printed this:

```
weights differ from reference model after epoch 1, sample 0
```

Read it like a detective:

- *epoch 1, sample 0*: it is wrong from the very first step, so it is a basic mistake and not a rare case;
- do the unit tests pass? Then the neuron and the layer are fine, and the bug is in the training part;
- now open the waveform, go to the first training step after the second reset, and compare it with the table in [chapter 2](02-execution-flow.md#24-level-2-one-sample-inside-nn_trainer). That table was made for the input (1, 1), which is sample **3**. For sample 0, use the numbers of the third example in [chapter 3](03-fixed-point-and-math.md#a-third-example-all-inputs-are-zero).

**Edge case: a message that is not an error.** At time 0 you may see warnings about a *metavalue*. This means that a signal is still `'U'`, because there was no reset yet. At `0 ps` this is harmless. At any later time it is a real problem.

**Question:** One bug gives hundreds of error lines. Which one should I read?
**Answer:** The first one. After one wrong weight, all following steps are wrong too.

---

## 5.6 Reading the waveform

**Why?** A test tells you *that* something is wrong. The waveform shows you *when* it starts.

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

Show the values as **signed decimal**. Then divide by the factor of the format:

```
acts(6)  =    9      9 / 16       =  0.5625      an output
d(4)     =  144    144 / 256      =  0.5625      a delta
wm(0)    = 1528   1528 / 4096     =  0.373       a master weight
```

**Question:** I see 247 where I expect a small negative number. What is wrong?
**Answer:** The viewer shows the signal as *unsigned*. 247 − 256 = −9. Change the display to signed decimal.

**Your turn 5.** You read `wm(9) = -1854`, `d(1) = -58` and `acts(5) = 13`. What are the real values?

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

**Question:** Why run the same tests in a second simulator?
**Answer:** Simulators have bugs too, and the VHDL standard leaves some freedom. If two independent programs give the same numbers, the result does not depend on one tool.

## 5.8 What is *not* proven

An honest engineer also lists what was not checked:

- **No timing.** We do not know the highest clock speed, or how much of an FPGA the design fills. `make synth` only shows that the code *can* become hardware.
- **Vivado is untested.**
- **One author.** The reference model was written by the same author as the design. If the *idea* was wrong, both would be wrong in the same way. The Python model is a translation of the reference, so it is not a third opinion either.
- **Tests do not prove everything.** They show that these cases work.

**Question:** The reference could be wrong in the same way as the design. Is there *any* independent check?
**Answer:** Partly. In chapter 3 you derived the formulas yourself, computed whole steps by hand and got the same integers. You also checked a slope by trying it out (1.462 against 1.466). This tests the *idea*, not only the code.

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

### Solutions to "Your turn"

1. Correct: (−206496 + 2048)/4096 = −49.9 → −50. Bug: −206496/4096 = −50.4 → −51. **Yes**, it differs by 1.
2. −7/2 = −3.5. There is a remainder and the signs differ, so −3 − 1 = **−4**. For 7/2 = 3.5 the signs are equal, so it stays **3**.
3. **Completely.** There are only 16 × 16 = 256 cases.
4. The layer would skip input 0. So `tb_layer`, `tb_nn_top` and both training test benches should fail: wrong sums, and the layer would also finish one clock early. `tb_activation` and `tb_neuron` contain no layer, so they pass.
5. −1854/4096 = **−0.453**. −58/256 = **−0.227**. 13/16 = **0.8125**.

### Solutions to the exercises

1. (−40 + 8) = −32, and −32/16 = −2 with no remainder, so the result is **−2**.
2. I tried it. `tb_neuron` fails with 31 errors and `tb_layer` with 12, because their random sums sometimes leave the 8-bit range. `tb_activation` and `tb_nn_top` pass, because their values never overflow. And `tb_nn_trainer` with XOR **passes too**: its numbers stay small. Again, the big test does not replace the small ones.
3. It also tests the sequencer: the ROM addresses, the order of the samples, the scoring and the stop rule. In `tb_nn_trainer`, the test bench does those jobs.
4. **All of them**, and this time the network does not learn XOR even in 3000 epochs. The first difference is in step 1, in only 1 parameter. So some bugs destroy the learning and some hide behind it. You cannot know beforehand which kind you have.
5. `tb_layer` prints `FAIL, 383 errors`, but `tb_nn_trainer(XOR)` prints `PASS`.

**Next:** [chapter 6](06-extending.md). Now that you have tests you can trust, you can change the design without fear.
