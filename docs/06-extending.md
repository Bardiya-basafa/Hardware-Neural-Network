# 6. Extending the design

You understand the design (chapters 1 to 3), you can train it (chapter 4), and you have tests you can trust ([chapter 5](05-verification-and-simulation.md)). Now you can change it.

**After this chapter you can:**

- build networks of other shapes, and know the limits;
- add a new activation function, from the idea to a passing test;
- estimate the cost of a bigger network *before* you build it;
- put the self-training network on a board.

The sections go from easy to hard:

```
no RTL change ───────────────────────────────────────────► big redesign
6.1 topology   6.2 deeper    6.3 new        6.4 number   6.5 block RAM
               nn_top        activation     formats      6.6 momentum
```

**The golden rule for every change:** the arithmetic exists three times. Change all three, or the bit-exact test fails:

| Copy | File |
|---|---|
| The hardware | `nn_trainer.vhd`, `activation_*.vhd`, `nn_pkg.vhd` |
| The VHDL reference | `tb/tb_ref_pkg.vhd` |
| The Python model | `tools/nn_model.py` |

Work in this order: Python (is it a good idea?) → reference → hardware → `make`.

---

## 6.1 A different topology

**Simple example.** You want 4 inputs, three hidden layers and 3 outputs. You write only this:

```vhdl
u_net : entity work.nn_trainer
  generic map (
    LAYER_SIZES => (4, 16, 8, 8, 3),               -- 3 hidden layers
    HIDDEN_ACT  => "RELU",
    OUTPUT_ACT  => "SIGMOID",
    LR_SHIFT    => 3,
    W_INIT      => init_weights((4, 16, 8, 8, 3), 42),
    B_INIT      => init_biases((4, 16, 8, 8, 3)))
  port map (...);
```

What do you get? Calculate it before you build it:

```
weights   4*16 + 16*8 + 8*8 + 8*3   = 64 + 128 + 64 + 24        = 280
biases    16 + 8 + 8 + 3                                        =  35

forward   (4+2) + (16+2) + (8+2) + (8+2)                        =  44
out delta 3                                                     =   3
hidden    16*(8+1) + 8*(8+1) + 8*(3+1)  = 144 + 72 + 32         = 248
update    16*(4+1) + 8*(16+1) + 8*(8+1) + 3*(8+1)
          = 80 + 136 + 72 + 27                                  = 315
finish                                                          =   1
                                                          total = 611 clocks
```

I built this network in a scratch test bench. It has 280 weights and 35 biases and takes 611 clocks, and 200 training steps matched the reference model bit for bit.

The general formula is in [chapter 1](01-architecture.md#17-nn_trainer--trainable-network-of-any-depth). To give a *dataset* another shape, change its line in `ds_layers` (`datasets_pkg.vhd`), and the same entry in `tools/nn_model.py`.

**The limits:**

| Limit | Why |
|---|---|
| At least 2 entries in `LAYER_SIZES` | A network needs an input and an output. `(2, 1)` works: it has no hidden layer. |
| At most 256 inputs per neuron | The accumulator has 8 guard bits, and 2^8 = 256 |
| At most 256 neurons above a hidden neuron | `bacc` also has 8 extra bits |

**Your turn.** How many weights and biases does (5, 10, 2) have? (Answer: 50 + 20 = **70** weights, 10 + 2 = **12** biases.)

---

## 6.2 A deeper fixed-weight inference network

`nn_top` has two layers. We put a third one in the middle. To check it easily, the new layer just **copies** its inputs, so the answers must stay the same.

```
before:  x ─► layer 1 ─► (h0, h1) ─────────────────────────► layer 2 ─► y
after:   x ─► layer 1 ─► (h0, h1) ─► layer 2: copy ─► (h0, h1) ─► layer 3 ─► y
```

How does a layer copy? Neuron 0 needs `1·h0 + 0·h1`, and neuron 1 needs `0·h0 + 1·h1`. So the weights are 1, 0, 0, 1.

**Step 1.** In `weights_pkg.vhd`, the old layer 2 becomes layer 3:

```vhdl
constant L2_WEIGHTS : data_array_t(0 to NN_HIDDEN * NN_HIDDEN - 1) := (
  q(1.0), q(0.0),         -- neuron 0 copies h0
  q(0.0), q(1.0)          -- neuron 1 copies h1
);
constant L2_BIASES  : data_array_t(0 to NN_HIDDEN - 1) := (
  q(0.0), q(0.0)
);
constant L3_WEIGHTS : data_array_t(0 to NN_HIDDEN * NN_OUTPUTS - 1) := (
  q(1.0), q(-2.0)         -- output neuron 0
);
constant L3_BIASES  : data_array_t(0 to NN_OUTPUTS - 1) := (
  0 => q(0.0)
);
```

**Step 2.** In `nn_top.vhd`, add the signals `l2_out` and `l2_done`, and chain three layers:

```vhdl
u_layer2 : entity work.layer
  generic map (N_INPUTS => NN_HIDDEN, N_NEURONS => NN_HIDDEN, ACTIVATION => "RELU")
  port map (clk => clk, rst => rst, start => l1_done, x_in => l1_out,
            w_in => L2_WEIGHTS, b_in => L2_BIASES, y_out => l2_out, done => l2_done);

u_layer3 : entity work.layer
  generic map (N_INPUTS => NN_HIDDEN, N_NEURONS => NN_OUTPUTS, ACTIVATION => "RELU")
  port map (clk => clk, rst => rst, start => l2_done, x_in => l2_out,
            w_in => L3_WEIGHTS, b_in => L3_BIASES, y_out => y_out, done => done);
```

**Step 3.** Test it with `make tb_nn_top`. I ran it: all four XOR answers are the same, and it says `PASS`. The network now takes 12 clocks, because the new layer adds 2 + 2 = 4 to the old 8.

For many layers, do not write each one by hand. Copy the loop `g_layer` from `nn_trainer.vhd:175`, which chains any number of them.

---

## 6.3 A new activation function: tanh, step by step

**tanh** ("hyperbolic tangent") looks like a sigmoid, but goes from −1 to 1. So a hidden neuron can also say something *negative*, and it is never completely dead at 0.

```
   1 │          _______
     │        /
   0 │───────*───────► z
     │     /
  -1 │____/
```

**Solve one value.** z = 8 (0.5):

```
tanh(0.5) = 0.4621
0.4621 x 16 = 7.39  -> 7        so TANH_LUT[8] = 7   (0.4375)
```

**The slope, from the output.** For tanh, the slope is `1 − y²`. In integers, for y = 7:

```
1.0 in Q.8          = 256
y*y = 7*7 (Q.4*Q.4) =  49  in Q.8
slope               = 256 - 49 = 207    = 0.81
```

### Step 1: the table

An activation has two ports, exactly like `activation_relu`. This Python program prints the 256 numbers:

```python
import math
for row in range(0, 256, 16):
    values = [n if n < 128 else n - 256 for n in range(row, row + 16)]      # address -> z
    print(", ".join("%3d" % math.floor(16 * math.tanh(z / 16) + 0.5) for z in values) + ",")
```

Paste them into a new file `activation_tanh.vhd`, and remove the very last comma:

```vhdl
architecture rtl of activation_tanh is
  type lut_t is array (0 to 255) of integer range -16 to 16;
  constant TANH_LUT : lut_t := (
      0,   1,   2,   3,   4,   5,   6,   7,   7,   8,   9,  10,  10,  11,  11,  12,
     12,  13,  13,  13,  14,  14,  14,  14,  14,  15,  15,  15,  15,  15,  15,  15,
     -- ... 14 more rows from the Python program ...
  );
begin
  y_out <= to_signed(TANH_LUT(to_integer(unsigned(x_in))), DATA_WIDTH);
end architecture rtl;
```

Why not calculate the table in VHDL with `tanh` from `math_real`? I tried. It simulates fine, but `ghdl --synth` stops with `unhandled call to ieee function "TANH"`. Plain numbers always work.

### Step 2: connect it

In `neuron.vhd`, next to `g_relu` and `g_sigmoid`:

```vhdl
g_tanh : if ACTIVATION = "TANH" generate
  u_act : entity work.activation_tanh
    port map (x_in => act_in, y_out => act_out);
end generate g_tanh;
```

In `activation_deriv.vhd`, the slope:

```vhdl
g_tanh : if ACTIVATION = "TANH" generate
  -- 1 - y*y : y*y is Q.4 * Q.4 = Q.8, the same format as ONE_D
  d_out <= ONE_D - resize(y_in * y_in, DELTA_WIDTH);
end generate g_tanh;
```

In **both** files, also extend the condition of `g_bad` with `and ACTIVATION /= "TANH"`. This block stops the build when a name is unknown. If you forget it, your correct design is rejected.

### Step 3: the reference model

In `tb/tb_ref_pkg.vhd`, one new function chooses the activation. Put it before `ref_neuron`:

```vhdl
function ref_act (x : integer; act : string) return integer is
begin
  if act = "RELU" then return ref_relu(x);
  elsif act = "TANH" then return integer(round(16.0 * tanh(real(x) / 16.0)));
  else return ref_sigmoid(x); end if;
end function;
```

Use `ref_act` in `ref_neuron` and `ref_forward`, where they now choose between ReLU and sigmoid. And add the slope to `ref_deriv`:

```vhdl
elsif act = "TANH" then
  return 256 - y * y;                -- 1 - y^2 in Q.8
```

The reference may use the real `tanh`, because it is only simulated. And that makes it a true second opinion about your table.

### Step 4: switch it on, and add the file to the lists

- In `tb/tb_nn_trainer.vhd`, set `HID` to `"TANH"`. For the self-training system, change `HIDDEN_ACT` in `nn_train_top.vhd`, and `"RELU"` in `tb/tb_nn_autotrain.vhd`.
- Add `activation_tanh.vhd` to **four** lists, before `neuron.vhd`: the `Makefile`, `sim/modelsim.do`, `sim/regress.do` and `sim/vivado.tcl`.

### Step 5: does it work?

I built this in a scratch copy. Every weight matched the reference in all three runs, and `make synth` also completed:

| Dataset | ReLU (project) | tanh |
|---|---|---|
| XOR, rate 1/2 | 22 epochs | 68 epochs |
| BLOBS3, rate 1/4 | 46 epochs | 68 epochs |
| PARITY3 | 20 epochs (rate 1/8) | 147 epochs (rate 1/16) |

So tanh **works**, but it is **slower** here. Why? Look at the table: from z = 34 (2.125), the output is exactly 16. Then the slope is 256 − 256 = 0, and no blame passes through this neuron. The slope of an active ReLU is always 1. This is a real engineering result: a new feature can be correct and still not be better.

(These runs used the weights and rates that were chosen for ReLU. A sweep for tanh could make it look better.)

---

## 6.4 Other number formats

The widths are constants in `nn_pkg`, but they depend on each other. Think of gears that must fit:

```
FRAC_BITS = 4 ──x2──► DELTA_FRAC = 8 ──+4──► MASTER_FRAC = 12
```

| Rule | Why | Checked? |
|---|---|---|
| `DELTA_FRAC = 2 · FRAC_BITS` | `y·(1−y)` then has the delta format | Yes, in `activation_deriv` |
| `MASTER_FRAC = DELTA_FRAC + FRAC_BITS` | delta × input then has the master format | Yes, in `nn_trainer` |
| `MASTER_WIDTH = DELTA_WIDTH` | Weights and deltas share the same multiplier inputs | Only by an error when the widths do not match |
| Sigmoid table for Q4.4 | The table has 256 fixed numbers | Yes, in `activation_sigmoid` |

**Example: 6 fraction bits for the data.** Then:

```
FRAC_BITS   = 6      data_t:   4 whole + 6 fraction = 10 bits  (Q4.6, steps of 1/64)
DELTA_FRAC  = 12
MASTER_FRAC = 18     master_t: 4 whole + 18         = 22 bits
                     delta_t:  also 22 bits         = Q10.12
```

You also need:

- a new sigmoid table with 1024 entries: `round(64 / (1 + e^(−z/64)))`;
- new constants in `tb_ref_pkg` and `nn_model.py`, where 16, 256, 4096 and the shifts 4, 8 and 12 are written as plain numbers;
- a check of `datasets_pkg`: CIRCLE and BLOBS3 use Q4.4 integers such as −28.

I have only calculated this example, not built it.

---

## 6.5 Larger networks: where the limits are

**Solved example.** Can this design learn handwritten digits? Such a picture has 28 × 28 = 784 pixels. Take 784-32-10:

```
weights         784*32 + 32*10          = 25408
as flip-flops   25408 x 16 bits         = 406528 flip-flops      (far too many for a small FPGA)

training step   forward  786 + 34       =   820
                out delta               =    10
                hidden   32 x 11        =   352
                update   32*785 + 10*33 = 25450
                finish                  =     1
                                          26633 clocks = 0.27 ms at 100 MHz
60000 pictures  x 0.27 ms               = 16 s per training pass
```

So the *time* would be acceptable, but the *memory* is a problem. And 784 inputs break the limit of 256, so `ACC_GUARD` must grow to 10 (2^10 = 1024).

Look where the time goes: 25450 of 26633 clocks are `UPD`. That is 96 %. Two changes would help:

**1. Weights in block RAM.** A *block RAM* is a memory block inside the FPGA. It is much denser than flip-flops, but it gives only one or two words per clock. The layer needs one weight for *every* neuron in each clock. So put these weights side by side in one wide word:

```
address   word (one weight per neuron)
  idx 0   | w(n0,0) | w(n1,0) | ... | w(n31,0) |      <- one read serves all 32 neurons
  idx 1   | w(n0,1) | w(n1,1) | ... | w(n31,1) |
```

**2. More multipliers.** With one multiplier per neuron, `UPD` could correct a whole word at once. The 32·785 = 25120 clocks of layer 0 would become about 785.

Both fit together well, but the FSM of `nn_trainer` must be rewritten.

---

## 6.6 Momentum and mini-batches

### Momentum

**Simple example.** Plain SGD forgets everything after each step. *Momentum* behaves like a rolling ball. It keeps a part of its last speed `v`. Take three equal steps of 8, and keep half of the speed:

```
step   v = v/2 + 8          weight moves by v (plain SGD: always 8)
 1     0   + 8 = 8           8
 2     4   + 8 = 12          12
 3     6   + 8 = 14          14          -> it speeds up, towards 16
```

If the steps point in different directions, they partly cancel, and the ball does not shake so much.

**The rule:** `v ← β·v + lr·g`, then `w ← w − v`. Here `g` is delta × input, and `β` is the part we keep. `β = 1/2` is a shift. `β = 3/4` is also cheap: `v − v/4`.

Save this as `build/play6.py`, next to `play1.py` and `play3.py`:

```python
# play6.py - SGD with momentum, using only shifts
from play1 import W, B, forward, round_shift, saturate
from play3 import SAMPLES, train_step

def gradients(p, x, t):
    """delta x input for every parameter (Q.12)."""
    w, b = p[:12], p[12:]
    _, h, _ = forward(w, b, x)
    d2, d1 = train_step(list(w), list(b), x, t)     # on copies: we only want the deltas
    g_hidden = [d1[k] * x[j] for k in range(4) for j in range(2)]
    g_output = [d2 * h[j] for j in range(4)]
    return g_hidden + g_output + [d * 16 for d in d1] + [d2 * 16]

def train(lr_shift, momentum):
    p = list(W) + list(B)                           # 12 weights, then 5 biases
    v = [0] * len(p)
    for epoch in range(1, 3001):
        for x, t in SAMPLES:
            g = gradients(p, x, t)
            for i in range(len(p)):
                old = round_shift(v[i], 1) if momentum else 0        # beta = 1/2
                v[i] = saturate(old + round_shift(g[i], lr_shift), 16)
                p[i] = saturate(p[i] - v[i], 16)
        ys = [forward(p[:12], p[12:], x)[2][0] for x, _ in SAMPLES]
        if max(abs(y - t) for y, (_, t) in zip(ys, SAMPLES)) <= 4:
            return epoch
    return None

if __name__ == "__main__":
    for lr in (1, 2, 3, 4):
        print("rate 1/%-2d  plain: %3s epochs   momentum: %3s epochs"
              % (2 ** lr, train(lr, False), train(lr, True)))
```

It prints:

```
rate 1/2   plain:  22 epochs   momentum:  11 epochs
rate 1/4   plain:  46 epochs   momentum:  23 epochs
rate 1/8   plain: 101 epochs   momentum:  51 epochs
rate 1/16  plain: 197 epochs   momentum: 100 epochs
```

Momentum needs half of the epochs. But be careful with this result! In the example above, `v` grew towards 16, which is *twice* the plain step. So momentum with β = 1/2 is similar to a doubled learning rate. Compare: 1/4 with momentum (23) is almost the same as plain 1/2 (22). The clear gain is 11 epochs at rate 1/2, because plain SGD with rate 1 did not converge at all (chapter 4).

**In hardware** you need one more 16-bit register `v` for every parameter, and a change in `sgd_step`. The number of clocks can stay the same. Again, change `ref_train_step` and `nn_model.py` too.

### Mini-batches

**Simple example.** Three samples want to change the same weight by +8, −4 and +5:

```
batch size 1 (now):   w + 8,  then - 4,  then + 5       3 updates
batch size 3:         collect 8 - 4 + 5 = 9, then w + 9   1 update
```

In hardware: add one accumulator per parameter. In `UPD`, add to the accumulator and not to the weight. After every B samples, apply the sum and clear it. The accumulator must be wide enough for B additions.

---

## 6.7 Putting it on a board

`nn_train_top` is the top level for an FPGA. But a board has buttons, switches and LEDs, not `data_array_t` ports. So we need a small shell:

```
                 ┌────────────────────── board_top ──────────────────────┐
 btn_go  ───────►│ synchronise ─► one pulse ─► go ─┐                     │
 btn_ask ───────►│ synchronise ─► one pulse ─► q_start ─► nn_train_top   │
 sw(1..0) ──────►│ 0 → 0,  1 → 16 ───────────► q_x ─┘         │          │
 led(0) training,│ (1) finished, (2) converged  ◄─────────────┤          │
 led(3) answer ◄─│ remember (q_y >= 8) when q_done ◄──────────┘          │
                 └───────────────────────────────────────────────────────┘
```

**Problem 1: a button is slow and not in step with the clock.** You press for about 100 ms, which is 10 million clocks at 100 MHz. But `go` should be a pulse of one clock. The solution uses three flip-flops:

```
clock     1  2  3  4  5  6  7
button    0  1  1  1  1  1  0
s(0)      0  0  1  1  1  1  1        first flip-flop
s(1)      0  0  0  1  1  1  1        second: now safely in step with the clock
s(2)      0  0  0  0  1  1  1        third: the past
pulse     0  0  0  1  0  0  0        s(1) and not s(2)
```

**The complete shell:**

```vhdl
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.nn_pkg.all;

entity board_top is
  port (
    clk     : in  std_logic;
    rst     : in  std_logic;
    btn_go  : in  std_logic;                       -- start the training
    btn_ask : in  std_logic;                       -- ask the trained network
    sw      : in  std_logic_vector(1 downto 0);    -- the two XOR inputs
    led     : out std_logic_vector(3 downto 0)     -- answer, converged, finished, training
  );
end entity board_top;

architecture rtl of board_top is
  signal go_s, ask_s   : std_logic_vector(2 downto 0) := (others => '0');
  signal go_p, ask_p   : std_logic;
  signal q_x           : data_array_t(0 to 1);
  signal q_y           : data_array_t(0 to 0);
  signal q_done, answer : std_logic := '0';
begin
  process (clk)
  begin
    if rising_edge(clk) then
      go_s  <= go_s(1 downto 0)  & btn_go;         -- 2 flip-flops to synchronise, 1 to remember
      ask_s <= ask_s(1 downto 0) & btn_ask;
      if q_done = '1' then
        if q_y(0) >= to_signed(8, DATA_WIDTH) then answer <= '1'; else answer <= '0'; end if;
      end if;
    end if;
  end process;
  go_p  <= go_s(1)  and not go_s(2);               -- '1' for one clock per press
  ask_p <= ask_s(1) and not ask_s(2);

  g_x : for i in 0 to 1 generate
    q_x(i) <= to_signed(16, DATA_WIDTH) when sw(i) = '1' else (others => '0');
  end generate;

  u_nn : entity work.nn_train_top
    generic map (DATASET => "XOR")
    port map (clk => clk, rst => rst, go => go_p,
              training => led(0), finished => led(1), converged => led(2), epoch => open,
              q_start => ask_p, q_x => q_x, q_y => q_y, q_done => q_done);
  led(3) <= answer;
end architecture rtl;
```

- `answer` is a register, because `q_done` is high for only one clock. Without it, the LED would flash for 10 ns, and nobody would see it.
- The LEDs `led(0)` to `led(2)` come directly from the sequencer.

I simulated this shell: press `btn_go`, wait for `finished`, then ask all four questions.

```
after training:   led = 0110     finished and converged
sw = 00           led = 0110     answer 0
sw = 01           led = 1110     answer 1
sw = 10           led = 1110     answer 1
sw = 11           led = 0110     answer 0       XOR ✓
```

It also passes `ghdl --synth`. It has not been on a real board. You still need a file with pin and clock settings for your board.

**Problem 2: bouncing.** A real button does not switch cleanly. For a few milliseconds it jumps between 0 and 1, so you get several pulses. For `btn_ask` this is harmless: the same question is just asked again. For `btn_go`, extra pulses *during* the training are ignored. But XOR needs only 46 µs, so a later bounce can start a second training, from the already trained weights. To avoid it, *debounce* the button: accept a change only when the signal has been stable for about 10 ms.

---

## 6.8 Common mistakes

| Mistake | What happens | Correct |
|---|---|---|
| Changing only the hardware arithmetic | `tb_nn_trainer` fails in step 1 | Change all three copies |
| Forgetting `g_bad` for a new activation | The build stops: "ACTIVATION must be …" | Extend the condition in both files |
| Adding a file to the `Makefile` only | ModelSim and Vivado cannot find it | Four lists |
| Using `math_real` functions in hardware tables | GHDL synthesis refuses `tanh` | Paste numbers |
| Connecting a button directly to `go` | Unstable signals, many pulses | Synchronise, one pulse, debounce |
| Assuming a new feature is better | tanh is correct but slower here | Measure it |
| More than 256 inputs | The sum can overflow silently | Increase `ACC_GUARD` |

## 6.9 Summary

| You want … | You change … | Effort |
|---|---|---|
| Another shape | `LAYER_SIZES` | One line |
| Another dataset | `datasets_pkg` and the lists ([chapter 4](04-training-and-datasets.md)) | Small |
| A deeper `nn_top` | `weights_pkg`, `nn_top` | Small |
| A new activation | 1 new file, `neuron`, `activation_deriv`, the reference, 4 lists | Medium |
| Momentum or batches | One register per parameter, `UPD`, the reference | Medium |
| Another format | `nn_pkg`, the table, the reference, the datasets | Medium |
| Thousands of weights | Block RAM, more multipliers, a new FSM | Large |

## 6.10 Exercises

1. How many parameters and training clocks does (2, 16, 1) have?
2. What are the tanh table value and the slope for z = 16 (1.0)? (tanh(1) = 0.7616)
3. `FRAC_BITS` becomes 5. What must `DELTA_FRAC` and `MASTER_FRAC` be?
4. Momentum with β = 1/2, and equal steps of 10. What is `v` after 1, 2 and 3 steps? Which value does it approach?
5. How would you change `board_top` for PARITY3?
6. In `play6.py`, try β = 3/4. Which rates still converge?

**Solutions**

1. Weights 32 + 16 = 48, biases 17, so **65 parameters**. Clocks: forward 4 + 18 = 22, out delta 1, hidden 16·2 = 32, update 16·3 + 17 = 65, finish 1: **121 clocks**.
2. 0.7616 · 16 = 12.19 → **12**. Slope: 256 − 144 = **112** (0.4375).
3. **10** and **15**.
4. 10, 15, 17.5. It approaches **20**, because v = v/2 + 10 is balanced at 20.
5. `DATASET => "PARITY3"`, three switches (`sw(2 downto 0)`), `q_x : data_array_t(0 to 2)`, and `for i in 0 to 2`.
6. Replace `round_shift(v[i], 1)` by `v[i] - round_shift(v[i], 2)`. Rate 1/2 no longer converges. The others are faster than before: **15** epochs at 1/4, **27** at 1/8 and **52** at 1/16. The ball now keeps more speed (up to 4 times the plain step), so it needs a smaller rate.

**Next:** [chapter 7](07-modelsim-tutorial.md) shows how to run everything in ModelSim and look inside while it learns.
