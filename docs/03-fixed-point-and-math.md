# 3. Fixed-point arithmetic and the training math

[Chapter 1](01-architecture.md) showed *what* the blocks are. [Chapter 2](02-execution-flow.md) showed *when* they work. This chapter shows *why* it all works.

It has two halves:

```
 part A: numbers (3.1 - 3.4)                 part B: learning (3.5 - 3.7)
 how to store 0.45 in 8 bits         ─────►  how to find a better weight,
 and what to do when it does not fit         using only those numbers
```

**After this chapter you can:**

- convert, round and saturate fixed-point numbers by hand;
- explain back-propagation and derive its formulas;
- compute one full training step and get exactly the same integers as the hardware.

**You need from before:** Q4.4, the neuron formula, the 2-4-1 example with `x = (1, 1)`, and the state names of chapter 2.

The solutions to all **Your turn** exercises are in section 3.12.

---

## 3.1 Number formats

**Why we need more than one format.** Q4.4 is fine for the answers of the network. But training makes tiny changes, and Q4.4 cannot store tiny things. So the project uses several formats, each with a different number of fraction bits.

It is like measuring with different rulers. Here is 0.45 on the coarse ruler, Q4.4:

```
Q4.4 marks    |-----------|-----------|-----------|
              6           7           8           9         (integers)
            0.375      0.4375        0.5       0.5625       (values)
                           ▲ ▲
                           │ 0.45 is really here
                           stored here
```

**Tiny example.** Store 0.45 in three formats. Each multiplies by a different power of two and rounds to a whole number:

```
Q4.4    0.45 x   16 =    7.2  ->    7      read back:    7 /   16 = 0.4375
Q8.8    0.45 x  256 =  115.2  ->  115      read back:  115 /  256 = 0.4492
Q4.12   0.45 x 4096 = 1843.2  -> 1843      read back: 1843 / 4096 = 0.44995
```

More fraction bits give a smaller error.

**The rule.** `Qm.n` is a two's-complement number with `m` whole bits (including the sign) and `n` fraction bits.

```
stored integer = round(value x 2^n)          value = integer / 2^n
```

If only the fraction matters, we write `Q.n`. For example, `Q.8` means "8 fraction bits".

| Name | Bits | Format | Range | Step | Used for |
|---|---|---|---|---|---|
| `data_t` | 8 | Q4.4 | −8.0 … 7.9375 | 1/16 | Inputs, targets, activations, forward weights |
| `acc_t` | 24 | Q16.8 | about ±32768 | 1/256 | Running sum in a neuron |
| `master_t` | 16 | Q4.12 | −8.0 … 7.99976 | 1/4096 | Precise copy of each weight and bias |
| `delta_t` | 16 | Q8.8 | −128 … 127.996 | 1/256 | Deltas and slopes |

**Harder example: a negative number.** Store −0.45:

```
Q4.4    -0.45 x   16 =    -7.2  ->    -7     = -0.4375
Q8.8    -0.45 x  256 =  -115.2  ->  -115     = -0.4492
Q4.12   -0.45 x 4096 = -1843.2  -> -1843     = -0.44995       this is a real weight of our network
```

**Edge case: the number does not fit.** Store 10.0 in Q4.12:

```
10.0 x 4096 = 40960         a 16-bit signed number ends at 32767
                            Q4.12 has many fraction bits, but only 4 whole bits: maximum 7.99976
10.0 x 256  = 2560          in Q8.8 it fits easily: maximum 127.996
```

Some values to compare:

| Real | Q4.4 | Q4.12 | Q8.8 |
|---|---|---|---|
| 1.0 | 16 | 4096 | 256 |
| 0.5 | 8 | 2048 | 128 |
| −0.45 | −7 (= −0.4375) | −1843 | −115 |
| 0.0625 | 1 | 256 | 16 |

**Question:** Q4.12 and Q8.8 both have 16 bits. Why does the project use both?
**Answer:** Weights stay small (below 8) but need fine steps, so they get many fraction bits. Deltas are errors. They can grow when many are added up, so they get more whole bits.

**Question:** Why always powers of two? Times 1000 would be easier to read.
**Answer:** Dividing by 2ⁿ is only a shift of the wires, and it costs nothing. Dividing by 1000 needs a real divider, which is large and slow.

### Adding and multiplying

**Adding** needs the same format on both sides, like adding metres to metres and not to feet:

```
1.0 in Q4.4 (16)  +  0.5 in Q.8 (128)  = 144   WRONG: the units differ
1.0 in Q.8 (256)  +  0.5 in Q.8 (128)  = 384   = 384/256 = 1.5   correct
```

**Multiplying** adds the fraction bits. Three examples:

```
tiny      0.5 x 0.5       8 (Q.4)  x   8 (Q.4)    =     64 in Q.8        64/256       = 0.25
harder    0.5 x 0.5    2048 (Q.12) x 128 (Q.8)    = 262144 in Q.20       262144/2^20  = 0.25
real      0.45 x 0.5625  1843 (Q.12) x 144 (Q.8)  = 265392 in Q.20       265392/2^20  = 0.2531
```

The last line is clock 12 from chapter 2.

**The rule:** `Q.a × Q.b = Q.(a+b)`. You will use it in every step below.

**Question:** Why do the fraction bits *add*?
**Answer:** The first number is stored as value × 2ᵃ, the second as value × 2ᵇ. Multiply both, and you get (product of the values) × 2ᵃ × 2ᵇ, and 2ᵃ × 2ᵇ = 2ᵃ⁺ᵇ.

**Question:** What if I add two different formats by mistake? Does the compiler help me?
**Answer:** No! For the compiler both are only integers. The result is simply wrong. That is why every signal in the code has its format in a comment.

**Your turn 1.** Write −0.3 in Q4.4, Q8.8 and Q4.12. Then: which format do you get if you multiply a Q8.8 delta by a Q4.4 input?

---

## 3.2 Rounding and saturation

After a calculation, the result is often too long for its register. It can be too long on the right side (too many fraction bits) or on the left side (too large). **Rounding** solves the first problem, **saturation** the second.

```
      too large?                      too fine?
      saturate                        round
         ▼                              ▼
  [ x x x x x | whole bits . fraction bits | x x x x ]
```

### Rounding

**Why not just cut the extra bits?** Cutting always moves the number *down*. One time does not matter. But after thousands of steps, thousands of small pushes in the same direction add up.

```
 value 2.75         2 ─────────────────────────●───── 3
                    ◄── cutting goes here       └─► rounding goes here (nearest)
```

**Tiny example.** Divide 44 by 16. The exact answer is 2.75, so the nearest whole number is 3:

```
just cut:     44 / 16 = 2.75           -> 2      not the nearest
with round:   (44 + 8) / 16 = 3.25     -> 3      correct
```

The trick is to add *half of the divisor* first. Then going down gives the nearest number.

**The rule** (`nn_pkg.vhd:104`), where `floor` means "round down":

```
round_shift(x, n) = floor( (x + 2^(n-1)) / 2^n )
```

**Harder example: a negative number.**

```
round_shift(-40, 4):    -40/16 = -2.5     exactly in the middle
                        (-40 + 8)/16 = -32/16 = -2
```

**Edge cases: all the ties.** A tie is a number exactly in the middle, ending in .5:

```
 24:  ( 24 + 8) / 16 =  2     ( 24/16 =  1.5)
  8:  (  8 + 8) / 16 =  1     (  8/16 =  0.5)
 -8:  ( -8 + 8) / 16 =  0     ( -8/16 = -0.5)
-24:  (-24 + 8) / 16 = -1     (-24/16 = -1.5)
```

All ties go up, towards +∞. So −1.5 becomes −1 and not −2. This is called **round half up**.

```vhdl
function round_shift (x : signed; n : natural) return signed is
  variable t : signed(x'length downto 0);   -- one extra bit for the +0.5
begin
  if n = 0 then
    return x;
  end if;
  t := resize(x, x'length + 1) + shift_left(to_signed(1, x'length + 1), n - 1);
  return resize(shift_right(t, n), x'length);
end function;
```

- `shift_left(1, n-1)` is `2^(n-1)`, the "half".
- `shift_right(t, n)` divides by `2^n` and rounds down.
- `t` has one extra bit. Without it, adding the half to a number near the maximum would overflow and turn it negative.
- The case `n = 0` is needed because `2^(0-1)` is not a whole number. It happens when the learning rate is 1.

**Question:** Python's `round(-1.5)` gives −2. Is this code wrong?
**Answer:** No. Python uses another rule for ties ("to the even number"). Both rules are fine. But the hardware and the software model must use the *same* rule, or their numbers differ.

**Question:** A shift of a negative number, does that work?
**Answer:** Yes, for `signed` numbers `shift_right` copies the sign bit into the free places. For example −32 = `1110 0000`, and shifted by 4 it is `1111 1110` = −2.

### Saturation

**Why we need it.** Add 6.25 and 3.75 in Q4.4. The answer, 10.0, is above the maximum 7.9375:

```
100 + 60 = 160          but 8 bits go only up to 127

wrap around (bad):      160 - 256 = -96   = -6.0      a big positive became negative!
saturate (good):        127               =  7.9375   wrong by 2, but still "big and positive"
```

It is like a car's speedometer. At the end of the scale the needle should stay at the maximum. It should not jump back to zero.

**The rule** (`saturate`, `nn_pkg.vhd:89`): above the largest value, use the largest. Below the smallest, use the smallest.

```python
def saturate(v, bits):
    return max(-2 ** (bits - 1), min(2 ** (bits - 1) - 1, v))
```

**Three examples with 8 bits (−128 … 127):**

```
saturate( 100, 8) =  100      fits, nothing changes
saturate( 160, 8) =  127      too large
saturate(-200, 8) = -128      too small.  Note: -128, not -127
```

**Question:** Saturation gives a wrong number too. Why is it better?
**Answer:** The error is small and in the right direction. "Very large" stays "large". With wrap-around, "very large" becomes "very negative", and the neuron says the opposite of what it means.

In this project, every step that drops fraction bits **rounds**, and every step that drops whole bits **saturates**. The rounding comes first.

**Your turn 2.** Compute `round_shift(37, 4)`, `round_shift(-37, 4)` and `saturate(round_shift(3000, 4), 8)`.

---

## 3.3 The forward pass of one neuron

You know this calculation from chapter 1. Now look at the *formats*.

```
 x (Q.4) ─┐
          ├─(x)─► Q.8 ─(+)─► Q.8 ─► round ─► Q.4 ─► saturate ─► activation ─► y (Q.4)
 w (Q.4) ─┘              ▲
      bias (Q.4) ── x16 ─┘ Q.8
```

**Tiny example.** Hidden neuron 0, `x = (16, 16)`, weights `(8, 6)`, bias `2`:

```
step                                  number      format
16*8 + 16*6                       =   224         Q.4 x Q.4 = Q.8, in the 24-bit acc
bias 2 -> 2*16                    =    32         Q.4 moved to Q.8
224 + 32                          =   256         Q.8         (256/256 = 1.0)
round_shift(256, 4)               =    16         Q.4         (16/16   = 1.0)
saturate to 8 bits                =    16         fits
ReLU                              =    16         Q4.4
```

**The rule:**

```
acc = Σ x_i · w_i                         Q.8
s   = acc + bias · 16                     Q.8
z   = saturate( round_shift(s, 4), 8 )    Q4.4
y   = f(z)                                Q4.4
```

**The code** (`nn_pkg.vhd:114`):

```vhdl
s := resize(acc, ACC_WIDTH + 1)
     + shift_left(resize(bias, ACC_WIDTH + 1), FRAC_BITS);
return saturate(round_shift(s, FRAC_BITS), DATA_WIDTH);
```

**Harder example: a large sum.** Two inputs of 3.0 (48), with the weights 1.5 (24) and 1.25 (20), and bias 0:

```
48*24 + 48*20 = 1152 + 960 = 2112        2112/256 = 8.25, the exact answer
round_shift(2112, 4)       = 132         still 8.25
saturate to 8 bits         = 127         7.9375: cut off at the maximum
```

**Edge case: a sum that is too small.** One input of 1 (0.0625), weight 6 (0.375), bias 0:

```
1*6 = 6                                  6/256 = 0.023
round_shift(6, 4) = (6 + 8)/16 = 0.875   -> 0       smaller than half a step: lost
```

**Question:** Why round only once at the end?
**Answer:** Try four products of 6 each. Together they are 24, and `round_shift(24, 4)` = 2. Rounding each one first gives 0 + 0 + 0 + 0 = 0. The information would be gone.

### The sigmoid table

The output layer uses `LUT[z] = round(16 / (1 + e^(−z/16)))`:

| z (value) | exact × 16 | LUT[z] |
|---|---|---|
| −55 (−3.4375) | 0.498 | **0** |
| −54 (−3.375) | 0.529 | 1 |
| 0 | 8.0 | 8 |
| 4 (0.25) | 8.995 | 9 |
| 54 (3.375) | 15.471 | 15 |
| 55 (3.4375) | 15.502 | **16** |

A real sigmoid never reaches 0 or 1. **This one does**, from z = ±55 on. Remember this. It decides which error formula we must use in section 3.5.

**Your turn 3.** A neuron has the inputs `(8, 16)`, the weights `(−12, 5)` and the bias 3. Compute `z` and the ReLU output.

---

## 3.4 Why the weights have two copies

**The problem.** A weight is 1843 in Q4.12 (0.44995). In Q4.4 this is 7. Training wants to add a small step of 40 (about 0.01), several times.

*Try 1: keep the weight only in Q4.4.* One Q4.4 step is 4096/16 = 256 units of Q4.12:

```
the step in Q4.4:   40 / 256 = 0.16  -> rounds to 0
7 + 0 = 7,  7 + 0 = 7,  7 + 0 = 7 ...          the weight never moves!
```

*Try 2: keep a precise master and round it only for the forward pass.*

| Steps done | Master (Q4.12) | (master + 128) / 256 | Forward weight |
|---|---|---|---|
| 0 | 1843 | 7.70 | 7 |
| 1 | 1883 | 7.86 | 7 |
| 2 | 1923 | 8.01 | **8** |

Now the small steps add up, and after two of them the forward weight moves.

```
                 to_data(): round
 master Q4.12 ───────────────────────► forward weight Q4.4 ──► layers (small, 8 bit)
     ▲
     └──── training adds its small steps here
```

It is like a bank account. The bank calculates in cents, even if your app shows whole euros. If the bank rounded to euros after every tiny payment, the payments would disappear.

**The rule** (`nn_pkg.vhd:122`): `to_data(w) = saturate(round_shift(w, 8), 8)`.

**Three examples at the border:**

```
master 1919:    (1919 + 128)/256 = 7.996   -> 7        just below the border
master 1920:    (1920 + 128)/256 = 8.0     -> 8        one unit more, and the forward weight jumps
master 32767:   (32767 + 128)/256 = 128.5  -> 128      too large for 8 bits, saturates to 127
```

- The masters are the registers `wm` and `bm`.
- The layers stay small, because they see only 8 bits.
- Only the training part reads the masters directly.

**Question:** Then why does the forward pass not use the masters?
**Answer:** It would need 16-bit multipliers in every neuron, instead of 8-bit ones. The answers would hardly be better.

**Question:** If a weight changes by 1 unit of Q4.12, does the network behave differently?
**Answer:** Usually not. Only when the master crosses a border such as 1920 does the forward weight change. That is why the learning curve in chapter 4 is flat in the first epochs.

Training on graphics cards uses the same idea under the name *mixed precision*.

**Your turn 4.** A master is −1100, and each training step subtracts 30. What is the forward weight now, and after how many steps does it change?

---

## 3.5 Back-propagation, derived

Now part B. We want to know: **in which direction should each weight move, and how far?**

### Step 1: the idea of a gradient

First we need one number that says how bad the network is. It is called the **loss** `E`. Zero is perfect.

Imagine standing on a hill in fog. You want to go down. You cannot see the valley, but you feel the slope under your feet. So you take a small step downhill and repeat.

```
 loss E
   │ \                       slope positive  -> move the weight left (smaller)
   │  \               /      slope negative  -> move the weight right (bigger)
   │   \            •/
   │    \          ↙/        new weight = old weight - rate x slope
   │     \__    __/
   │        \__/
   └─────────────────────► weight w
```

The slope is called the **gradient**, written `∂E/∂w`. Read it as: "how much does E change when only w changes a little?" The rate is the **learning rate** `lr`.

**Tiny example.** Let the loss be `E = w²`. Its slope is `2w`, and the best place is `w = 0`. Start at `w = 4` with `lr = 1/4`:

```
step 1:   slope = 8      w = 4 - 8/4 = 2        E: 16 -> 4
step 2:   slope = 4      w = 2 - 4/4 = 1        E:  4 -> 1
step 3:   slope = 2      w = 1 - 2/4 = 0.5      E:  1 -> 0.25
```

The steps become smaller by themselves, because the hill becomes flatter.

**Harder example: start on the other side.** At `w = −4` the slope is −8. Then `w = −4 − (−8)/4 = −2`. The minus sign in the rule turns us around, so we again walk towards 0.

**Edge case: the rate is too large.** With `lr = 1`: `w = 4 − 8 = −4`, then `−4 + 8 = 4`, then −4 … It jumps over the valley forever.

**Question:** Why do we not compute the best weight directly?
**Answer:** For `w²` we could. But the loss of a network depends on all its weights together (17 in our case), and there is no simple formula for the best values. Walking downhill needs no such formula, and it usually finds good values. Chapter 4 also shows cases where it does not.

### Step 2: the chain rule with small numbers

**The problem.** The first weight is far away from the output. It changes `h`, and `h` changes `z2`, and `z2` changes the loss. How do we get the slope over such a long chain?

**Tiny example: gears.** Gear A turns B twice as fast. B turns C three times as fast. So A turns C 2 × 3 = 6 times as fast. **Slopes along a chain are multiplied.** This is the **chain rule**.

**Harder example: the smallest network with a hidden neuron.** One input, one hidden neuron (ReLU), one output (sigmoid), no biases:

```
 x = 1 ──( w1 = 0.5 )──► z1 = 0.5 ─ReLU─► h = 0.5 ──( w2 = 2 )──► z2 = 1 ─sigmoid─► y = 0.731
                                                                                  t = 0
```

Suppose we already know that the slope at `z2` is `d2 = 0.731` (step 4 shows why). What is the slope at `w1`? Walk backwards:

```
z2 = w2 * h      If h grows by 1, z2 grows by w2 = 2.
                 So the slope at h is   0.731 x 2 = 1.462
h = ReLU(z1)     z1 > 0, so h follows z1 exactly: slope 1.
                 So the slope at z1 is  1.462 x 1 = 1.462       <- this is d1
z1 = w1 * x      If w1 grows by 1, z1 grows by x = 1.
                 So the slope at w1 is  1.462 x 1 = 1.462
```

**Check it by trying.** Increase `w1` from 0.50 to 0.51 and measure the loss (the cross-entropy of step 4):

```
E(w1 = 0.50) = 1.31326
E(w1 = 0.51) = 1.32792
slope = (1.32792 - 1.31326) / 0.01 = 1.466       our formula: 1.462   ✓
```

The small difference comes from the step size 0.01. A smaller step gives a closer value.

**Edge case: a silent neuron.** Take `w1 = −0.5`. Then `z1 = −0.5`, so `h = 0`, `z2 = 0`, `y = 0.5` and `d2 = 0.5 − 0 = 0.5`. The slope of the silent ReLU is 0. So the slope at `w1` is 0.5 × 2 × **0** × 1 = **0**. One zero in the chain makes the whole product zero. Changing `w1` a little changes nothing, because the neuron stays silent.

**Question:** Why walk backwards, and not forwards from `w1`?
**Answer:** Backwards, the value at `z2` can be used again for *all* weights before it. Forwards, we would walk through the whole network once for each weight. With 17 weights that is 17 walks, and backwards it is one.

### Step 3: the general formulas

Names, as in chapter 2:

- `a[l]_j` is value `j` of level `l`. So `a[0]` is the input `x`.
- `W[l][k][j]` is the weight in layer `l` from input `j` to neuron `k`. `B[l]_k` is the bias.
- `z[l]_k` is the pre-activation of neuron `k`: `z[l]_k = Σ_j W[l][k][j] · a[l]_j + B[l]_k`.
- `d[l]_k` is its **delta**, the slope of the loss at `z`: `d[l]_k = ∂E/∂z[l]_k`.
- `L` is the number of layers. So layer `L−1` is the output layer.

**Weight gradient.** In the small example, the slope at `w1` was `d1 · x`. In general:

```
∂E/∂W[l][k][j] = d[l]_k · a[l]_j            ∂E/∂B[l]_k = d[l]_k            (1)
```

In words: *delta of the neuron × value on the wire*. The bias is like a weight whose input is always 1.

```
tiny        delta 0.5,   input 1.0      gradient 0.5
harder      delta -0.5,  input 0.25     gradient -0.125       small input, small gradient
edge case   delta 0.5,   input 0        gradient 0            no input, no blame
```

**Hidden delta.** In the example, `d1` was `w2 · d2 · slope`. If a hidden neuron feeds *several* neurons, it receives blame from all of them, so we add up:

```
d[l-1]_j = ( Σ_k W[l][k][j] · d[l]_k ) · f'(z[l-1]_j)                      (2)
```

**Tiny example: one neuron above.** Weight 2, delta 0.5, slope 1: 2 × 0.5 × 1 = 1.0.

**Harder example: two neurons above.**

```
                    ┌──( W = 2 )──► neuron 0, delta 0.5     2 x 0.5     =  1.0
 hidden neuron j ───┤
                    └──( W = -1 )─► neuron 1, delta 0.25   -1 x 0.25    = -0.25
                                                            blame       =  0.75
                                                            x slope 1   =  0.75 = delta of j
```

**Edge case: the blame cancels.** With the weights 1 and −1 and the deltas 0.5 and 0.5: 0.5 − 0.5 = 0. One neuron says "you were too strong", the other says "you were too weak". So the neuron stays as it is.

This sum is exactly what `BP_ACC` collects in `bacc`, and the last multiplication is `BP_MUL`.

### Step 4: the output delta

Now the missing piece: where does the first delta come from? It depends on the loss we choose.

| Output | Loss E | Output delta |
|---|---|---|
| Sigmoid | Cross-entropy `−t·ln y − (1−t)·ln(1−y)` | **`y − t`** |
| ReLU | Squared error `½(y − t)²` | `(y − t) · f'(z)` |

`ln` is the natural logarithm. **Cross-entropy** is a loss for yes/no answers. It punishes confident wrong answers very hard. For the target `t = 0` it is `−ln(1 − y)`:

```
y = 0.3125    E = 0.37       a little wrong
y = 0.5625    E = 0.83       more wrong
y = 0.9375    E = 2.77       very sure, and very wrong
```

For the sigmoid, two parts cancel:

```
∂E/∂y = (y - t) / ( y(1-y) )          slope of the cross-entropy
∂y/∂z = y(1-y)                        slope of the sigmoid
product = y - t                       y(1-y) cancels
```

**Three output deltas.** In Q8.8, the delta is (y − t) × 16:

```
y =  9, t =  0:    ( 9 -  0) x 16 =  144   ( 0.5625)     answer too high
y =  7, t = 16:    ( 7 - 16) x 16 = -144   (-0.5625)     answer too low
y = 16, t = 16:    (16 - 16) x 16 =    0                 perfect: nothing to learn
```

**Question:** Why cross-entropy, and not the simpler squared error?
**Answer:** Look at the worst case. The target is 0, but the network is totally sure and says `y = 16 (1.0)`:

```
squared error:   (16 - 0) x slope,   slope = 16 x (16 - 16) = 0    -> delta = 0
cross-entropy:    16 - 0 = 16                                      -> delta = 1.0
```

With squared error, the neuron is completely wrong but gets *no* correction. It is stuck. Our table really reaches 0 and 16, so this could happen often. With cross-entropy, the correction is largest exactly when the answer is most wrong.

That is why, in chapter 2, clock 11 multiplied by 256 (1.0) and not by a slope.

### Step 5: slopes from the output

`BP_MUL` needs `f'(z)`, but `z` is not stored. We compute it from `y`:

```
ReLU,    y = 16            slope 1          (256)
ReLU,    y = 0             slope 0          silent: no blame
sigmoid, y = 9 (0.5625)    0.5625 x 0.4375 = 0.246      (9 x 7 = 63 in Q.8)
```

**Question:** What is the ReLU slope exactly at `z = 0`? The curve has a corner there.
**Answer:** Mathematically there is no single slope. The hardware chooses 0. Any choice between 0 and 1 works in practice. Only hardware and software must choose the same.

### Step 6: the update

Go downhill with a small step:

```
W[l][k][j] ← W[l][k][j] − lr · d[l]_k · a[l]_j
B[l]_k     ← B[l]_k     − lr · d[l]_k
```

The learning rate is always `lr = 2^−LR_SHIFT`: 1/2, 1/4, 1/8, … Dividing by 2, 4 or 8 is a shift, so it needs no multiplier.

**One update with three learning rates.** The weight is 1843, and delta × input is 2304:

```
LR_SHIFT = 1  (1/2):   2304/2 = 1152      1843 - 1152 =  691
LR_SHIFT = 2  (1/4):   2304/4 =  576      1843 -  576 = 1267
LR_SHIFT = 3  (1/8):   2304/8 =  288      1843 -  288 = 1555
```

Edge case: a product of 1 with `LR_SHIFT = 2` gives 0.25, which rounds to 0. Even a master weight has a smallest possible step.

**Question:** Why is there a *minus* sign?
**Answer:** The gradient points uphill, in the direction where the loss grows. We want the loss to shrink, so we go the other way.

**The order matters.** The hidden-delta formula needs the *old* weights. So the hardware computes all deltas first (`OUT_DELTA`, `BP_*`) and changes the weights afterwards (`UPD`).

**Your turn 5.** An output neuron has `y = 12`, `t = 16`. One of its inputs is `h = 8`, with the master weight 1000. `LR_SHIFT` is 1. Compute the delta (Q8.8) and the new weight.

---

## 3.6 Every hardware step with its formats

**Why this section?** Part A was about formats, part B about formulas. The hardware needs both at once. Follow the first weight of the output layer in our example, and watch the formats:

| State | Calculation | Format | Integer |
|---|---|---|---|
| `OUT_DELTA` | (9 − 0) × 256 | Q.4 × Q.8 = Q.12 | 2304 |
| | round_shift by 4 | Q8.8 | **144** |
| `BP_ACC` | 1843 × 144 | Q.12 × Q.8 = Q.20 | 265392 |
| `BP_MUL` (1) | round_shift by 12 | Q.8 | 65 |
| `BP_MUL` (2) | 65 × 256 | Q.8 × Q.8 = Q.16 | 16640 |
| | round_shift by 8 | Q8.8 | **65** |
| `UPD` | 144 × 16 | Q.8 × Q.4 = Q.12 | 2304 |
| | round_shift by LR_SHIFT = 1 | Q.12 | 1152 |
| | 1843 − 1152 | Q4.12 | **691** |

See the nice trick in `UPD`: delta (Q.8) times input (Q.4) gives Q.12, which **is already the master format**. No extra shift is needed. The formats were chosen for this, and `nn_trainer` checks it when it is built: `MASTER_FRAC = DELTA_FRAC + FRAC_BITS`, so 12 = 8 + 4.

The update in code (`nn_trainer.vhd:150`):

```vhdl
s := resize(w, PROD_W + 1) - resize(round_shift(p, LR_SHIFT), PROD_W + 1);
return saturate(s, MASTER_WIDTH);
```

**Three updates through this code (`LR_SHIFT` = 1):**

```
w =  1843, p = 2304:     1843 - 1152     =    691
w = -1843, p = -928:    -1843 - (-464)   =  -1379
w = 32700, p = -400:    32700 - (-200)   =  32900  -> saturates to 32767
```

**The general table:**

| State | Operation | Format | Rounding |
|---|---|---|---|
| `OUT_DELTA` | `(y − t) · f'` | Q.12 → Q8.8 | `round_shift(·, 4)`, saturate to 16 bit |
| `BP_ACC` | `bacc += W · d` | Q.20, 40 bit | None (exact) |
| `BP_MUL` (1) | `bacc` → Q8.8 | Q.20 → Q.8 | `round_shift(·, 12)`, saturate to 16 bit |
| `BP_MUL` (2) | `· f'(a)` | Q.16 → Q8.8 | `round_shift(·, 8)`, saturate to 16 bit |
| `UPD` weight | `W − d · a · lr` | Q.12 | `round_shift(·, LR_SHIFT)`, saturate to 16 bit |
| `UPD` bias | `B − d · 1.0 · lr` | Q.12 | The same |

**Question:** Why does `BP_ACC` not round?
**Answer:** `bacc` has 40 bits, so there is enough space for the exact sum. As in the neuron, we round once, after everything is added.

**Question:** How can I remember all these shifts?
**Answer:** You do not have to. Use the rule from 3.1: add the fraction bits of the two factors, and subtract the fraction bits you want. For `BP_ACC` → Q.8: 12 + 8 − 8 = 12, so shift by 12.

---

## 3.7 Worked example: one training step

Now we do a complete training step by hand: `x = (1, 1)`, `t = 0`, `lr = 1/2`. These are the same integers that the hardware produces.

**1. Forward pass** (from chapter 1): `h = (16, 3, 5, 13)`, `y = 9`.

**2. Output delta.** `9 − 0 = 9` in Q.4. In Q.8 this is `9 × 256 / 16 = 144` (0.5625). It is positive, because the answer is too high.

**3. Hidden deltas.** All four neurons are active (`h > 0`), so each slope is 1.0:

| Hidden neuron | Master weight to the output | × 144 | / 4096 | Delta |
|---|---|---|---|---|
| 0 | 1843 | 265392 | 64.79 | **65** |
| 1 | −1638 | −235872 | −57.59 | **−58** |
| 2 | 1434 | 206496 | 50.41 | **50** |
| 3 | −1229 | −176976 | −43.21 | **−43** |

Read the signs. Neuron 0 pushed the output *up* (positive weight), and the output was too high. So its delta is positive, and it will be made *smaller*. Neuron 1 pushed *down*, which was good. Its delta is negative, so it will grow.

```
                 h0  delta +65  ◄──( +1843 )──┐
                 h1  delta -58  ◄──( -1638 )──┤
                                              ├── output delta +144   "too high!"
                 h2  delta +50  ◄──( +1434 )──┤
                 h3  delta -43  ◄──( -1229 )──┘
```

**4. Update the output layer.** New = old − round(144 · h / 2):

| Parameter | Old | 144 × h | / 2 | New |
|---|---|---|---|---|
| W 0 | 1843 | 144·16 = 2304 | 1152 | **691** |
| W 1 | −1638 | 144·3 = 432 | 216 | **−1854** |
| W 2 | 1434 | 144·5 = 720 | 360 | **1074** |
| W 3 | −1229 | 144·13 = 1872 | 936 | **−2165** |
| bias | 0 | 144·16 = 2304 | 1152 | **−1152** |

**5. Update the hidden layer.** Both inputs are 16, so each neuron changes its two weights and its bias by the same amount:

| Neuron | Delta | Change = delta·16/2 | Weights: old → new | Bias: old → new |
|---|---|---|---|---|
| 0 | 65 | 520 | 2048, 1638 → **1528, 1118** | 410 → **−110** |
| 1 | −58 | −464 | −1843, 2253 → **−1379, 2717** | 205 → **669** |
| 2 | 50 | 400 | 2458, −1434 → **2058, −1834** | 205 → **−195** |
| 3 | −43 | −344 | 1229, 2662 → **1573, 3006** | −410 → **−66** |

**6. Did it help?** Run the same input again:

```
before:  h = (16, 3, 5, 13)    y = 9   (0.5625)
after:   h = (10, 9, 0, 18)    y = 5   (0.3125)      closer to the target 0  ✓
```

As we predicted, neurons 0 and 2 became weaker, and neurons 1 and 3 became stronger.

**Question:** Weight W 1 of the output layer was −1638 and became −1854. Its value went *down*, but neuron 1 "was good". Is that a contradiction?
**Answer:** No. Neuron 1 pushes the output down through this negative weight. A more negative weight pushes down *more*. That is what we want, because the output was too high.

### A second example, with a silent neuron

Input `x = (0, 1)`, target `t = 1` (16), again from the initial weights.

**Forward:** `h = (8, 10, 0, 8)`, `y = 7` (0.4375). Now the answer is too *low*.

**Output delta:** `(7 − 16) · 16 = −144`. The sign has changed.

**Hidden deltas:**

| Neuron | Weight × (−144) | / 4096, rounded | h | Slope | Delta |
|---|---|---|---|---|---|
| 0 | −265392 | −65 | 8 | 1 | **−65** |
| 1 | 235872 | 58 | 10 | 1 | **58** |
| 2 | −206496 | −50 | **0** | **0** | **0** |
| 3 | 176976 | 43 | 8 | 1 | **43** |

Neuron 2 was silent, so its delta is 0, and its weights and bias do not change at all.

**Two updates:**

```
W1[0][0]:  input x0 = 0      -65 * 0  / 2 =    0       2048 - 0      = 2048   (no change)
W1[0][1]:  input x1 = 16     -65 * 16 / 2 = -520       1638 - (-520) = 2158
```

The first weight does not move, because its input was 0. It had no part in the answer.

**After the full step:** `y = 10` (0.625), up from 0.4375, and closer to 1 ✓.

### A third example: all inputs are zero

Input `x = (0, 0)`, target `t = 0`. This is the edge case: can the network learn anything from "nothing"?

**Forward:** each hidden neuron sees only its bias: `h = (2, 1, 1, 0)`, `y = 8` (0.5).

**Output delta:** 8 · 16 = **128**.

**Hidden deltas:** 1843·128/4096 = 57.6 → **58**. −1638·128/4096 = −51.2 → **−51**. 1434·128/4096 = 44.8 → **45**. Neuron 3 is silent → **0**.

**Updates:**

```
all 8 hidden weights:    delta x 0 = 0                       no change
hidden biases:           410 - 58*16/2  = 410 - 464 = -54
                         205 + 51*16/2  = 205 + 408 = 613
                         205 - 45*16/2  = 205 - 360 = -155
                         -410                                (silent)
output weights:          1843 - 128*2/2 = 1715,  -1638 - 64 = -1702,  1434 - 64 = 1370,  -1229
output bias:             0 - 128*16/2   = -1024
```

**After the step:** `y = 7`. Yes, it learned a little, mostly through the **biases**. This shows why biases are needed: without them, the input `(0, 0)` would always give the same answer.

**Your turn 6.** In this third example, why does the output weight of neuron 3 stay −1229?

---

## 3.8 Accuracy limits

Small formats have a price. These are the known limits, and what the design does about them:

| Limit | Effect | What helps |
|---|---|---|
| Q4.4 forward weights | A weight smaller than 1/32 acts like 0 | Initial weights are at least 0.125 |
| Q4.4 inputs | Inputs must be multiples of 1/16 within ±8 | The datasets use exact grid values |
| Q8.8 deltas | A delta smaller than 1/512 becomes 0 | Not too many layers. `y − t` stays large. |
| ReLU ends at 7.9375 | Large values are cut | Moderate weights and learning rates |
| Dead ReLU | A neuron that is silent for *every* sample never learns | Hidden biases start at 0.0625 (XOR has its own values) |
| Sigmoid has 17 levels | `y` moves in steps of 1/16 | The success rule allows a tolerance |
| `bacc` has 40 bits | At most 256 terms in one sum | `BACC_W = 40` |

**Three of them with numbers:**

```
weight 100 (0.024):   (100 + 128)/256 = 0.9   -> 0      acts like a cut wire
delta 0.0015:         0.0015 x 256    = 0.38  -> 0      this neuron learns nothing now
sum = 9.5:            above 7.9375            -> 7.9375 the ReLU output is cut
```

**Question:** Is a silent neuron a dead neuron?
**Answer:** Not always. In the second example above, neuron 2 was silent for `(0, 1)`, but it is active for `(1, 1)`. There it can learn. A neuron is dead only if it is silent for *every* sample.

---

## 3.9 Full project: `play3.py` learns XOR

We now complete the Python project. `play1.py` gives the forward pass. `play3.py` adds the training step. Save it as `build/play3.py`, next to `play1.py`:

```python
# play3.py - forward + backprop + SGD: the network learns XOR
from play1 import SIZES, W, B, forward, round_shift, saturate

LR_SHIFT = 1                                             # learning rate 1/2
SAMPLES = [([0, 0], 0), ([0, 16], 16), ([16, 0], 16), ([16, 16], 0)]

def train_step(w, b, x, t):
    n_in, n_hid, _ = SIZES
    _, h, (y,) = forward(w, b, x)

    d2 = saturate(round_shift((y - t) * 256, 4), 16)                    # OUT_DELTA

    d1 = []                                                             # hidden deltas
    for j in range(n_hid):
        bacc = w[8 + j] * d2                                            # BP_ACC (one output)
        blame = saturate(round_shift(bacc, 12), 16)                     # BP_MUL, part 1
        slope = 256 if h[j] > 0 else 0
        d1.append(saturate(round_shift(blame * slope, 8), 16))          # BP_MUL, part 2

    def sgd(old, delta, value):                                         # UPD
        return saturate(old - round_shift(delta * value, LR_SHIFT), 16)

    for j in range(n_hid):                                              # output layer
        w[8 + j] = sgd(w[8 + j], d2, h[j])
    b[4] = sgd(b[4], d2, 16)
    for k in range(n_hid):                                              # hidden layer
        for j in range(n_in):
            w[k * n_in + j] = sgd(w[k * n_in + j], d1[k], x[j])
        b[k] = sgd(b[k], d1[k], 16)
    return d2, d1

if __name__ == "__main__":
    w, b = list(W), list(B)
    print("deltas ", train_step(w, b, [16, 16], 0))
    print("weights", w)
    print("biases ", b)
    print("y after one step:", forward(w, b, [16, 16])[2][0])

    w, b = list(W), list(B)                              # start again, now the full training
    for epoch in range(1, 3001):
        for x, t in SAMPLES:                             # training pass
            train_step(w, b, x, t)
        ys = [forward(w, b, x)[2][0] for x, _ in SAMPLES]                # evaluation pass
        errors = [abs(y - t) for y, (_, t) in zip(ys, SAMPLES)]
        if max(errors) <= 4:                             # 0.25: also means "all correct"
            break
    print("converged after", epoch, "epochs, y =", [y / 16 for y in ys])
```

Run `python3 build/play3.py`:

```
deltas  (144, [65, -58, 50, -43])
weights [1528, 1118, -1379, 2717, 2058, -1834, 1573, 3006, 691, -1854, 1074, -2165]
biases  [-110, 669, -195, -66, -1152]
y after one step: 5
converged after 22 epochs, y = [0.25, 0.9375, 0.9375, 0.0625]
```

The first lines are exactly the integers from section 3.7. The last line has the **same 22 epochs and the same four answers as the VHDL simulation** in chapter 2.

About the code:

- `train_step` has the same order as the FSM: `OUT_DELTA`, `BP_ACC`, `BP_MUL`, `UPD`.
- `d1` is complete before the first `sgd` call. If you move the output-layer update above the `d1` loop, you break the golden rule.
- `w[8 + j]` uses `w_base(1) = 8`.
- An error of at most 4 (0.25) already means that every answer is on the correct side of 0.5. So one check is enough here.

**Question:** Why does the code write `(y - t) * 256` and then shift by 4? Is `(y - t) * 16` not simpler?
**Answer:** The result is the same. The longer form follows the hardware: it multiplies by a slope (1.0 = 256) and then rounds.

**Question:** Does this version work for other networks?
**Answer:** Only for one hidden layer and one output. The general version, for any topology, is `tools/nn_model.py`. The VHDL version, used by the test benches, is `ref_train_step` in `tb/tb_ref_pkg.vhd`.

**Important:** the arithmetic exists three times: in `nn_trainer`, in `tb_ref_pkg` and in `nn_model.py`. If you change one, change all three. `tb_nn_trainer` compares every weight after every training step and fails on a difference of a single bit.

---

## 3.10 Common mistakes

| Mistake | Why it is wrong | Correct |
|---|---|---|
| Adding numbers with different formats | 16 (Q.4) and 256 (Q.8) are both 1.0 | Shift one of them first |
| Cutting instead of rounding | Every step is pushed down a little | Add half, then shift |
| Rounding −1.5 to −2 | Here ties go *up* | −1.5 → −1 |
| Letting numbers wrap around | A big positive value becomes negative | Saturate |
| Storing trained weights in Q4.4 | Small steps round to 0, so no learning | Q4.12 master copy |
| Multiplying the sigmoid's output delta by `y(1−y)` | A confident wrong answer gets no correction | Cross-entropy: `y − t` |
| Computing hidden deltas after the update | They use the wrong weights | All deltas first |
| Using the Q4.4 weight in `BP_ACC` | The integers no longer match the hardware | Use the master weight |

## 3.11 Summary

| Remember this | Detail |
|---|---|
| Stored integer | value × 2^n |
| Multiply formats | Q.a × Q.b = Q.(a+b) |
| Rounding | `(x + half) >> n`, ties go up |
| Too large? | Saturate, never wrap |
| Two copies | Q4.12 master learns, Q4.4 copy computes |
| Output delta | `y − t` |
| Hidden delta | (Σ weight × delta above) × slope |
| Weight change | `− lr × delta × input` |
| Learning rate | `2^−LR_SHIFT`, only a shift |
| Our example | y: 0.5625 → 0.3125 after one step; XOR learned in 22 epochs |

## 3.12 Exercises

1. Write −0.3 in Q4.4 and in Q4.12. How large is the error of the Q4.4 version?
2. Compute `round_shift(100, 3)` and `round_shift(-100, 3)`.
3. A delta is 32 (Q8.8), the input is 8 (Q4.4), and `LR_SHIFT` is 3. By how much does the weight change, as an integer and as a real value?
4. A hidden neuron feeds two outputs with real weights 0.5 and −1.0. The output deltas are 0.25 and 0.5. Its ReLU output is 0.75. What is its delta? What would it be if its output were 0?
5. Do a full training step for `x = (1, 0)`, `t = 1` from the initial weights: `y`, all deltas, and the new output weights and output bias.
6. In `play3.py`, set `LR_SHIFT = 2`. How many epochs does it need now?

### Solutions to "Your turn"

1. Q4.4: −4.8 → **−5**. Q8.8: −76.8 → **−77**. Q4.12: −1228.8 → **−1229**. Q.8 × Q.4 = **Q.12**, the master format.
2. (37 + 8)/16 = 2.81 → **2**. (−37 + 8)/16 = −1.81 → **−2**. 3000/16 = 187.5 → 188, which is above 127 → **127**.
3. 8·(−12) + 16·5 = −96 + 80 = −16. Plus 3·16 = 32. (32 + 8)/16 = 2.5 → **z = 2**, and ReLU gives **2** (0.125).
4. (−1100 + 128)/256 = −3.80 → **−4**. It changes to −5 when (master + 128)/256 is below −4, so below −1152. −1100 − 30 = −1130 (still −4), −1130 − 30 = −1160 → −4.03 → −5. After **2 steps**.
5. Delta: (12 − 16) · 16 = **−64**. Product: −64 · 8 = −512, half of it is −256. New weight: 1000 + 256 = **1256**. The answer was too low, so the weight goes up.
6. The input of that weight is `h3 = 0`. Delta × 0 = 0, so there is no change.

### Solutions to the exercises

1. Q4.4: −0.3 × 16 = −4.8 → **−5** (= −0.3125, error 0.0125). Q4.12: −0.3 × 4096 = −1228.8 → **−1229**.
2. (100 + 4)/8 = **13**. (−100 + 4)/8 = **−12**. The exact values are ±12.5, and both ties go up.
3. 32 × 8 = 256 in Q.12. Shift by 3: **32**, which is 32/4096 = **0.0078**. The weight goes *down* by this amount. In Q4.4, such a step would be lost.
4. 0.5 · 0.25 + (−1.0) · 0.5 = 0.125 − 0.5 = −0.375. The slope is 1, so the delta is **−0.375**. With output 0, the slope is 0, and so the delta is **0**.
5. From chapter 1: `h = (10, 0, 11, 3)`, `y = 10`.
   - Output delta: (10 − 16) · 16 = **−96**.
   - Hidden: 1843·(−96)/4096 = −43.2 → **−43**. Neuron 1 is silent → **0**. 1434·(−96)/4096 = −33.6 → **−34**. −1229·(−96)/4096 = 28.8 → **29**.
   - Output weights: 1843 + 480 = **2323**. −1638 stays **−1638** (its input is 0). 1434 + 528 = **1962**. −1229 + 144 = **−1085**.
   - Output bias: 0 + 768 = **768**.
   - The new answer is `y = 12` (0.75), closer to 1 ✓.
6. **46 epochs**. Smaller steps are safer but slower. [Chapter 4](04-training-and-datasets.md) has the same number, measured in VHDL.

**Next:** [chapter 4](04-training-and-datasets.md) uses this training step on five different problems.
