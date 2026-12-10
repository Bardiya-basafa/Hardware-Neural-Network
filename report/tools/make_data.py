"""Write the small data files that the report's pgfplots figures read.

    python report/tools/make_data.py

data/sigmoid_lut.csv : x (real), lut (real, read from activation_sigmoid.vhd), exact sigmoid
data/ds_<NAME>.csv   : CIRCLE / BLOBS3 samples in real units with their class
"""
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "report", "data")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import nn_model as m  # noqa: E402


def sigmoid_table():
    src = open(os.path.join(ROOT, "activation_sigmoid.vhd")).read()
    body = re.search(r"SIGMOID_LUT : lut_t := \((.*?)\);", src, re.S).group(1)
    vals = [int(v) for v in re.findall(r"-?\d+", body)]
    assert len(vals) == 256
    return vals


def main():
    os.makedirs(OUT, exist_ok=True)
    lut = sigmoid_table()
    with open(os.path.join(OUT, "sigmoid_lut.csv"), "w", newline="\n") as f:
        f.write("x,lut,exact\n")
        for z in range(-128, 128):                       # Q4.4 bit pattern as signed value
            y = lut[z & 0xFF]
            assert y == m.sigmoid_lut(z), z               # VHDL table = formula of the model
            f.write("%.4f,%.4f,%.5f\n" % (z / 16, y / 16, 1 / (1 + math.exp(-z / 16))))
    for name in ("CIRCLE", "BLOBS3"):
        X, T = m.dataset(name)
        with open(os.path.join(OUT, "ds_%s.csv" % name), "w", newline="\n") as f:
            f.write("x,y,cls\n")
            for x, t in zip(X, T):
                cls = t[0] // 16 if len(t) == 1 else m.argmax(t)
                f.write("%.4f,%.4f,%d\n" % (x[0] / 16, x[1] / 16, cls))
    print("written:", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
