"""Cross-check the ModelSim learning curves against the bit-exact Python model
and write the CSV files used by the report's pgfplots figures.

    python report/tools/curves_crosscheck.py <dir with ModelSim curve_<DS>.csv> <dir with ModelSim logs>

Input : curve_<DS>.csv written by learning_curves.do (epoch,correct,max_err,sum_err)
        tb_nn_trainer_<DS>.log written by sim/regress.do (for the "converged" line)
Output: report/data/curve_<DS>.csv with
        epoch,correct,acc,max_err,max_err_r,sum_err,sum_err_r,source
        acc = correct/samples in %, *_r = value in real units (Q4.4 LSBs / 16)

tb_nn_trainer calls std.env.finish in the same delta cycle in which it assigns
the score of the last epoch when the dataset has more than 10 samples (no
final prediction pass), so ModelSim never shows that last update. For those
rows the model's value is used, after checking its correct/max_err against the
"converged after ..." line that the test bench printed.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import nn_model as m  # noqa: E402

OUT = os.path.join(ROOT, "report", "data")


def model_curve(name):
    layers, lr, seed, max_epochs, tol = m.DEFAULTS[name]
    X, T = m.dataset(name)
    if seed is None:
        w, b = list(m.XOR_W), list(m.XOR_B)
    else:
        w, b = m.init_weights(layers, seed), m.init_biases(layers)
    rows = []
    for e in range(1, max_epochs + 1):
        for x, t in zip(X, T):
            m.train_step(layers, w, b, x, t, lr)
        n_ok = err = serr = 0
        for x, t in zip(X, T):
            y = m.forward(layers, w, b, x)[-layers[-1]:]
            n_ok += m.correct(y, t)
            err = max(err, max(abs(p - q) for p, q in zip(y, t)))
            serr += sum(abs(p - q) for p, q in zip(y, t))
        rows.append((e, n_ok, err, serr))
        if n_ok == len(X) and err <= tol:
            break
    return rows, len(X)


def read_csv(path):
    with open(path) as f:
        next(f)
        return [tuple(int(v) for v in line.strip().split(",")) for line in f if line.strip()]


def converged_line(log):
    with open(log) as f:
        txt = f.read()
    mt = re.search(r"converged after (\d+) epochs .*?correct (\d+)/(\d+), max\|y-t\| = ([0-9.eE+-]+)", txt)
    return int(mt.group(1)), int(mt.group(2)), round(float(mt.group(4)) * 16)


def main():
    sim_dir, log_dir = sys.argv[1], sys.argv[2]
    os.makedirs(OUT, exist_ok=True)
    for name in ["XOR", "PARITY3", "CIRCLE", "BLOBS3", "SEG7"]:
        sim = read_csv(os.path.join(sim_dir, "curve_%s.csv" % name))
        mod, ns = model_curve(name)
        ep, corr, merr = converged_line(os.path.join(log_dir, "tb_nn_trainer_%s.log" % name))
        assert len(sim) == len(mod) == ep, (name, len(sim), len(mod), ep)
        assert mod[-1][1] == corr and mod[-1][2] == merr, (name, mod[-1], corr, merr)
        rows, n_model = [], 0
        for i, (s, md) in enumerate(zip(sim, mod)):
            last = i == len(mod) - 1
            if s == md:
                rows.append(md + ("modelsim",))
            elif last and ns > 10:
                rows.append(md + ("model",))
                n_model += 1
            else:
                raise SystemExit("MISMATCH %s epoch %d: modelsim %s model %s" % (name, md[0], s, md))
        with open(os.path.join(OUT, "curve_%s.csv" % name), "w", newline="\n") as f:
            f.write("epoch,correct,acc,max_err,max_err_r,sum_err,sum_err_r,source\n")
            for e, c, me, se, src in rows:
                f.write("%d,%d,%.2f,%d,%.4f,%d,%.4f,%s\n" % (e, c, 100.0 * c / ns, me, me / 16, se, se / 16, src))
        print("%-8s %3d epochs: %d rows identical to ModelSim, %d final row(s) from the model "
              "(checked against the log: correct %d/%d, max_err %d)" % (name, ep, len(rows) - n_model, n_model, corr, ns, merr))


if __name__ == "__main__":
    main()
