#!/usr/bin/env python
"""Static checks for the report sources (no TeX engine needed).

Run from the report folder:  python tools/lint_tex.py
Exit code = number of problems found.
"""
import csv, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
problems = []

def bad(msg):
    problems.append(msg)

def strip_comments(text):
    # remove % comments that are not escaped (\%)
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in text.split("\n"))

# ---------------------------------------------------------------- collect files
main = os.path.join(ROOT, "main.tex")
files = [main]
src = open(main, encoding="utf-8").read()
for m in re.finditer(r"\\input\{([^}]+)\}", strip_comments(src)):
    p = os.path.join(ROOT, m.group(1) + ("" if m.group(1).endswith(".tex") else ".tex"))
    if not os.path.exists(p):
        bad(f"\\input file missing: {m.group(1)}")
    else:
        files.append(p)

texts = {f: open(f, encoding="utf-8").read() for f in files}
clean = {f: strip_comments(t) for f, t in texts.items()}
rel = lambda f: os.path.relpath(f, ROOT)

# ---------------------------------------------------------------- per-file checks
VERB_ENVS = ("lstlisting",)
for f, t in clean.items():
    # remove verbatim-like environments before brace counting
    body = re.sub(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", "", t, flags=re.S)
    body = body.replace(r"\{", "").replace(r"\}", "")
    depth = 0
    for i, line in enumerate(body.split("\n"), 1):
        for ch in line:
            if ch == "{": depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    bad(f"{rel(f)}:{i}: unbalanced '}}'"); depth = 0
    if depth != 0:
        bad(f"{rel(f)}: {depth} unclosed '{{'")

    # \begin / \end nesting
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", t):
        line = t.count("\n", 0, m.start()) + 1
        if m.group(1) == "begin":
            stack.append((m.group(2), line))
        else:
            if not stack:
                bad(f"{rel(f)}:{line}: \\end{{{m.group(2)}}} without begin")
            elif stack[-1][0] != m.group(2):
                bad(f"{rel(f)}:{line}: \\end{{{m.group(2)}}} closes \\begin{{{stack[-1][0]}}} (line {stack[-1][1]})")
                stack.pop()
            else:
                stack.pop()
    # main.tex legitimately spans document; other files must be closed
    for env, line in stack:
        bad(f"{rel(f)}:{line}: \\begin{{{env}}} never closed")

    # Arabic letters instead of Persian
    for i, line in enumerate(texts[f].split("\n"), 1):
        if "\u064A" in line or "\u0643" in line:
            bad(f"{rel(f)}:{i}: Arabic yeh/kaf (use Persian \u06CC / \u06A9)")

    # listings must be ASCII
    for m in re.finditer(r"\\begin\{lstlisting\}(.*?)\\end\{lstlisting\}", t, flags=re.S):
        for ch in set(m.group(1)):
            if ord(ch) > 126:
                line = t.count("\n", 0, m.start()) + 1
                bad(f"{rel(f)}:{line}: non-ASCII character {ch!r} inside lstlisting")

    # \code / \en arguments: \code uses \detokenize, braces must balance inside
    for m in re.finditer(r"\\code\{", t):
        j, d = m.end(), 1
        while j < len(t) and d:
            d += {"{": 1, "}": -1}.get(t[j], 0); j += 1
        arg = t[m.end():j - 1]
        if "\n" in arg:
            bad(f"{rel(f)}:{t.count(chr(10),0,m.start())+1}: \\code argument spans lines")
        if re.search(r"[\u0600-\u06FF]", arg):
            bad(f"{rel(f)}:{t.count(chr(10),0,m.start())+1}: Persian text inside \\code (detokenized, LTR)")

all_clean = "\n".join(clean.values())

# ---------------------------------------------------------------- labels / refs
labels = re.findall(r"\\label\{([^}]+)\}", all_clean)
for l in set(labels):
    if labels.count(l) > 1:
        bad(f"duplicate label: {l}")
refs = set(re.findall(r"\\(?:ref|eqref|pageref|autoref)\{([^}]+)\}", all_clean))
for r in sorted(refs - set(labels)):
    bad(f"\\ref to undefined label: {r}")
for l in sorted(set(labels) - refs):
    if l.startswith(("fig:", "tab:", "lst:")):
        bad(f"label never referenced in the text: {l}")

# every float must have caption + label
for f, t in clean.items():
    for env in ("figure", "table", "codelisting"):
        for m in re.finditer(r"\\begin\{%s\}(.*?)\\end\{%s\}" % (env, env), t, flags=re.S):
            line = t.count("\n", 0, m.start()) + 1
            if "\\caption" not in m.group(1):
                bad(f"{rel(f)}:{line}: {env} without \\caption")
            if "\\label" not in m.group(1):
                bad(f"{rel(f)}:{line}: {env} without \\label")

# ---------------------------------------------------------------- citations
cites = set()
for m in re.finditer(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", all_clean):
    cites.update(k.strip() for k in m.group(1).split(","))
bibs = re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", all_clean)
for b in set(bibs):
    if bibs.count(b) > 1:
        bad(f"duplicate bibitem: {b}")
for c in sorted(cites - set(bibs)):
    bad(f"\\cite of unknown key: {c}")
for b in sorted(set(bibs) - cites):
    bad(f"bibitem never cited: {b}")
# order of first citation must match bibliography order (IEEE)
first = []
for m in re.finditer(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", all_clean):
    for k in m.group(1).split(","):
        k = k.strip()
        if k not in first:
            first.append(k)
if [b for b in bibs] != [k for k in first if k in bibs]:
    bad("bibliography order differs from first-citation order:\n    bib:  " + " ".join(bibs) + "\n    cite: " + " ".join(first))

# ---------------------------------------------------------------- files
for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", all_clean):
    if m.group(1) == "figures/logo.png":      # optional, guarded by \IfFileExists
        continue
    if not os.path.exists(os.path.join(ROOT, m.group(1))):
        bad(f"missing image: {m.group(1)}")

for m in re.finditer(r"table\s*\[([^\]]*)\]\s*\{([^}]+\.csv)\}", all_clean):
    opts, path = m.group(1), m.group(2)
    full = os.path.join(ROOT, path)
    if not os.path.exists(full):
        bad(f"missing pgfplots table: {path}"); continue
    with open(full, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    header = rows[0]
    if any(len(r) != len(header) for r in rows[1:] if r):
        bad(f"{path}: ragged CSV rows")
    used = re.findall(r"(?:^|,)\s*(?:x|y|meta)\s*=\s*([A-Za-z_][\w]*)", opts)
    used += re.findall(r"\\thisrow\{([^}]+)\}", opts)
    for col in used:
        if col not in header:
            bad(f"{path}: column '{col}' not in header {header}")

for m in re.finditer(r"Path=([^,\]]+)", clean[main]):
    d = os.path.join(ROOT, m.group(1).strip())
    if not os.path.isdir(d):
        bad(f"font path missing: {m.group(1)}")
for name in ("Vazirmatn-Regular", "Vazirmatn-Bold", "Vazirmatn-Light", "Vazirmatn-Black", "DejaVuSansMono", "DejaVuSansMono-Bold"):
    if not os.path.exists(os.path.join(ROOT, "fonts", name + ".ttf")):
        bad(f"font file missing: fonts/{name}.ttf")

# ---------------------------------------------------------------- package order
pk = [m.group(1) for m in re.finditer(r"\\usepackage(?:\[[^\]]*\])?\{([^}]+)\}", clean[main])]
if "xepersian" in pk and pk[-1] != "xepersian":
    bad("packages loaded after xepersian: " + ", ".join(pk[pk.index("xepersian") + 1:]))

# ---------------------------------------------------------------- report
for p in problems:
    print("PROBLEM:", p)
print(f"{len(files)} files, {len(labels)} labels, {len(refs)} refs, {len(cites)} cites, {len(bibs)} bibitems: "
      f"{len(problems)} problem(s)")
sys.exit(len(problems))
