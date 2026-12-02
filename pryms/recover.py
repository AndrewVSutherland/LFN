#!/usr/bin/env python3
"""Recover genus-3 curves X with Jac(X) ~ A x E for the generic L-functions realized by Prym varieties.

For the targets in the plan, the surface A of the L-function is not a Jacobian, and the surfaces
file lists it as the Prym variety of a genus-3 curve X over an elliptic curve E, [X]/E.  For each
target, run g3match_hyp (hyperelliptic X) or g3match_spq (plane quartics X) with the planned height
and flags; each searches for X with L_p(X) = L_p(A) L_p(E') for some elliptic curve E' at every
prime of the data.  Then use PARI/GP (recover.gp) to verify the candidates: at every prime of the
data where the model is smooth, the local factor of X must be that of A times that of the planned E
(given in the plan by a Weierstrass model; its isogeny class is what matters), and E must have good
reduction there.  Among the verified candidates, the one of least height, then least
|discriminant|, then lexicographically first coefficients is reported, with whether it is the curve
listed for the L-function in data/all_surfaces_1500.gp up to x -> -x, 1/x, -1/x (hyperelliptic) or
up to the signed permutations of x, y, z (quartics) (same_as_known); for a quartic that is not, a
matrix M in GL3(Z) with entries in [-3, 3] such that F_known(M (x,y,z)^T) = +-F is sought, an
isomorphism over Q (same_as_known = "isomorphic: M").  A plane quartic is reported in
its canonical form, the lexicographically least coefficient vector of its images under the signed
permutations of x, y, z and the sign of the form, and the candidates are verified in that order
until one passes, after a check of their traces at the first ten primes of the data where they are
smooth.

usage: recover.py [--threads T] [--only N_k,...] [--out FILE] [--workdir DIR] [--g3match-hyp PATH]
                  [--g3match-spq PATH] [--lpolys DIR] [--plan FILE] [--sols FILE] [--surfaces FILE]
"""
import argparse, os, re, subprocess, sys, time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def read_tsv(fn):
    with open(fn) as f:
        cols = f.readline().rstrip("\n").split("\t")
        return [dict(zip(cols, ln.rstrip("\n").split("\t"))) for ln in f if ln.strip()]


def gp_curve(s):
    """'[[f0,..],[h0,..]]' -> GP [P, Q]"""
    f, h = s.replace(" ", "")[2:-2].split("],[")
    return f"[Pol(Vecrev([{f}])), Pol(Vecrev([{h}]))]"


def known_pryms(sols, surfaces):
    """label N_k -> (curve, E) for the k-th L-function of conductor N in the sols file whose entry in
    the surfaces file (matched by conductor and prefix) is a Prym variety [curve]/E"""
    byN = defaultdict(list)
    for line in open(sols):
        if line.strip():
            N, rest = line.strip().split(":", 1)
            byN[int(N)].append([int(x) for x in rest.split(":", 3)[3][1:-1].split(",")])
    surf = defaultdict(list)
    for N, desc, pre in re.findall(r'\[(\d+),\s*[+-]1,\s*"([^"]*)",\s*\[([^\]]*)\]\]', open(surfaces).read()):
        surf[int(N)].append((desc, [int(x) for x in pre.split(",")]))
    known = {}
    for N, lfns in byN.items():
        for k, a in enumerate(lfns):
            m = [d for d, pre in surf[N] if a[:len(pre)] == pre[:len(a)]]
            if len(m) == 1 and re.fullmatch(r"\[[^\[\]]*\]/\S+", m[0]):
                known[f"{N}_{k}"] = tuple(m[0].rsplit("/", 1))
    return known


def gp_run(lines):
    res = subprocess.run(["gp", "-q", "-s", "1G"], input="\n".join(lines), capture_output=True, text=True)
    if res.returncode != 0 or any("***" in l and "Warning" not in l for l in (res.stdout + res.stderr).splitlines()):
        sys.exit(f"gp failed:\n{res.stdout}{res.stderr}")
    return res.stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--g3match-hyp", default=os.path.join(ROOT, "g2match", "g3match_hyp"))
    ap.add_argument("--g3match-spq", default=os.path.join(ROOT, "g2match", "g3match_spq"))
    ap.add_argument("--lpolys", default=os.path.join(ROOT, "jacobians", "lpolys"))
    ap.add_argument("--plan", default=os.path.join(HERE, "plan.tsv"))
    ap.add_argument("--sols", default=os.path.join(ROOT, "data", "allsols1500_extended.txt"))
    ap.add_argument("--surfaces", default=os.path.join(ROOT, "data", "all_surfaces_1500.gp"))
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--only", default="", help="comma-separated labels N_k to run (default: all)")
    ap.add_argument("--out", default=os.path.join(HERE, "recovered.tsv"))
    ap.add_argument("--workdir", default=os.path.join(HERE, "work"))
    args = ap.parse_args()

    plan = read_tsv(args.plan)
    if args.only:
        want = set(args.only.split(","))
        plan = [r for r in plan if r["label"] in want]
    known = known_pryms(args.sols, args.surfaces)
    os.makedirs(args.workdir, exist_ok=True)
    gpfile = os.path.join(HERE, "recover.gp")

    cols = ["label", "N", "k", "tool", "height", "flags", "E", "candidates", "curve", "curve_height", "disc",
            "agree", "disagree", "skipped", "known", "same_as_known", "seconds"]
    out = open(args.out, "w")
    out.write("\t".join(cols) + "\n")
    t_all = time.time(); nok = nsame = niso = 0
    for r in plan:
        label, tool, H, flags, E = r["label"], r["tool"], r["height"], r["flags"].split(), r["E"]
        N = int(label.split("_")[0])
        lfile = os.path.join(args.lpolys, f"lpolys_{label}.txt")
        cfile = os.path.join(args.workdir, f"{label}.cand")
        t0 = time.time()
        prog = args.g3match_hyp if tool == "hyp" else args.g3match_spq
        if os.path.exists(cfile):
            os.remove(cfile)                      # (g3match_spq appends to its -o file)
        cmd = [prog, lfile, H] + flags + ["--threads", str(args.threads), "-o", cfile]
        with open(os.path.join(args.workdir, f"{label}.log"), "w") as log:
            rc = subprocess.run(cmd, stderr=log, stdout=subprocess.DEVNULL).returncode
        if rc != 0:
            sys.exit(f"{label}: {os.path.basename(prog)} exited with status {rc}; see {args.workdir}/{label}.log")
        lines = [ln.strip().split(":", 1) for ln in open(cfile) if ":" in ln]
        raw = [c for _, c in lines]

        best = None
        if raw:
            if tool == "hyp":
                call = f'process("{lfile}", {E}, [{", ".join(gp_curve(c) for c in raw)}]);'
            else:
                call = f'qprocess("{lfile}", {E}, [{", ".join(f"[{c}, {d}]" for d, c in lines)}]);'
            res = gp_run([f'read("{gpfile}");', call])
            for ln in res.splitlines():           # in order of height, |disc|, coefficients
                if not ln.startswith("CAND|"):
                    continue
                x = ln.split("|")
                if x[2] == "0":
                    continue                      # (quartics) its traces are not those of A x E
                i, ht, disc, agree, disagree, skipped = x[1], x[-5], x[-4], x[-3], x[-2], x[-1]
                if disagree == "0":
                    curve = raw[int(i) - 1] if tool == "hyp" else x[2].replace(" ", "")
                    best = dict(curve=curve, curve_height=ht, disc=disc, agree=agree, disagree=disagree,
                                skipped=skipped.strip("[]").replace(" ", "") or "-")
                    break
        secs = time.time() - t0
        kn = known.get(label)
        row = dict(label=label, N=N, k=label.split("_")[1], tool=tool, height=H, flags=" ".join(flags) or "-", E=E,
                   candidates=len(raw), seconds=f"{secs:.1f}", known="/".join(kn) if kn else "-",
                   same_as_known="-")
        if best:
            row.update(best); nok += 1
            if kn:
                same = (f'sameq({gp_curve(row["curve"])}, [{kn[0].strip("[]")}])' if tool == "hyp" else
                        f'qsameq(qform({row["curve"]}), {kn[0].strip("[]")})')
                q = gp_run([f'read("{gpfile}");', f'print({same})'])
                row["same_as_known"] = "yes" if q.strip() == "1" else "no"
                nsame += row["same_as_known"] == "yes"
                if tool == "spq" and row["same_as_known"] == "no":
                    q = gp_run([f'read("{gpfile}");',
                                f'print(qisom({kn[0].strip("[]")}, qform({row["curve"]}), 3))'])
                    if q.strip() != "0":
                        row["same_as_known"] = "isomorphic: " + q.strip().replace(" ", ""); niso += 1
            print(f"{label}: h={row['curve_height']} {row['curve']}  ({row['candidates']} candidates, {secs:.1f}s)",
                  flush=True)
        else:
            row.update(curve="NOT FOUND", curve_height="-", disc="-", agree="-", disagree="-", skipped="-")
            print(f"{label}: NOT FOUND ({len(raw)} candidates, {secs:.1f}s)", flush=True)
        out.write("\t".join(str(row[c]) for c in cols) + "\n"); out.flush()
    print(f"recovered {nok}/{len(plan)}, {nsame} the known curve up to the substitutions above and {niso} "
          f"isomorphic to it by a matrix in GL3(Z), in "
          f"{time.time() - t_all:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
