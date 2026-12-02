#!/usr/bin/env python3
"""Derive the g2match L-polynomial files from the Dirichlet coefficients found by lfn.

usage: make_lpolys.py [sols-file] [labels-file] [outdir] [nmax]

Defaults: ../data/allsols1500_extended.txt, generic.txt and lpolys/ (relative to this
script), and nmax = 1000.  Each label N_k in the labels file names the k-th line (counting
from 0) of conductor N in the sols file, whose lines have the form N:r:mask:qtwist:[a_1,...].
Only a_n with n <= nmax are used.  For each label this writes <outdir>/lpolys_<N>_<k>.txt
containing, for every good prime p (p not dividing N):

  p,a1,a2   if p^2 <= nmax   (the full local factor; p <= 31 when nmax = 1000)
  p,a1      if p   <= nmax < p^2   (the trace only)

where the local factor is  L_p(T) = 1 + a1 T + a2 T^2 + p a1 T^3 + p^2 T^4  and
  a1 = -a_p,   a2 = a_p^2 - a_{p^2}.
"""
import os, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def primes_upto(n):
    s = bytearray([1]) * (n + 1)
    s[0:2] = b"\x00\x00"
    for i in range(2, int(n**0.5) + 1):
        if s[i]:
            s[i*i::i] = bytearray(len(s[i*i::i]))
    return [i for i in range(n + 1) if s[i]]


def main():
    sols = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data", "allsols1500_extended.txt")
    labels = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "generic.txt")
    outdir = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "lpolys")
    nmax = int(sys.argv[4]) if len(sys.argv) > 4 else 1000

    byN = defaultdict(list)
    for line in open(sols):
        line = line.strip()
        if line:
            N, rest = line.split(":", 1)
            byN[int(N)].append(rest.split(":", 3)[3])
    os.makedirs(outdir, exist_ok=True)
    nfiles = 0
    for label in open(labels):
        label = label.strip()
        if not label or label.startswith("#"):
            continue
        N, k = map(int, label.split("_"))
        a = [int(x) for x in byN[N][k].strip()[1:-1].split(",")]
        if len(a) < nmax:
            sys.exit(f"{label}: only {len(a)} coefficients, need {nmax}")
        if a[0] != 1:
            sys.exit(f"{label}: a_1 != 1")
        an = lambda n: a[n - 1]
        with open(os.path.join(outdir, f"lpolys_{N}_{k}.txt"), "w") as f:
            for p in primes_upto(nmax):
                if N % p == 0:
                    continue
                if p * p <= nmax:
                    f.write(f"{p},{-an(p)},{an(p)**2 - an(p*p)}\n")
                else:
                    f.write(f"{p},{-an(p)}\n")
        nfiles += 1
    print(f"wrote {nfiles} files to {outdir}/ (a_n for n <= {nmax})")


if __name__ == "__main__":
    main()
