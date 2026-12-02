#!/usr/bin/env python3
"""Recover the genus-2 Jacobians realizing the generic L-functions from their L-polynomial data.

For each target in the plan, run g2match with the planned height and flags, then use PARI/GP
(recover.gp) to process every candidate curve it reports:
  * determine the quadratic twist d by which the candidate realizes the target (d = 1 for an
    exact match; candidates from --twist searches that are not global twists are discarded),
  * untwist: the twist by d = 1 (mod 4) of y^2 + h y = f is y^2 + h y = d f + (d - 1)/4 h^2,
  * verify the result: the local factor at every good prime in the data, and that the odd part
    of its conductor (PARI genus2red) equals the odd part of N.
Among the verified curves, all in g2match's canonical form (see canon in recover.gp), the one of
least height, then least |discriminant|, then lexicographically first (f0,...,f6), then least index
of h in g2match's list of ten, is reported for each target, with whether it is isomorphic over Q to the curve listed for its L-function in
data/all_surfaces_1500.gp (see isoq in recover.gp) and whether it is that model exactly.  The
column complete says whether the search height covers every model of that height: for a twist
d != 1, a model of height H of the target's curve comes from a model of the twist of height at most
(H + |d - 1|)/|d| (see untwist in recover.gp).

usage: recover.py [--threads T] [--only N_k,...] [--out FILE] [--workdir DIR] [--g2match PATH]
                  [--lpolys DIR] [--plan FILE] [--sols FILE] [--surfaces FILE]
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


def known_jacobians(sols, surfaces):
    """label N_k -> the [f,h] listed in the surfaces file for the k-th L-function of conductor N in
    the sols file, matched (like ef) by conductor and prefix; only labels whose known surface is a
    Jacobian are included."""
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
            if len(m) == 1 and m[0].startswith("[["):
                known[f"{N}_{k}"] = m[0]
    return known


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--g2match", default=os.path.join(ROOT, "g2match", "g2match"))
    ap.add_argument("--lpolys", default=os.path.join(HERE, "lpolys"))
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
    known = known_jacobians(args.sols, args.surfaces)
    os.makedirs(args.workdir, exist_ok=True)

    cols = ["label", "N", "k", "height", "flags", "candidates", "twist_d", "search_curve", "curve",
            "curve_height", "disc", "agree", "disagree", "skipped", "oddcond", "complete", "iso_to_known",
            "same_as_known", "seconds"]
    out = open(args.out, "w")
    out.write("\t".join(cols) + "\n")
    t_all = time.time(); nok = nsame = 0
    for r in plan:
        label, H, flags = r["label"], r["height"], r["flags"].split()
        N = int(label.split("_")[0])
        lfile = os.path.join(args.lpolys, f"lpolys_{label}.txt")
        cfile = os.path.join(args.workdir, f"{label}.cand")
        t0 = time.time()
        cmd = [args.g2match, lfile, H] + flags + ["--threads", str(args.threads), "-o", cfile]
        with open(os.path.join(args.workdir, f"{label}.log"), "w") as log:
            rc = subprocess.run(cmd, stderr=log, stdout=subprocess.DEVNULL).returncode
        if rc != 0:
            sys.exit(f"{label}: g2match exited with status {rc}; see {args.workdir}/{label}.log")
        raw = [ln.strip().split(":", 1)[1] for ln in open(cfile) if ":" in ln]

        best = None
        if raw:
            gp_in = [f'read("{os.path.join(HERE, "recover.gp")}");',
                     f'process("{lfile}", {N}, [{", ".join(gp_curve(c) for c in raw)}]);']
            res = subprocess.run(["gp", "-q", "-s", "1G"], input="\n".join(gp_in), capture_output=True, text=True)
            if res.returncode != 0 or any("***" in l and "Warning" not in l for l in (res.stdout + res.stderr).splitlines()):
                sys.exit(f"{label}: gp failed:\n{res.stdout}{res.stderr}")
            for ln in res.stdout.splitlines():
                if not ln.startswith("CAND|"):
                    continue
                x = ln.split("|")
                if x[2] == "0":
                    continue                      # not a global quadratic twist of the target
                i, d, f, h, ht, disc, agree, disagree, skipped, oddcond = x[1:]
                if disagree != "0" or oddcond != "1":
                    continue
                key = (int(ht), int(disc), abs(int(d)) != 1, int(d))
                if best is None or key < best[0]:
                    best = (key, dict(twist_d=d, search_curve=raw[int(i) - 1], curve=f"[{f},{h}]",
                                      curve_height=ht, disc=disc, agree=agree, disagree=disagree,
                                      skipped=skipped.strip("[]").replace(" ", "") or "-", oddcond=oddcond,
                                      complete="yes" if (int(ht) + abs(int(d) - 1)) // abs(int(d)) <= int(H)
                                      else "no"))
        secs = time.time() - t0
        row = dict(label=label, N=N, k=label.split("_")[1], height=H, flags=" ".join(flags) or "-",
                   candidates=len(raw), seconds=f"{secs:.1f}", iso_to_known="-", same_as_known="-")
        if best:
            row.update(best[1]); nok += 1
            e = known.get(label)
            if e:
                q = (f'read("{os.path.join(HERE, "recover.gp")}");'
                     f'print(isoq({gp_curve(row["curve"])}, {gp_curve(e)}, lpread("{lfile}"), {N}))')
                row["iso_to_known"] = "yes" if subprocess.run(["gp", "-q"], input=q, capture_output=True,
                                                                 text=True).stdout.strip() == "1" else "NO"
                row["same_as_known"] = "yes" if e.replace(" ", "") == row["curve"].replace(" ", "") else "no"
                nsame += row["same_as_known"] == "yes"
            print(f"{label}: h={row['curve_height']} d={row['twist_d']} {row['curve']}  "
                  f"({row['candidates']} candidates, {secs:.1f}s)", flush=True)
        else:
            row.update(twist_d="-", search_curve="-", curve="NOT FOUND", curve_height="-", disc="-", agree="-",
                       disagree="-", skipped="-", oddcond="-", complete="-")
            print(f"{label}: NOT FOUND ({len(raw)} candidates, {secs:.1f}s)", flush=True)
        out.write("\t".join(str(row[c]) for c in cols) + "\n"); out.flush()
    print(f"recovered {nok}/{len(plan)}, {nsame} identical to the known model, in {time.time() - t_all:.0f}s "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
