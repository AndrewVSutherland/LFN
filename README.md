# L-functions from nothing

This repository contains the source code for the computations in
*L-functions from nothing* by Andrew R. Booker and Andrew V. Sutherland,
[arXiv:2612.02193](https://arxiv.org/abs/2612.02193).

## Contents

| directory | contents |
|---|---|
| `lfn/` | `lfn`, the search for L-functions of modular abelian surfaces with given conductor and local root numbers, by linear programming and lattice reduction; and `extend_generic.sh`, the `lfn` runs that extend the prefixes of the 206 generic L-functions to length at least 1000 (see below) |
| `badfactors/` | `badfactors`, which determines the conductor and the unknown Euler factors of an abelian surface from its Dirichlet coefficients at the remaining primes; `K0gen` and `K0tab`, an optional faster rigorous evaluation of the Bessel function K₀ from precomputed tables, which it uses by default in place of `K0K1` (see below); `K0tab.pdf`, notes describing that evaluation; `fetch_platt.py`, which downloads the interval header it uses (see below); and `shim/crlibm.h`, a fail-fast stand-in for crlibm |
| `ef/` | `ef` and `eflp`, which show by the Rankin–Selberg method that each L-function found by `lfn` belongs to at most one isogeny class of modular abelian surfaces (see below); `ef.gp`, the PARI/GP code they use to compute the L-functions of the known surfaces; and `eflp_script.sh`, the `eflp` runs used in the paper |
| `g2match/` | `g2match`, the search for genus-2 curves y² + h(x)y = f(x) with given local L-factors at a set of good primes, and `g3match_hyp` and `g3match_spq`, the searches for genus-3 curves y² + h(x)y = f(x) and plane quartics whose Jacobian has a surface with given local L-factors as an isogeny factor (see below) |
| `jacobians/` | `recover.py`, which uses `g2match` to find a genus-2 Jacobian for each of the 193 generic L-functions whose known surface is one, from their Dirichlet coefficients a_n with n ≤ 1000 alone (see below); `recover.gp`, the PARI/GP code it uses; `plan.tsv`, the searches it runs; `lpolys/`, the local L-factors it searches with; and `make_lpolys.py`, which derives them from `data/allsols1500_extended.txt` |
| `pryms/` | `recover.py`, which uses `g3match_hyp` and `g3match_spq` to find the genus-3 curve X for 12 of the 13 generic L-functions whose known surface is the Prym variety of X over a curve of genus 1, or a quadratic twist of it, from the same local L-factors (see below); `recover.gp`, the PARI/GP code it uses; `plan.tsv`, the searches it runs; `covers.m`, an explicit map from X to the curve of genus 1 for each of the 13; `verify_covers.m`, the Magma script that checks these maps; `verify_1274_map.m`, the Magma script that checks the shorter form of the map of 1274_1 given in the paper; `find_covers.m`, the Magma script that found them; `surfaces.m`, which the two scripts share; and `Toggle.m`, a Magma package that certifies good reduction at an odd prime of the ramified quadratic twists of the Jacobian of a plane quartic (see below) |
| `glpk/` | a modified version of GLPK 5.0, compiled with a configurable floating-point type (double, long double, `__float128`, double-double or quad-double); see `glpk/README.md` |
| `data/` | the L-functions found by `lfn` for conductors up to 1500, and the known surfaces they are matched with (see below) |

`badfactors` and `eflp` share `lfactor.c` (enumeration of local L-factors),
`K.c` (rigorous evaluation of K₀ and K₁) and `lfn.h` with `lfn`.

## Dependencies

| library | used by | notes |
|---|---|---|
| [GMP](https://gmplib.org/) | all | |
| [MPFR](https://www.mpfr.org/) | lfn, badfactors, ef, eflp | |
| [MPFI](https://gitlab.inria.fr/mpfi/mpfi) | lfn, badfactors, eflp | interval arithmetic; tested with 1.5.5 |
| [FLINT](https://flintlib.org/) | lfn, badfactors, ef, eflp | version 3 or later (includes Arb) |
| [fplll](https://github.com/fplll/fplll) | lfn | lattice reduction |
| [Magma](https://magma.maths.usyd.edu.au/) | pryms (`verify_covers.m`, `verify_1274_map.m`, `find_covers.m`, `Toggle.m`) | tested with V2.29-10 (`Toggle.m` with V2.29-8); `find_covers.m` also needs the `endomorphisms` package of Costa, Mascot, Sijsling and Voight, from [CHIMP](https://github.com/edgarcosta/CHIMP) (tested at revision `d37a448`) |
| [PARI/GP](https://pari.math.u-bordeaux.fr/) | ef, eflp, jacobians, pryms | tested with 2.19.0 (`pryms/recover.py` with 2.18.1); ef and eflp need the `elldata` package (see below), and the `recover.py` scripts run `gp` |
| [QD](https://www.davidhbailey.com/dhbsoftware/) | lfn (`lfn-dd`, `lfn-qd`), eflp and the modified GLPK | double-double and quad-double arithmetic; tested with 2.3.23 |
| libquadmath | lfn, eflp | `__float128` arithmetic; part of GCC |
| zlib | lfn, eflp | |
| OpenMP | lfn, badfactors, eflp, g2match, g3match_hyp, g3match_spq | part of GCC |
| libnuma | g3match_spq | optional: with it, `g3match_spq` keeps a copy of its sieve bitmap on each NUMA node |
| [Platt's `int_double14.2.h`](https://github.com/djplatt/code/blob/42b21426718e542daa2b006dc05ea2d7f26426e6/includes/int_double14.2.h) | badfactors | interval arithmetic on doubles, by D. J. Platt; downloaded at build time (see below) |

A C/C++ compiler supporting GNU extensions (tested with GCC 13) and GNU make
are required. `badfactors` takes its input from
[smalljac](https://math.mit.edu/~drew/)'s `lpdata` or from a file of
Dirichlet coefficients; smalljac is not needed to build it. `g2match` and
`g3match_hyp` and `g3match_spq` need an x86-64 CPU. They use AVX-512 (F, BW,
VL and DQ, as on Intel Xeon CPUs since Skylake-SP and AMD CPUs since Zen 4) when
the compiler targets it, as `-march=native` does on such a CPU, and otherwise versions of the same
operations built from AVX2 or SSE2 instructions, which give the same results
more slowly (see below). `jacobians/recover.py` and `pryms/recover.py` need
Python 3.

## Platt's interval header

`badfactors` searches in double-precision interval arithmetic using David
Platt's `int_double14.2.h` from
[djplatt/code](https://github.com/djplatt/code), revision
`42b21426718e542daa2b006dc05ea2d7f26426e6` (SHA-256 of the header
`37cc444d50998799e4783a3fb8b7ad038d379c6ddebf5827d41f320278ea308e`). The
header is not included in this repository; `badfactors/fetch_platt.py`
downloads the unmodified file into `deps/platt/` and checks its SHA-256, and
the `badfactors` Makefile runs it if the header is missing.

`int_double` needs the SSE rounding mode set to round toward −∞. Rather than
setting it globally, as the header's own initialization does, `badfactors`
sets it only around its interval computations and restores it afterwards,
reading and writing the control register with its own volatile instructions
and explicit dependencies; the header is used unmodified. The header also
includes `crlibm.h` for transcendental functions, which `badfactors` does not
use; `shim/crlibm.h` provides stubs that abort if one is ever called.

`make badfactors_mpfi` builds the same program (compiled with `-DMPFI_ONLY`)
with the whole search in MPFI instead; it does not use Platt's header, and is
slower.

`K0tab` is an optional extra. `make badfactors_k0k1` builds the same program
(compiled with `-DNO_K0TAB`) with K₀ computed by `K0K1` instead, at the same
precision; it does not use `K0gen` or its tables. The evaluation of K₀ is not
the dominant cost of determining the bad Euler factors (computing the prefixes
of Dirichlet coefficients is), and `badfactors_k0k1` gives the same results
as `badfactors` for the 102 genus 2 Jacobians of even discriminant and the 13
Prym surfaces in `data/`, in two to three times the time (see
`badfactors/K0tab.pdf`).

## Building

Libraries outside the default search paths are given on the `make` command
line, for example

    cd lfn
    make MPFI_INC=/opt/mpfi/include MPFI_LIB=/opt/mpfi/lib QD_INC=/opt/qd/include QD_LIB=/opt/qd/lib

builds `lfn-ld`, `lfn-dd`, `lfn-flt128` and `lfn-qd`, each linked with a
copy of the modified GLPK compiled for the corresponding floating-point type,
and

    cd badfactors
    make MPFI_INC=/opt/mpfi/include MPFI_LIB=/opt/mpfi/lib

builds `K0gen`, generates the table `K0data.c`, fetches Platt's header if it
is not already in `deps/platt/` (or in the directory given by `PLATT_INC`), and
builds `badfactors` (`make badfactors_k0k1` skips `K0gen` and `K0data.c`). Then

    cd ef
    make PARI_INC=/opt/pari/include PARI_LIB=/opt/pari/lib

builds `ef` and `eflp-dd` (double-double precision), with the code in `ef.gp`
compiled into both programs. Finally,

    cd g2match
    make

builds `g2match`, `g3match_hyp` and `g3match_spq` (`GMP_INC` and `GMP_LIB`
locate GMP if necessary), and `make check` runs a short self-test of each (85 s
on the machine below, most of it for `g3match_spq`). On a CPU without AVX-512 F,
BW, VL and DQ, the AVX-512 intrinsics they use are replaced by the versions in
`include/simd512_emu.h` (selected by `include/simd512.h`), built from AVX2
instructions, or from SSE2 instructions (part of every x86-64 CPU) if the
compiler does not target AVX2. On a CPU with them but without AVX-512 VBMI, such
as Skylake-SP or Cascade Lake, the one VBMI instruction that `g3match_spq` uses,
a byte permute, is built from AVX-512 BW instructions (`include/simd512_bw.h`).
At 32 threads on a 16-core AMD Ryzen AI Max+ 395, recovering all 193 Jacobians
(see below) took 576 s with AVX-512, 790 s with the AVX2 versions and 1054 s
with the SSE2 versions, and recovering the 12 Pryms took 827 s with AVX-512,
846 s with AVX-512 but not VBMI (`-march=skylake-avx512`), 1251 s with the AVX2
versions and 1564 s with the SSE2 versions, with the same results. On a CPU with
AVX-512, `make ARCH="-march=native -mno-avx512f"` builds the AVX2 version and
`make ARCH=-march=x86-64` the SSE2 version, and `make test-simd` compares each
version, AVX2 and SSE2, and the version of the VBMI byte permute, with the
AVX-512 instruction on random inputs (on a CPU with AVX-512 VBMI as well, since
that is a VBMI instruction).
Running any of the programs without arguments prints its usage. If a shared
library is installed outside the runtime search path, set `LD_LIBRARY_PATH`
or add `-Wl,-rpath,<dir>` to `LDFLAGS`.

## Completeness checks

`ef` and `eflp` implement the Rankin–Selberg method described in the paper
(section "Certifying completeness"), which shows that for each L-function found
by `lfn` there is at most one isogeny class of modular abelian surfaces with
its conductor, local root numbers and prefix; `eflp` adds the linear
programming described in "Using linear programming". Both compute the
L-function of the matching known surface in PARI/GP, and take the Euler factors
at the primes dividing the conductor from it; these agree with the Euler
factors determined from the data of `lfn` in every case. From the `ef`
directory,

    ./ef ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp

checks every line of `allsols1500_extended.txt`, first without and then with
GRH, and prints a line for each L-function that it does not certify without
GRH (about a minute). Some of those were then certified without GRH by
`eflp`; the runs are listed in `eflp_script.sh`, and each prints `res > 0` if
it succeeds.

The elliptic curves are read from PARI's `elldata` package. If it is installed
in a nonstandard location, set the environment variable `GP_DATA_DIR` to the
directory containing it.

## Recovering the Jacobians

For 193 of the 206 generic L-functions, listed in `jacobians/generic.txt`, the
known surface in `all_surfaces_1500.gp` is the Jacobian of a genus-2 curve;
for the other 13 it is a Prym variety. `jacobians/recover.py` finds these 193
curves again from the Dirichlet coefficients a_n with n ≤ 1000 alone.

`g2match` takes local L-factors at a set of good primes and a height bound H.
It reports the curves y² + h(x)y = f(x), with h ∈ {0,1}[x] of degree at most 3
and f of degree at most 6 with |f_i| ≤ H, whose reduction at every listed prime
is smooth and has the given local factor: L_p(T) for a line `p,a1,a2`, or just
a1 for a line `p,a1`. It reports exactly these curves, one model for each class
under the obvious symmetries of these models. A prime whose (a1, a2) occurs for
no smooth curve over F_p is ignored, since every realizing curve must then have
bad reduction there. It builds the candidates modulo a product
of primes by the Chinese remainder theorem from their reductions, sieves them
with bitmaps at further small primes, and filters the survivors by point counts
at the remaining primes. Its input files have one line for each good prime below
1000, in increasing order and with the full factors first: `p,a1,a2` for the full local factor
L_p(T) = 1 + a1 T + a2 T² + p a1 T³ + p² T⁴, or `p,a1` for its linear
coefficient alone. A trace-only line is not allowed for p = 2, which `g2match`
folds into the enumeration; that needs the full factor. A line whose p is not a
prime below 1000, a trace-only line for p = 2, or a full factor after a trace
line is an error, and so is a file with no full factor left at an odd prime
p ≤ 79, from which the candidates are built, after `--pskip`. With `--pskip p`
the prime p is ignored, which admits models with bad reduction at p. With `--twist` the sign of a1 may differ at each prime,
so that the quadratic twists of the L-function are found among the candidates.

The file `jacobians/lpolys/lpolys_N_k.txt` corresponds to the k-th line,
counting from 0, of conductor N in `allsols1500_extended.txt`. It lists the full
local factor at each good prime p ≤ 31 and a1 at each good prime 31 < p < 1000.
These are the factors determined by a_n for n ≤ 1000, with a1 = −a_p and
a2 = a_p² − a_{p²}. `jacobians/make_lpolys.py` derives the files. From the top
directory,

    python3 jacobians/recover.py

runs `g2match` for each label in `plan.tsv` with the height and flags given
there, and processes the candidates in PARI/GP (`recover.gp`). For each
candidate it does the following:
1. it determines the quadratic twist d by which the candidate's L-function
   differs from the target's (d = 1 for an exact match);
2. if d ≠ 1, it untwists: for d ≡ 1 (mod 4) the twist by d of
   y² + h(x)y = f(x) is y² + h(x)y = d·f(x) + ((d−1)/4)·h(x)², since
   (2y + h)² = d(4f + h²);
3. it verifies the result: the local factor at every prime in the file at
   which the model has good reduction, and the odd part of the conductor
   (`genus2red`).

Every curve is put in the canonical form of the models `g2match` reports
(`canon` in `recover.gp`): h is one of `g2match`'s ten standard polynomials, and
among the images of the model under the substitutions x ↦ −x, (x, y) ↦ (−x, −y)
and x ↦ 1/x that fix h, the one that passes `g2match`'s symmetry test
(`f_is_canonical`) is taken. For each label the script writes to
`jacobians/recovered.tsv` the verified curve of least height, then least
discriminant, then lexicographically first (f_0, …, f_6), then least index k of
h in `g2match`'s list `hs[10]`. This is the convention of `all_surfaces_1500.gp`,
whose models are the lexicographically first of the canonical minimal models of
least height. The discriminant comes before the coefficients because the search
also finds non-minimal models: in 1146_0, 1206_1 and 1312_2, a model whose
discriminant is 2¹⁰ times larger has the same height and comes first
lexicographically. In 816_1, 1104_2 and 1408_6 the search also finds models of
least height of curves not isomorphic to the one in `all_surfaces_1500.gp`, and
the same order chooses that one. The choice depends neither on the order in
which `g2match` reports its candidates nor on how PARI/GP reduces models. The
script also checks that the curve is isomorphic over Q to the curve in
`all_surfaces_1500.gp`, and records whether it is the same model:
- The two must have the same Igusa invariants. These curves have no
  automorphisms other than the hyperelliptic involution, since their Jacobians
  have no extra endomorphisms. So one is the quadratic twist of the other by
  some squarefree d.
- The known curve must also have the local factors in the file and conductor N
  away from 2. Then every odd prime dividing d divides N.
- Finally, it checks that each such d ≠ 1 is excluded by a good prime p < 1000
  with a_p ≠ 0 and χ_d(p) = −1.

All 193 are found, each identical to the model in `all_surfaces_1500.gp`. On a
16-core AMD Ryzen AI Max+ 395 the run takes 579 s of wall-clock time with
32 threads (2707 s of CPU time), and 1478 s with one thread; the results are the
same. The option `--only N_k,...` runs a subset of the labels, and `--threads`
sets the number of threads.

For 188 of the labels, `plan.tsv` searches at the height of the model in
`all_surfaces_1500.gp`. For the 8 of these whose model has bad reduction at a
prime not dividing N, it adds `--pskip` for that prime. The other 5 (893_0,
901_0, 1343_0, 1462_1 and 1490_2) have models of height 101 to 422. For these,
the plan searches with `--twist` for the quadratic twist by d = 5, −7, −3, 5 and
−3 respectively, and skips the primes at which that twist has bad reduction. The
untwisting map above commutes with the substitutions x ↦ (ax + b)/(cx + e) in
GL₂(Z) and y ↦ y + t. So it takes the models of the twist one-to-one to the
models of the curve with 4f + h² ≡ 0 (mod d), and a model of height H comes from
a model of the twist of height at most (H + |d − 1|)/|d|. The plan's heights 85,
43, 58, 21 and 76 are these bounds for the heights of the models in
`all_surfaces_1500.gp`, so the search finds every such model of at most that
height (column `complete` of `recovered.tsv`). Untwisting gives the model in
`all_surfaces_1500.gp`.

## Recovering the Pryms

For the other 13 generic L-functions, the known surface A in
`all_surfaces_1500.gp` is given as `[X]/E`: the Prym variety of a genus-3 curve X
over an elliptic curve E, so that Jac(X) is isogenous to A × E; for 1274_1 it
is given as `[X]/E twisted by 33`, the quadratic twist by 33 of the Prym
variety of X over a curve of genus 1 that has no rational point and whose
Jacobian is E (see "The covers of the Pryms" below). For three of
them, 945_1, 969_1 and 1456_1, X is hyperelliptic, and for the other ten it is a
plane quartic. For all of them but 1274_1, whose quartic has height 102,
`pryms/recover.py` finds X again from the same files
`jacobians/lpolys/lpolys_N_k.txt`.

`g3match_hyp` takes the same input files as `g2match` and a height bound H. It
reports the curves y² + h(x)y = f(x), with h ∈ {0,1}[x] of degree at most 4 and
f of degree at most 8 with |f_i| ≤ H, whose reduction at every listed prime p is
smooth and has local factor L_p(T)(1 + bT + pT²) for some integer b with
|b| ≤ 2√p, for a line `p,a1,a2`, or linear coefficient a1 + b for such a b, for a
line `p,a1`. The b may differ from prime to prime; that they are the a_p of one
elliptic curve is left to the verification. As with `g2match`, it reports one
model for each class under the obvious symmetries, folds p = 2 into the
enumeration when the file has a line for it, and with `--pskip p` ignores p. A full
factor is used only for p ≤ 127.

`g3match_spq` does the same for smooth plane quartics F(x, y, z) = 0 with
integer coefficients of absolute value at most H, for H ≤ 63. It reports one
model for each class under the signed permutations of x, y and z, as
`|disc|:[c_0,…,c_14]`, with the coefficients of x⁴, x³y, x³z, x²y², x²yz, x²z²,
xy³, xy²z, xyz², xz³, y⁴, y³z, y²z², yz³ and z⁴ in this order and disc the
discriminant of F. With `--bad p,...` it reports only quartics whose
discriminant is divisible by each of these primes; given the primes dividing N,
at which A, and so X, has bad reduction, this discards most candidates.
`g3match_spq` reports every quartic with these properties, but not only these: a
quartic whose reduction at a listed prime p is singular, or has p + 1 + a1 + e
points over F_p for some e ∈ {−1, 0, 1} (as it would if E had bad reduction at
p), can pass the test at p, so its candidates must be verified. It builds the
candidates modulo a prime ℓ ≤ 127, or modulo 3ℓ, 5ℓ or 15ℓ if that is at most
127, from the classes of quartics over F_ℓ compatible with the local factor at
ℓ, which it enumerates at the start; sieves them with bitmaps at further small
primes; and tests the survivors by point counts at the remaining primes. Its
input lines may be in any order, and a line for p = 2 may have the linear
coefficient alone. With `--pskip p` it ignores p, as `g3match_hyp` does, and
`g3match_spq --selftest` builds a random quartic, searches for it and checks
that it is found.

From the top directory,

    python3 pryms/recover.py

runs `g3match_hyp` or `g3match_spq` for each label in `pryms/plan.tsv` with the
height given there, which is that of the curve in `all_surfaces_1500.gp`, and,
for the quartics, `--bad` with the primes dividing N. The quartics of 737_0 and
1397_0 have bad reduction at a prime not dividing N, 5 and 2 respectively (at
5, E has bad reduction too), so the plan adds `--pskip` for that prime. It
verifies the
candidates in PARI/GP (`pryms/recover.gp`). At every prime p in the file at
which the model is smooth, its local factor must be L_p(T)(1 − a_p(E)T + pT²),
or its linear coefficient a1 − a_p(E), where E is the elliptic curve given in
the plan (Cremona's 15a1, 19a1 and 14a1 for the hyperelliptic curves, and 11a1,
27a1, 35a1, 335a1 and 550a1 for the quartics; any curve isogenous to it would
do), and E must have good reduction at p. PARI's `hyperellcharpoly` gives the
local factor of a hyperelliptic model at an odd prime; at p = 2, which it does
not handle in genus 3, `recover.gp` counts the points over F₂, F₄ and F₈, and
for a line `p,a1` it counts the points over F_p. For a quartic it counts the
points over F_p, F_{p²} and F_{p³}, or over F_p for a line `p,a1`, and it
tests smoothness at p directly, by whether F and its partial derivatives have
a common zero over the algebraic closure of F_p. For each label the script
writes to `pryms/recovered.tsv` the verified curve of least height, then least
discriminant, then lexicographically first coefficients: (f_0, …, f_8, h_0, …,
h_4) for a hyperelliptic model, and for a quartic the lexicographically least
coefficient vector among its images under the signed permutations of x, y, z
and the sign of F, which is the form reported. It also records whether the
curve is that of `all_surfaces_1500.gp` up to the substitutions x ↦ −x, 1/x,
−1/x (with h made to have coefficients in {0, 1} by a substitution
y ↦ y + c(x)), or for a quartic up to the signed permutations of x, y, z. For a
quartic F that is not, it looks for a matrix M in GL₃(Z) with entries in
[−3, 3] such that the known quartic, composed with M, is ±F; then M is an
isomorphism over Q between the two curves.

All 12 are found. Eight are the model in `all_surfaces_1500.gp` up to the
substitutions above: the three hyperelliptic curves and the quartics of 561_1,
737_0, 1026_3, 1210_0 and 1397_0. The quartics of 550_0, 665_0, 702_1 and 1298_3
are isomorphic over Q to the model in `all_surfaces_1500.gp` by a matrix in
GL₃(Z) with entries in {−1, 0, 1, 2}, and have the same height and |disc|, but
their canonical forms come first. On a 16-core AMD Ryzen AI Max+ 395 the run
takes 827 s of wall-clock time with 32 threads (22418 s of CPU time), starting
from an empty cache: `g3match_spq` keeps the classes of quartics over F_ℓ that
it enumerates in `$TMPDIR` (or the directory given by `--cache-dir`), and for
most of the quartics their enumeration takes most of the time. `g3match_spq`
chooses its primes partly by timing a few configurations, so its choice, and the
time a search takes, can differ from one run to the next. The number of
candidates can differ too, since the representatives it finds of the classes
over F_ℓ do, but the recovered curves do not. The option `--only N_k,...` runs
a subset of the labels, and `--threads` sets the number of threads.

## The covers of the Pryms

For 12 of the 13 Prym varieties, `pryms/covers.m` gives an explicit morphism
φ: X → E₀ defined over Q, of prime degree d, from the curve X of
`all_surfaces_1500.gp` to a curve E₀ in the isogeny class E given there. It is
given by two rational functions u, v in the affine coordinates of X (x/z and
y/z for a plane quartic, x and y for y² + h(x)y = f(x)), with φ(P) = (u(P), v(P))
on the Weierstrass model of E₀. For 1274_1 the quartic X has no morphism of
degree 6 to an elliptic curve over Q, and `covers.m` gives a morphism
φ = (u, v): X → C defined over Q, of degree d = 6, to the curve of genus 1

    C: v² = 21(17 + 58u + 81u² − 40u³ − 4u⁴),

which has no rational point and whose Jacobian is E₀ (see below); its entry
has the coefficients of this quartic g as a last component. In what follows
the base B of the cover is E₀, or C for 1274_1. From the top directory (the
scripts load `pryms/surfaces.m` and `pryms/covers.m` by paths relative to it),

    magma -b pryms/verify_covers.m < /dev/null

checks them, in about 7 s on the AMD Ryzen AI Max+ 395 above. For each label
it checks that X is a smooth curve of genus 3 (a nonsingular plane quartic, or y² + h(x)y = f(x) with 4f + h² squarefree of
degree 7 or 8), that E₀ is isogenous over Q to E, that (u, v) satisfies the
equation of B in the function field Q(X), and that u has degree 2d; for 1274_1
it also checks that g is a squarefree quartic, so that C is a smooth curve of
genus 1, and that the Jacobian of C, which is y² = x³ − 27Ix − 27J for the
invariants I and J of g, is isomorphic to E₀. Then φ is a
nonconstant rational map from X to B, so a morphism since X is smooth and
projective, and its degree is d, since u has degree 2 on B.

The map φ factors through a largest unramified abelian cover B′ → B. It is
unique, so it is defined over Q, and its degree e is the order of the kernel
of φ^*: Jac(B) → Jac(X). Here e divides d, and e < d since B′ has genus 1 and X
has genus 3, so e = 1 when d is prime. For 1274_1, where d = 6, the script
checks that φ reduces modulo 5 to a morphism of degree 6 from the reduction of
X to that of C, and that the fibre of this morphism over the point (3, 4) of C
over F₅ consists of a point of degree 1 and a point of degree 5. Then the Galois
group of the Galois closure of Q(X)/Q(C), a transitive subgroup of S₆, contains
a 5-cycle: it contains the corresponding group for the function fields of the
reductions as a decomposition group, and that group contains the Frobenius
element of the fibre. A transitive subgroup of S₆ containing a 5-cycle is
primitive, so there is no field strictly between Q(C) and Q(X), and e = 1
again. (The comments in `verify_covers.m` give the details. For any composite
d the script looks for a prime p and a fibre of the reduction modulo p that
consists of distinct points, one of them of prime degree greater than d/2.)
The script also checks that E₀ has no rational subgroup of order 3, which
gives e ≤ 2 by itself, as in the paper.

So φ^*: Jac(B) → Jac(X)
is injective, Jac(X) is isogenous to E₀ × P for the Prym variety
P = ker(φ_*: Jac(X) → Jac(B))⁰, where Jac(B) is isomorphic to E₀,
and the principal polarization of Jac(X) induces one of type (1, d) on P.
Finally, at every prime p of `jacobians/lpolys/lpolys_N_k.txt` at which the
model of X and E₀ have good reduction, it checks that the local factor of P,
L_p(X)/L_p(E₀), is L_p(χ_t(p)T), where L_p(T) is the factor of the file (or just
its linear coefficient, from the number of points of X over F_p, for a line
`p,a1`), and χ_t is the quadratic character of Q(√t), where t is the twist in
the description of the surface (`twisted by t`, t = 1 if there is none):

| label | X | E₀ | d | t |
|---|---|---|---|---|
| 550_0 | plane quartic | 11a3 | 2 | 1 |
| 561_1 | plane quartic | 11a3 | 2 | 1 |
| 665_0 | plane quartic | 35a3 | 2 | 1 |
| 702_1 | plane quartic | 27a3 | 2 | 1 |
| 737_0 | plane quartic | 335a1 | 2 | 1 |
| 945_1 | hyperelliptic | 15a3 | 3 | 1 |
| 969_1 | hyperelliptic | 19a1 | 5 | 1 |
| 1026_3 | plane quartic | 27a3 | 2 | 1 |
| 1210_0 | plane quartic | 550a1 | 2 | 1 |
| 1274_1 | plane quartic | 53361bd3, the Jacobian of C | 6 | 33 |
| 1298_3 | plane quartic | 11a3 | 2 | 1 |
| 1397_0 | plane quartic | 11a1 | 3 | 1 |
| 1456_1 | hyperelliptic | 14a4 | 5 | 1 |

For 1274_1, t = 33: the Prym variety P of φ: X → C is the quadratic twist
by 33 of the surface of the L-function, whose factor at a prime p with
χ₃₃(p) = −1 has a1 of the opposite sign, so the surface is P ⊗ χ₃₃. (As X
is not hyperelliptic, the twist by χ₃₃ of Jac(X) is not the Jacobian of a
twist of X.) `find_covers.m` determines the twist from the local factors and
checks that it is the twist in the description up to a square factor. The
Jacobian E₀ of C, with a-invariants [1,−1,0,−116727,18903968] and conductor
3²·7²·11², is the quadratic twist by 33 of Cremona's 49a3,
y² + xy = x³ − x² − 107x + 552.

The base of this cover is given as C, and not as an elliptic curve, because C
has no rational point: it has no point over Q₃ or Q₇, which `verify_covers.m`
reports (the argument above does not use it). So X has no rational point
either. Nor does X have a morphism of degree 6 to an elliptic curve over Q.
The script reports that L₁₇(X)/L₁₇(E₀) is irreducible over Q, so P is simple
over Q and φ^*(Jac(C)) is the only elliptic curve in Jac(X); the principal
polarization of Jac(X) induces 6 times the principal one on it. So for a
morphism ψ: X → E of degree 6 to an elliptic curve over Q, ψ^* would be φ^*
composed with an isomorphism from E to Jac(C), and ψ_* and φ_* would have the
same kernel. The maps Pic¹(X) → E and Pic¹(X) → Pic¹(C) = C induced by ψ and φ
would then have the same fibres, and C would be isomorphic to E over Q.

In `covers.m` the function u of 1274_1 is a quotient of two polynomials of
degree 12 in x/z and y/z with coefficients of up to 8 digits, and v a quotient
of two polynomials of degree 24 with coefficients of up to 16 digits. The
paper gives the same map in a shorter form. Let f be the quartic form of X,
let ℓ = 3x + 4y − 2z, and let

    F₁ = 181x⁴ − 137x³y − 38x³z + 76x²y² + 129x²yz + 159x²z² + 445xy³ + 453xy²z
         − 143xyz² − 86xz³ + 163y⁴ + 282y³z + 9y²z² − 22yz³ + 53z⁴,
    F₀ = 317x⁴ + 59x³y + 406x³z − 243x²y² + 369x²yz + 691x²z² + 105xy³ + 153xy²z
         + 601xyz² + 510xz³ + 175y⁴ + 290y³z + 441y²z² + 682yz³ + 321z⁴.

Then

    u = F₁/F₀,    v = D/(4ℓF₀²),    where D = det ∂(F₁, F₀, f)/∂(x, y, z)

is a form of degree 9. From the top directory,

    magma -b pryms/verify_1274_map.m < /dev/null

checks this, in about 3 s. It checks that these two functions are the u and v
of `covers.m` in the function field Q(X), so that what `verify_covers.m`
proves holds for the short form. It also checks, without `covers.m`, that f
divides D² − 16ℓ²F₀⁴g(F₁/F₀) and not F₀, so that v² = g(u) on X; that the
scheme F₁ = F₀ = f = 0 is reduced of dimension 0 and degree 4, so that the
quartics F₁ = 0 and F₀ = 0 meet X in four common points and u has
16 − 4 = 12 poles on X, which gives the degree 12/2 = 6 of φ again; and that
du = −ℓv·dx/f_y in the chart z = 1, where f_y is the derivative of f(x, y, 1),
and that the divisor of φ^*(du/v) is the divisor cut on X by the line ℓ = 0,
which consists of four distinct points. As du/v has no zero and no pole on C,
φ is ramified at these four points, with index 2, and nowhere else. Finally
it checks that g/21 has integer coefficients and no root in P¹(F₃), so that
W⁴g(U/W) has valuation 1 at 3 for all U, W in Z₃ not both divisible by 3 and
C has no point over Q₃, and that E₀ is the quadratic twist by 33 of 49a3. (The forms F₁ and F₀ were found by
lattice reduction among the pairs of quartic forms with quotient u on X; the
script does not use how they were found.)

The maps were found with the `endomorphisms` package of Costa, Mascot,
Sijsling and Voight:

    magma -b chimp:=<path>/CHIMP.spec pryms/find_covers.m < /dev/null

writes `pryms/covers.m`, in about 200 s. For each label, `MorphismOfSmallDegree`
finds, from the period matrices of X and of each curve of the isogeny class, the
tangent representation of a morphism Jac(X) → E₀ of least degree, and the curve
E₀ with the least degree is used. `Correspondence` then computes the map
P ↦ π(P − P₀) + Q₀, where π: Jac(X) → E₀ is that morphism, by Cantor's algorithm
from a point P₀ of X that is not a Weierstrass point and a point Q₀ of E₀ (of
order greater than 2, or O for 1274_1). The map is defined over the field of
definition of P₀:
- for 11 of the curves, X has such a rational point;
- the three rational points that a search to height 1000 finds on the
  hyperelliptic curve of 969_1 are Weierstrass points; with P₀ over a quadratic
  field, subtracting the image of one of them, W₀, gives P ↦ π(P − W₀), defined
  over Q;
- the quartic of 1274_1 has no rational point. With P₀ on the line x = 0, over
  the quartic field K it generates, the map ψ(P) = π(P − P₀) is defined over K,
  where it is φ followed by an isomorphism from C to E₀. The script looks for T′
  in E₀(K) such that 2ψ + T′ is defined over Q, which is so exactly when
  σ(T′) − T′ = 2ψ(σ(P₀)) for every embedding σ of K. Summing over the four
  embeddings gives 4T′ = Tr(T′) − 2W, with Tr(T′) in E₀(Q) and W in E₀(K) the
  sum of ψ over the four points of X on the line. Two solutions of 4T′ = −2W in
  E₀(K) make 2ψ + T′ rational (they differ by the rational point of order 2);
  this map is φ followed by a 2-covering C → E₀. Its fibre over O is a rational
  divisor of degree 4 on C, so the pullback by ψ of the Riemann–Roch space of
  the corresponding divisor of E₀ over K, the points Q with 2Q = −T′, has a
  basis in Q(X), which the script finds by taking traces from K. This basis
  embeds C in P³ as the intersection of two quadrics. Two singular quadrics of
  their pencil are defined over Q, and one of them is a cone over a conic with
  a rational point; a parameter u of that conic is a function of degree 2 on C,
  and another quadric of the pencil gives v with v² = g(u) for a quartic g,
  which is minimised and reduced.

In the first two cases the script then writes the translate φ + R, for R among
the small rational points of E₀, with the shortest expression. For 1274_1 it
writes the shortest of the forms of (u, v) obtained from the two solutions T′,
the substitutions u ↦ −u, 1/u and −1/u, and the automorphism of C that is the
translation by the rational point of order 2 of E₀. It also determines the twist: the unique
squarefree integer s, divisible only by 2 and the primes of bad reduction of the
model of X, of E₀ and of the L-function, such that χ_s(p) is the ratio of the
linear coefficients of the local factors of P and of the L-function at every
good prime p ≤ 100 at which they are nonzero. It checks that s is the twist t
of the description up to a square factor (for 1274_1, s = t = 33), and writes t. Its choices do not depend on the
generators Magma picks for E₀(Q), and rerunning it reproduces `covers.m`
exactly. `verify_covers.m` checks the result without using the package.

## Good reduction of quadratic twists

`pryms/Toggle.m` is a Magma package for the lemma on quadratic twists in the
paper (section "The isogeny class of conductor 1274"). Let q be an odd prime and
f a quartic form in x, y, z over Z with f = cQ² + qG, where c is prime to q, Q is
a quadratic form whose reduction modulo q defines a smooth conic, and G is a
quartic form whose reduction meets that conic in eight distinct points over the
algebraic closure of F_q. Then f = 0 is a smooth plane quartic X over Q, and the
twist of Jac(X), or of any abelian variety isogenous to an abelian subvariety of
it, by a quadratic character has good reduction at q exactly when the character
is ramified at q.

`QuadraticTwistGoodReductionCertificate(f, q)` returns `true, c, Q, G` if it
finds such c, Q and G, and `false, 0, 0, 0` otherwise. It takes Q from the
factorization of f modulo q and does not change coordinates, so `false` does not
show that there is no such expression for another model of X, or that the twists
have bad reduction. `VerifyQuadraticTwistGoodReductionCertificate(f, q, c, Q, G)`
checks given c, Q and G. For the quartic of height 102 in that section of the
paper, in Magma started from the top directory,

    Attach("pryms/Toggle.m");
    R<x,y,z> := PolynomialRing(Integers(), 3);
    f := 44*x^4 - 22*x^3*y + 11*x^3*z - 65*x^2*y^2 - 47*x^2*y*z + 38*x^2*z^2
        + 13*x*y^3 - 65*x*y^2*z - 90*x*y*z^2 - 6*x*z^3 + 23*y^4 - 18*y^3*z
        - 102*y^2*z^2 - 36*y*z^3 + 15*z^4;
    QuadraticTwistGoodReductionCertificate(f, 3);
    QuadraticTwistGoodReductionCertificate(f, 11);

finds c = 2, Q = x² + 2xy + 2xz + 2y² at 3 and c = 1, Q = xy + 4xz + y² + 2yz + 2z²
at 11, as in the paper.

## Data

`data/allsols1500_extended.txt` has one line for each L-function of a modular
abelian surface with conductor N ≤ 1500 found by `lfn`, in the form

    N:r:mask:qtwist:[a_1,a_2,...]

where bit i of `r` gives the local root number at the (i+1)th smallest prime
dividing N (0 for +1, 1 for −1), `mask` is 0 (no root numbers are masked),
`qtwist` lists the quadratic twists used in the search, in the form of the
`-q` option of `lfn`, separated by `.`, and `a_n` are the Dirichlet
coefficients in the arithmetic normalization. The prefixes were extended
beyond the length found in the search by further runs of `lfn`. For the 206
generic L-functions, the runs in `lfn/extend_generic.sh` extend the prefixes
of length 148 found in the search to length at least 1000, by lattice
reduction alone, in about 30 CPU-hours in total; the prefixes in
`allsols1500_extended.txt` agree with their results, and some are longer. The
prefixes of the reducible L-functions (those of products of elliptic curves
and of newforms with quadratic coefficients) were then extended to length at
least 1000 using PARI/GP, after proving that these extensions are unique.

`data/all_surfaces_1500.gp` lists the known surfaces, one for each line of
`allsols1500_extended.txt` (`ef` and `eflp` match them by conductor and
prefix), as `[N, ε, description, [a_1,a_2,...]]`, where ε is the global root
number and the description is one of

* `E1*E2` for a product of elliptic curves, given by Cremona labels of isogeny
  classes, e.g. `11a*11a`;
* `[f,h]` for the Jacobian of y² + h(x)y = f(x), with f and h given by their
  lists of coefficients in increasing degree;
* an LMFDB label such as `13.2.e.a` for a newform with quadratic coefficients;
* an LMFDB label such as `2.0.3.1-73.1-a` for the Weil restriction of an
  elliptic curve over a quadratic field;
* `X/E` for the Prym variety of a genus 3 curve X with a map to a curve of
  genus 1 whose Jacobian is in the isogeny class E, where X is a plane quartic
  in x, y, z or `[f,h]` for the hyperelliptic curve y² + h(x)y = f(x), and E is
  a Cremona label of an isogeny class or a list of a-invariants; the curve of
  genus 1 is an elliptic curve of the class E, except for 1274_1, where it has
  no rational point and `pryms/covers.m` gives its equation;
* `X/E twisted by d` for the quadratic twist by d (by the character of
  Q(√d)) of such a Prym variety; this is the form of the entry of 1274_1.

For all but the Prym varieties the description determines the L-function, and
the prefix (of 150 coefficients) only serves to match the surface with the
data from `lfn`; for the Prym varieties the prefix is the L-function used by
`ef` and `eflp`.

## License

The code in this repository, apart from the directory `glpk/`, is
distributed under the MIT License; see `LICENSE`.

The directory `glpk/` contains a modified version of GLPK 5.0, which is
distributed under the GNU General Public License, version 3 or later. It
contains the GLPK license (`COPYING`), its `AUTHORS` file, a notice
describing our modifications (`README.md`), and the complete diff against the
GLPK 5.0 release (`glpk-5.0.diff`). Since the `lfn` and `eflp` executables
link with the modified GLPK, they are covered by the GNU General Public
License, version 3 or later.

The other dependencies, including Platt's header, are not included in this
repository and are distributed under their own licenses.
