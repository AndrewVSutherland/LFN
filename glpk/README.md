# Modified GLPK

This directory contains a modified copy of part of
[GLPK](https://www.gnu.org/software/glpk/) (the GNU Linear Programming Kit),
version 5.0, by Andrew Makhorin and others (see `AUTHORS`). GLPK is free
software, distributed under the GNU General Public License, version 3 or
later; the full text is in `COPYING`. The modified files are distributed
under the same license.

**These files have been modified** by Andrew R. Booker (July 2023 – January
2024) for use in the computations of *L-functions from nothing*. They are not the original GLPK
5.0 source, and the GLPK authors are not responsible for the changes. The file
`glpk-5.0.diff` gives the complete differences from the GLPK 5.0 release
(`glpk-5.0.tar.gz`, SHA-256
`4a1013eebb50f728fc601bdd833b0b2870333c3b3e5a816eeba921d95bec6f15`).

## Contents

The directory contains the 125 files of GLPK 5.0 needed for its simplex
solvers and their API, taken from `src/` and its subdirectories `api`,
`bflib`, `draft`, `env`, `intopt`, `misc`, `npp`, `proxy` and `simplex`, with
the directory structure flattened; and one new file, `real.h`. Of these
files, 11 are unchanged, and the other 114 are modified as follows. The
remaining parts of GLPK (MathProg, MiniSat, AMD, COLAMD, the bundled zlib,
the documentation and the examples) are not included.

## Modifications

1. **Configurable floating-point type.** Every use of `double` (apart from
   three casts in progress messages) has been replaced by a type `REAL`,
   defined in the new header `real.h` according to the macro `BITS`:

   | `BITS` | `REAL` | precision |
   |---|---|---|
   | 53 or less | `double` | 53 bits |
   | 54–64 | `long double` | 64 bits |
   | 65–106 | `dd_real` (double-double, from the QD library) | 106 bits |
   | 107–113 | `__float128` | 113 bits |
   | 114 or more | `qd_real` (quad-double, from the QD library) | 212 bits |

   `real.h` also defines the corresponding machine epsilon `EPSILON`, macros
   `FABS`, `FLOOR`, `CEIL` and `SQRT` for the elementary functions, and
   conversions to and from MPFR and to `double` and `int`. The replacement
   was made mechanically, so it also changed the word "double" in some
   comments.

2. **Tolerances scaled with the precision.** The absolute and relative
   tolerances of the simplex methods and of the related routines (for
   example in `spydual.c`, `spxprim.c`, `spxchuzr.c`, `spychuzc.c`,
   `glpapi12.c` and the preprocessor `npp*.c`) have been multiplied by
   `EPS_RATIO = EPSILON/DBL_EPSILON`, and uses of `DBL_EPSILON` replaced by
   `EPSILON`, so that they scale with the precision of `REAL`.

3. **Memory pool.** In `dmp.c` the atoms of the dynamic memory pool are
   aligned to 16 bytes instead of 8, and the maximum atom size is increased
   from 256 to 512 bytes, to accommodate the larger types.

4. **Compilation as C++.** Since `dd_real` and `qd_real` are C++ classes,
   all files are compiled as C++: explicit casts have been added to the
   results of the allocation functions and to `void *` arguments, `extern
   "C"` guards to the headers, and `const` qualifiers where needed;
   identifiers that are C++ keywords (such as `try`) have been renamed; and
   unary `+` on `REAL` values, which the QD types do not support, has been
   removed.

5. **Build.** Header paths have been adjusted for the flattened directory,
   and `stream.c` uses the system `<zlib.h>`.

The API (the functions declared in `glpk.h`) is unchanged, except that its
real-valued arguments and results have type `REAL`.

## Building

The files are compiled with the same value of `BITS` as the program that uses
them; see `../lfn/Makefile`, which builds one library for each precision
(`libglpk-ld.a`, `libglpk-dd.a`, `libglpk-flt128.a`, `libglpk-qd.a`).
