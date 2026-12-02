# Build g2match, the search for genus-2 curves with given local L-factors, and
# g3match_hyp and g3match_spq, the searches for genus-3 hyperelliptic curves and
# plane quartics whose Jacobian has a surface with given local L-factors as a
# factor (see "Recovering the Jacobians" and "Recovering the Pryms" in ../README.md):
#   make            -> ./g2match ./g3match_hyp ./g3match_spq, optimized for the host CPU
#                      (-march=native)
#   make check      build, then run the self-checks (they print "Found target." twice
#                   and "X0 RECOVERED up to W")
#   make test-simd  compare the AVX2 and SSE2 versions of the AVX-512 intrinsics
#                   (include/simd512_emu.h) with the AVX-512 instructions; needs
#                   a CPU with AVX-512 F, BW, VL, DQ and VBMI
# All three use AVX-512 F, BW, VL and DQ when the compiler targets them, as
# -march=native does on a CPU that has them; otherwise they use versions of the
# same intrinsics built from AVX2, or from SSE2 if the target lacks AVX2
# (include/simd512.h), which give the same results more slowly.  They need an
# x86-64 CPU.  To build for another target, e.g. make ARCH=-march=znver4; on a CPU
# with AVX-512, make ARCH="-march=native -mno-avx512f" builds the AVX2 version
# and make ARCH=-march=x86-64 the SSE2 version.
#
# Paths to GMP if it is not in the default search paths; override on the
# command line, e.g. make GMP_INC=/opt/gmp/include GMP_LIB=/opt/gmp/lib
GMP_INC ?= /usr/local/include
GMP_LIB ?= /usr/local/lib

CC      = gcc
OPT     ?= -O3
ARCH    ?= -march=native

SRCS    = src/g2eulermatch.c src/mpzpolyutil.c src/polyparse.c src/cstd.c
OBJS    = $(SRCS:.c=.o)
G3SRCS  = src/g3eulermatch.c src/mpzpolyutil.c src/polyparse.c src/cstd.c
G3OBJS  = $(G3SRCS:.c=.o)
# g3match_spq: g3match_spq.c includes pcount.c and the engine headers; isoclass.c (the in-process
# enumeration of the classes of quartics over F_p) and quartic_u16.c are built without their mains
SPQSRCS = src/spqbase.c src/spqhw_u.c src/spqhw_batch.c src/spqcover.c src/mpzpolyutil.c src/polyparse.c src/cstd.c
SPQOBJS = $(SPQSRCS:.c=.o) src/isoclass_lib.o src/q16.o
# libnuma, if present, lets g3match_spq keep a copy of its sieve bitmap on each NUMA node
NUMA_OK := $(shell echo 'int main(void){return numa_available();}' | $(CC) -include numa.h -x c - -lnuma -o /dev/null 2>/dev/null && echo 1)
ifeq ($(NUMA_OK),1)
NUMA_FLAGS = -DHAVE_LIBNUMA
NUMA_LIBS  = -lnuma
endif

CFLAGS  = $(OPT) $(ARCH) -fopenmp -Iinclude -I$(GMP_INC) -MMD -MP
LDFLAGS = -fopenmp -L$(GMP_LIB)
LDLIBS  = -lgmp -lm

.PHONY: all check test-simd clean

all: g2match g3match_hyp g3match_spq

g2match: $(OBJS)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

g3match_hyp: $(G3OBJS)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

g3match_spq: src/g3match_spq.c $(SPQOBJS)
	$(CC) $(CFLAGS) $(NUMA_FLAGS) -DPCOUNT_NO_MAIN -Isrc src/g3match_spq.c $(SPQOBJS) $(LDFLAGS) $(LDLIBS) $(NUMA_LIBS) -o $@

src/isoclass_lib.o: src/isoclass.c
	$(CC) $(CFLAGS) -DPCOUNT_NO_MAIN -DISOCLASS_NO_MAIN -Isrc -c $< -o $@

src/q16.o: src/quartic_u16.c
	$(CC) $(CFLAGS) -DQUARTIC_NO_MAIN -c $< -o $@

src/%.o: src/%.c
	$(CC) $(CFLAGS) -c $< -o $@

check: g2match g3match_hyp g3match_spq
	./g2match --check '[[-18,49,-13,-32,-7,1],[1,1,1]]' 49 2>&1 >/dev/null | grep "Found target"
	./g3match_hyp ../jacobians/lpolys/lpolys_1456_1.txt 5 --check '[[-5,3,3,2,-3,-3,-1],[0,1,1,1,1]]' 2>&1 >/dev/null | grep "Found target"
	./g3match_spq --selftest data 2>&1 | grep "X0 RECOVERED up to W"

test-simd:
	@if [ $$($(CC) -march=native -dM -E - </dev/null | \
	         grep -cE '#define __AVX512(F|BW|VL|DQ|VBMI)__ ') = 5 ]; then \
	  for vb in 32 16; do \
	    $(CC) $(OPT) -march=native -DEMU_VB=$$vb -Iinclude tests/simd512_test.c -o tests/simd512_test && \
	    echo -n "$$vb-byte chunks: " && ./tests/simd512_test || exit 1; \
	  done; \
	else echo "test-simd: skipped (this CPU lacks AVX-512 F/BW/VL/DQ/VBMI to compare with)"; fi

clean:
	rm -f g2match g3match_hyp g3match_spq g3match_spq.d tests/simd512_test $(OBJS) $(OBJS:.o=.d) $(G3OBJS) $(G3OBJS:.o=.d) \
	      $(SPQOBJS) $(SPQOBJS:.o=.d)

-include $(OBJS:.o=.d) $(G3OBJS:.o=.d) $(SPQOBJS:.o=.d) g3match_spq.d
