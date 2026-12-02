# Build lfn in four precision variants for the linear programming:
#   lfn-ld      long double (BITS=64)
#   lfn-dd      double-double (BITS=106, uses QD)
#   lfn-flt128  __float128 (BITS=113)
#   lfn-qd      quad-double (BITS=212, uses QD)
# Each variant is linked with a copy of the modified GLPK in ../glpk compiled
# with the same value of BITS.
#
# Paths to libraries that are not in the default search paths; override on
# the command line, e.g. make MPFI_INC=/opt/mpfi/include MPFI_LIB=/opt/mpfi/lib
FLINT_INC ?= /usr/local/include/flint
FLINT_LIB ?= /usr/local/lib
QD_INC    ?= /usr/local/include
QD_LIB    ?= /usr/local/lib
MPFI_INC  ?= /usr/local/include
MPFI_LIB  ?= /usr/local/lib

CXX     = g++
CFLAGS  = -O2 -march=native -fopenmp
GLPK    = ../glpk
INC     = -I$(GLPK) -I$(QD_INC) -I$(FLINT_INC) -I$(MPFI_INC)
LDFLAGS = -L$(FLINT_LIB) -L$(QD_LIB) -L$(MPFI_LIB)
LIBS    = -lflint -lfplll -lmpfi -lmpfr -lgmp -lquadmath -lz -lm -lpthread

BITS_ld = 64
BITS_dd = 106
BITS_flt128 = 113
BITS_qd = 212
# double-double and quad-double arithmetic require SSE rather than x87 doubles
ARCH_dd = -mno-80387
ARCH_qd = -mno-80387
QDLIB_dd = -lqd
QDLIB_qd = -lqd

SRC = lfn.c lfactor.c ftable.c K.c m61mod.c fplll_wrapper.cpp
HDR = lfn.h cutoff_points.h m61mod.h fplll_wrapper.h

all: lfn-ld lfn-dd lfn-flt128 lfn-qd

lfn-%: $(SRC) $(HDR) libglpk-%.a
	$(CXX) $(CFLAGS) $(ARCH_$*) -DBITS=$(BITS_$*) $(INC) -o $@ $(SRC) libglpk-$*.a $(LDFLAGS) $(QDLIB_$*) $(LIBS)

libglpk-%.a: $(wildcard $(GLPK)/*.c) $(wildcard $(GLPK)/*.h)
	rm -rf glpk-$* && mkdir glpk-$*
	for f in $(GLPK)/*.c; do \
		$(CXX) $(CFLAGS) $(ARCH_$*) -DBITS=$(BITS_$*) -I$(GLPK) -I$(QD_INC) \
			-c $$f -o glpk-$*/`basename $$f .c`.o || exit 1; \
	done
	ar rcs $@ glpk-$*/*.o

clean:
	rm -rf lfn-ld lfn-dd lfn-flt128 lfn-qd libglpk-*.a glpk-*

.PRECIOUS: libglpk-%.a
