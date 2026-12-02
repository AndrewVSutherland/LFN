# Build badfactors. K0gen generates the K_0 tables in K0data.c (see
# K0tab.pdf); K0PARAMS gives the precision in bits, h = 2^-hbits, and the
# range of the Taylor regime (4 pi sqrt(C) for truncation constants C <= 64).
# badfactors shares lfactor.c, K.c and lfn.h with lfn in ../lfn, uses FLINT
# (Arb) for K0tab and the sums S(x), and uses D. J. Platt's int_double14.2.h,
# which is not included: if it is missing, fetch_platt.py downloads the
# pinned revision into PLATT_INC and checks its SHA-256 (see ../README.md).
#
# Paths to libraries that are not in the default search paths; override on
# the command line, e.g. make MPFI_INC=/opt/mpfi/include MPFI_LIB=/opt/mpfi/lib
FLINT_INC ?= /usr/local/include/flint
FLINT_LIB ?= /usr/local/lib
MPFI_INC  ?= /usr/local/include
MPFI_LIB  ?= /usr/local/lib
PLATT_INC ?= ../deps/platt

LFN      = ../lfn
CC       = gcc
CXX      = g++
CFLAGS   = -O2 -march=native -fopenmp
INC      = -iquote $(LFN) -I$(FLINT_INC) -I$(MPFI_INC)
LDFLAGS  = -L$(FLINT_LIB) -L$(MPFI_LIB)
LIBS     = -lflint -lmpfi -lmpfr -lgmp -lm -lpthread
K0PARAMS = 128 4 100.5

# badfactors is C++ (for int_double); the C files are compiled separately.
# int_double needs SSE arithmetic (badfactors sets the rounding mode only
# around its own computations); shim/crlibm.h stands in for crlibm, which is
# not used.
badfactors: badfactors.cpp K0tab.c K0data.c $(LFN)/lfactor.c $(LFN)/K.c $(LFN)/lfn.h $(PLATT_INC)/int_double14.2.h shim/crlibm.h
	$(CC) $(CFLAGS) $(INC) -c K0tab.c $(LFN)/lfactor.c $(LFN)/K.c
	$(CXX) $(CFLAGS) -msse2 -mfpmath=sse -frounding-math $(INC) -iquote $(PLATT_INC) -iquote shim -o $@ badfactors.cpp K0tab.o lfactor.o K.o $(LDFLAGS) $(LIBS)
	rm -f K0tab.o lfactor.o K.o

# badfactors_mpfi is the same program with the whole search in MPFI; it is
# slower but does not need Platt's header.
badfactors_mpfi: badfactors.cpp K0tab.c K0data.c $(LFN)/lfactor.c $(LFN)/K.c $(LFN)/lfn.h
	$(CC) $(CFLAGS) $(INC) -c K0tab.c $(LFN)/lfactor.c $(LFN)/K.c
	$(CXX) $(CFLAGS) -DMPFI_ONLY $(INC) -o $@ badfactors.cpp K0tab.o lfactor.o K.o $(LDFLAGS) $(LIBS)
	rm -f K0tab.o lfactor.o K.o

# badfactors_k0k1 is the same program (compiled with -DNO_K0TAB) with K_0
# computed by K0K1 instead of K0tab, at the same precision; it is slower, but
# does not use the tables of K0gen.
badfactors_k0k1: badfactors.cpp $(LFN)/lfactor.c $(LFN)/K.c $(LFN)/lfn.h $(PLATT_INC)/int_double14.2.h shim/crlibm.h
	$(CC) $(CFLAGS) $(INC) -c $(LFN)/lfactor.c $(LFN)/K.c
	$(CXX) $(CFLAGS) -DNO_K0TAB -DK0PREC=$(firstword $(K0PARAMS)) -msse2 -mfpmath=sse -frounding-math $(INC) -iquote $(PLATT_INC) -iquote shim -o $@ badfactors.cpp lfactor.o K.o $(LDFLAGS) $(LIBS)
	rm -f lfactor.o K.o

$(PLATT_INC)/int_double14.2.h:
	python3 fetch_platt.py --destination $(PLATT_INC)

K0data.c: K0gen
	./K0gen $(K0PARAMS) > $@

K0gen: K0gen.c $(LFN)/K.c $(LFN)/lfn.h
	$(CC) $(CFLAGS) $(INC) -o $@ K0gen.c $(LFN)/K.c $(LDFLAGS) $(LIBS)

clean:
	rm -f badfactors badfactors_mpfi badfactors_k0k1 K0gen K0data.c
