# Build the completeness checks (see "Completeness checks" in ../README.md):
#   ef        the Rankin-Selberg check using the known prefix
#   eflp-dd   the same check combined with the linear system used by lfn, by
#             linear programming in double-double precision (BITS=106, uses QD)
# Both include ef_common.c, the terms of the explicit formula that they share.
# eflp-dd shares lfactor.c, ftable.c and K.c with lfn (in ../lfn), and is
# linked with a copy of the modified GLPK in ../glpk compiled with BITS=106.
#
# Paths to libraries that are not in the default search paths; override on
# the command line, e.g. make PARI_INC=/opt/pari/include PARI_LIB=/opt/pari/lib
FLINT_INC ?= /usr/local/include/flint
FLINT_LIB ?= /usr/local/lib
PARI_INC  ?= /usr/local/include
PARI_LIB  ?= /usr/local/lib
QD_INC    ?= /usr/local/include
QD_LIB    ?= /usr/local/lib
MPFI_INC  ?= /usr/local/include
MPFI_LIB  ?= /usr/local/lib

CC      = gcc
CXX     = g++
CFLAGS  = -O2 -march=native
LFN     = ../lfn
GLPK    = ../glpk

all: ef eflp-dd

# the GP code in ef.gp is compiled into ef and eflp-dd, as a null-terminated
# array of bytes
ef.gp.h: ef.gp
	od -An -v -tx1 ef.gp | sed 's/\([0-9a-f][0-9a-f]\)/0x\1,/g' > $@
	echo 0x00 >> $@

ef: ef.c ef_common.c pari.c eig.c ef.gp.h
	$(CC) $(CFLAGS) -DEMBED_GP_SOURCE -I$(PARI_INC) -I$(FLINT_INC) -o $@ ef.c pari.c eig.c \
		-L$(FLINT_LIB) -L$(PARI_LIB) -lflint -lpari -lmpfr -lgmp -lm

EFLP_SRC = eflp.c pari.c eig.c $(LFN)/lfactor.c $(LFN)/ftable.c $(LFN)/K.c
EFLP_HDR = ef_common.c $(LFN)/lfn.h $(LFN)/cutoff_points.h

# double-double arithmetic requires SSE rather than x87 doubles
eflp-dd: $(EFLP_SRC) $(EFLP_HDR) ef.gp.h libglpk-dd.a
	$(CXX) $(CFLAGS) -fopenmp -mno-80387 -DBITS=106 -DEMBED_GP_SOURCE -I$(LFN) -I$(GLPK) \
		-I$(QD_INC) -I$(PARI_INC) -I$(FLINT_INC) -I$(MPFI_INC) -o $@ $(EFLP_SRC) \
		libglpk-dd.a -L$(QD_LIB) -L$(FLINT_LIB) -L$(MPFI_LIB) -L$(PARI_LIB) \
		-lqd -lflint -lmpfi -lpari -lmpfr -lgmp -lquadmath -lz -lm -lpthread

libglpk-dd.a: $(wildcard $(GLPK)/*.c) $(wildcard $(GLPK)/*.h)
	rm -rf glpk-dd && mkdir glpk-dd
	for f in $(GLPK)/*.c; do \
		$(CXX) $(CFLAGS) -fopenmp -mno-80387 -DBITS=106 -I$(GLPK) -I$(QD_INC) \
			-c $$f -o glpk-dd/`basename $$f .c`.o || exit 1; \
	done
	ar rcs $@ glpk-dd/*.o

clean:
	rm -rf ef eflp-dd ef.gp.h libglpk-dd.a glpk-dd

.PRECIOUS: libglpk-dd.a
