/* isoclass.h - the one exported entry point of isoclass.c.
 *
 * Standalone tool: compile isoclass.c alone (it has a main).  In-process
 * (g3match_spq): compile isoclass.c with -DISOCLASS_NO_MAIN into an object
 * and call isoclass_run directly -- no shell-out, no census files.
 *
 * isoclass_run is serial-reentrant: -T globals are reset on entry, all
 * per-run allocations are freed on exit, and the caller's OpenMP thread
 * count is restored.  `log` receives the census summary (stdout when NULL);
 * progress/diagnostics go to stderr.  With a -T spec, *forms_out gets the
 * sum of compatible orbit sizes (the enumeration size for that prime) and
 * *nclasses_out the number of compatible classes.  Returns 0 on success, and
 * 3 when the target admits pointless curves (N1 = 0) and the families `fam`
 * do not cover them at p (BERG needs an F_p-point; see isoclass.c).
 */
#ifndef ISOCLASS_H
#define ISOCLASS_H
#include <stdio.h>
#include <stdint.h>
#include <stddef.h>
int isoclass_run(uint32_t p,int fam,int nth,int mode,const char*dumpf,
                 const char*tspec,const char*opath,const char*patchout,
                 size_t clcap,FILE*log,double*forms_out,
                 unsigned long long*nclasses_out);
/* 1 = disable the -T mode's batched Hasse-Witt pre-filter (A/B lever; the
 * staged exact N1/disc/N2/N3 chain is then the whole filter, as pre-2026-07-05).
 * Settable by the embedding caller (g3match_spq --nohw) or `isoclass -nohw`. */
extern int isoclass_nohw;
/* 1 if the families `fam` meet every class compatible with the -T spec `tspec` at p
 * (0: the target admits pointless curves, N1 = 0, which they miss; isoclass_run then
 * returns 3).  Callers that cache isoclass output check this before using a cache. */
int isoclass_covers(uint32_t p,int fam,const char*tspec);
#endif
