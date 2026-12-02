#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>

int dbg_level;
unsigned long _cstd_seed;

// --plan-probe support (2026-07-12): re-invoke THIS binary with the CRT generator set
// pinned to `primes` and --estimate, tee its stderr through ours ("  | " prefixed), and
// parse the final canonical summary line "models=<M> ... thread-ns/model=<T>" (all four
// tools share that contract).  The candidate table is timing-based, so callers must
// reject --plan-probe under --jobs (a shard's plan must be a pure function of the CLI).
// Returns 0 on success, -1 on spawn/parse failure.
int planprobe_child (int argc, char **argv, const char *primes, double *models_out, double *tns_out)
{
    char *cargv[256]; int cn = 0;
    for ( int i = 0 ; i < argc && cn < 250 ; i++ ) {
        if ( ! strcmp (argv[i], "--plan-probe") || ! strcmp (argv[i], "--primes") ) { i++; continue; }
        if ( ! strcmp (argv[i], "--estimate") ) continue;
        cargv[cn++] = argv[i];
    }
    cargv[cn++] = "--primes"; cargv[cn++] = (char *)primes;
    cargv[cn++] = "--estimate"; cargv[cn] = 0;
    int fd[2];
    if ( pipe (fd) ) return -1;
    pid_t pid = fork ();
    if ( pid < 0 ) { close (fd[0]); close (fd[1]); return -1; }
    if ( ! pid ) {
        close (fd[0]);
        dup2 (fd[1], 2); close (fd[1]);
        execv ("/proc/self/exe", cargv);
        _exit (127);
    }
    close (fd[1]);
    FILE *cf = fdopen (fd[0], "r");
    char line[4096], last[4096] = "";
    while ( cf && fgets (line, sizeof line, cf) ) {
        fprintf (stderr, "  | %s", line);
        if ( ! strncmp (line, "models=", 7) ) { strncpy (last, line, sizeof last - 1); last[sizeof last - 1] = 0; }
    }
    if ( cf ) fclose (cf);
    int st = 0; waitpid (pid, &st, 0);
    if ( ! WIFEXITED (st) || WEXITSTATUS (st) || ! last[0] ) return -1;
    double mm = 0, tt = 0;
    if ( sscanf (last, "models=%lf wall=%*fs cyc/model=%*f thread-ns/model=%lf", &mm, &tt) != 2 ) return -1;
    *models_out = mm; *tns_out = tt;
    return 0;
}

// Replace this process with the same invocation pinned to `primes` (--plan-probe and any
// prior --primes stripped) -- the chosen full run proceeds from a clean setup.
void planprobe_exec (int argc, char **argv, const char *primes)
{
    char *cargv[256]; int cn = 0;
    for ( int i = 0 ; i < argc && cn < 250 ; i++ ) {
        if ( ! strcmp (argv[i], "--plan-probe") || ! strcmp (argv[i], "--primes") ) { i++; continue; }
        cargv[cn++] = argv[i];
    }
    cargv[cn++] = "--primes"; cargv[cn++] = (char *)primes; cargv[cn] = 0;
    execv ("/proc/self/exe", cargv);
    fprintf (stderr, "Error: --plan-probe re-exec failed\n"); exit (1);
}

int ui_qsort_cmp (const void *a, const void *b)
{
    if ( *((unsigned long *)a) < *((unsigned long*)b) ) return -1;
    if ( *((unsigned long *)a) > *((unsigned long*)b) ) return 1;
    return 0;
}

int dbl_qsort_cmp (const void *a, const void *b)
{
    if ( *((double *)a) < *((double*)b) ) return -1;
    if ( *((double *)a) > *((double*)b) ) return 1;
    return 0;
}
