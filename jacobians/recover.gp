\\ recover.gp -- PARI/GP helpers for recover.py (tested with PARI/GP 2.18.1).
\\
\\ Curves are pairs [P, Q] for the model y^2 + Q(x) y = P(x).  L-polynomial data is
\\ a vector of [p, a1, a2] (full local factor) or [p, a1] (trace only), with the local
\\ factor L_p(T) = 1 + a1 T + a2 T^2 + p a1 T^3 + p^2 T^4.

lpread(fn) = apply(s -> eval(Str("[", s, "]")), readstr(fn));

\\ discriminant of the model y^2 + Q y = P:  2^-12 disc_6(4P + Q^2)
g2disc(C) = my(F = 4*C[1] + C[2]^2); if (poldegree(F) == 6, poldisc(F), pollead(F)^2 * poldisc(F)) / 2^12;

\\ [a1, a2] of the reduction mod p (the model must have good reduction at p)
lfac(C, p) = my(cp = hyperellcharpoly([C[1] * Mod(1, p), C[2] * Mod(1, p)])); [polcoef(cp, 3), polcoef(cp, 2)];

\\ The squarefree d such that C realizes the target twisted by d (a1 -> kronecker(d,p) a1 at good p),
\\ or 0 if there is none.  d is supported on -1 and the primes dividing 2 * N * disc(C).
findtwist(C, L, N) =
{
  my(D = g2disc(C), S = List(), ps);
  for (i = 1, #L,
    my(v = L[i], p = v[1], lf);
    if (D % p == 0, next);
    lf = lfac(C, p);
    if (#v == 3 && lf[2] != v[3], return(0));
    if (v[2] == 0, if (lf[1] != 0, return(0)); next);
    if (lf[1] == v[2], listput(S, [p, 1]), if (lf[1] == -v[2], listput(S, [p, -1]), return(0))));
  ps = concat([-1], factor(2 * N * abs(D))[, 1]~);
  forsubset(#ps, s,
    my(d = prod(j = 1, #s, ps[s[j]]), ok = 1);
    for (i = 1, #S, if (kronecker(coredisc(d), S[i][1]) != S[i][2], ok = 0; break));
    if (ok, return(d)));
  0;
}

height(C) = vecmax(abs(Vec(C[1])));

\\ the images of y^2 + Q y = P under x -> -x, x -> 1/x and x -> -1/x, which are isomorphisms over Q
images(C) =
{
  my(P = C[1], Q = C[2], Pr = x^6 * subst(P, x, 1/x), Qr = x^3 * subst(Q, x, 1/x));
  [C, [subst(P, x, -x), subst(Q, x, -x)], [Pr, Qr], [subst(Pr, x, -x), subst(Qr, x, -x)]];
}

\\ g2match's canonical form of y^2 + Q y = P, with Q in {0,1}[x] (f_is_canonical in g2eulermatch.c):
\\ Q is made one of g2match's ten standard h (by x -> 1/x if necessary), and then among the images
\\ under the substitutions that fix Q the one g2match reports is taken: for Q = 0 the
\\ lexicographically least (f0,...,f6) under x -> -x, 1/x, -1/x; for Q even or odd (x -> -x, or
\\ (x,y) -> (-x,-y), which negate f1, f3, f5) the one whose first nonzero among f3, f1, f5 is
\\ positive; and for Q fixed by x -> 1/x (which reverses f) the one with (f2,f1,f0) <= (f4,f5,f6).
hstd = [0, 1, x^2, x^2 + 1, x + 1, x^2 + x, x^2 + x + 1, x^3 + 1, x^3 + x + 1, x^3 + x^2 + x + 1];
canon(C) =
{
  my(P, Q, f);
  if (!#select(h -> h == C[2], hstd), C = images(C)[3]);
  P = C[1]; Q = C[2]; f = vector(7, i, polcoef(P, i - 1));
  if (Q == 0, return([vecsort(images(C), M -> vector(7, i, polcoef(M[1], i - 1)))[1][1], 0]));
  if (subst(Q, x, -x) == Q || subst(Q, x, -x) == -Q,
    my(s = if (f[4], f[4], if (f[2], f[2], if (f[6], f[6], 1))));
    return(if (s > 0, C, [subst(P, x, -x), Q])));
  if (x^3 * subst(Q, x, 1/x) == Q && lex([f[3], f[2], f[1]], [f[5], f[6], f[7]]) > 0, return(images(C)[3]));
  C;
}

\\ the order key of a canonical model: (f0,...,f6), then the index k of h = hs[k] in g2match
coeffs(C) = concat(vector(7, i, polcoef(C[1], i - 1)), [select(h -> h == C[2], hstd, 1)[1] - 1]);

\\ The twist by a squarefree d = 1 (mod 4) of y^2 + Q y = P, in canonical form: the twist is
\\ y^2 + Q y = d P + (d - 1)/4 Q^2, since (2y + Q)^2 = d (4P + Q^2).  This map commutes with the
\\ substitutions x -> (ax + b)/(cx + e) in GL2(Z) and y -> y + t, so it takes the models of a curve
\\ one-to-one to the models of its twist with 4P + Q^2 = 0 (mod d), and a model of height H of the
\\ twist comes from a model of height at most (H + |d - 1|)/|d| (the coefficients of Q^2 are at
\\ most 4).  Other d are not needed for these data.
untwist(C, d) =
{
  if (d % 4 != 1, error("untwist: d = ", d, " is not 1 mod 4"));
  canon([d * C[1] + (d - 1) / 4 * C[2]^2, C[2]]);
}

\\ [#primes agreeing, #primes disagreeing, primes skipped (model bad there), odd conductor == odd part of N]
verify(C, L, N) =
{
  my(D = g2disc(C), ok = 0, bad = 0, sk = List(), Nc = genus2red(C)[1]);
  for (i = 1, #L,
    my(v = L[i], p = v[1], lf);
    if (D % p == 0, listput(sk, p); next);
    lf = lfac(C, p);
    if (lf[1] == v[2] && (#v < 3 || lf[2] == v[3]), ok++, bad++));
  [ok, bad, Vec(sk), Nc >> valuation(Nc, 2) == N >> valuation(N, 2)];
}

\\ same Igusa invariants up to weighting, i.e. isomorphic over Qbar
igeq(C1, C2) =
{
  my(a = genus2igusa(C1), b = genus2igusa(C2), w = [1, 2, 3, 4, 5]);
  for (i = 1, 5, if ((a[i] == 0) != (b[i] == 0), return(0)));
  for (i = 1, 5, for (j = i + 1, 5, if (a[i]^w[j] * b[j]^w[i] != a[j]^w[i] * b[i]^w[j], return(0))));
  1;
}

\\ Is C isomorphic over Q to K, given that C has the local factors in L and conductor N away
\\ from 2?  Assumes (as for curves whose Jacobian has no extra endomorphisms) that the only
\\ automorphisms of C over Qbar are the identity and the hyperelliptic involution.  Then equal
\\ Igusa invariants mean C is the quadratic twist of K by some squarefree d.  If K also has the
\\ local factors in L and conductor N away from 2, an odd prime dividing d divides N, and d = 1
\\ unless kronecker(d, p) = 1 at every prime p in L, good for C and K, with a1 != 0.
isoq(C, K, L, N) =
{
  my(v = verify(K, L, N), DC = g2disc(C), DK = g2disc(K), ps);
  if (!igeq(C, K) || v[2] != 0 || !v[4], return(0));
  ps = concat([-1], factor(2 * N)[, 1]~);
  forsubset(#ps, s,
    my(d = prod(j = 1, #s, ps[s[j]]), D = coredisc(d), ok = 0);
    if (d == 1, next);
    for (i = 1, #L,
      my(p = L[i][1]);
      if (L[i][2] != 0 && DC % p && DK % p && D % p && kronecker(D, p) == -1, ok = 1; break));
    if (!ok, return(0)));
  1;
}

fmt(C) = Str(Vecrev(C[1]), "|", if (C[2] == 0, [], Vecrev(C[2])));

\\ Process the candidates found by one g2match run.  The twist d of each candidate is determined
\\ from the primes below 200; the resulting exact curves, in canonical form (which g2match's own
\\ candidates already are), are then fully verified in order of height, then |disc|, then
\\ (f0,...,f6), then the index of h in g2match's list (then the twist, to order equal models found
\\ more than once), until one passes.  The choice is thus the lexicographically first of the
\\ canonical models of least height and then least discriminant, independent of the order of the
\\ candidates.  Prints one line per candidate examined:
\\ CAND|i|0                                         (not a quadratic twist of the target), or
\\ CAND|i|d|f|h|height|disc|#agree|#disagree|skipped|oddcond_ok
process(lfile, N, cands) =
{
  my(L = lpread(lfile), Ls = select(v -> v[1] < 200, L), R = List());
  for (i = 1, #cands,
    my(C = cands[i], d = findtwist(C, Ls, N), E);
    if (d == 0, print("CAND|", i, "|0"); next);
    E = if (d == 1, canon(C), untwist(C, d));
    listput(R, [height(E), abs(g2disc(E)), coeffs(E), abs(d) != 1, abs(d), d, i, E]));
  R = vecsort(Vec(R), [1, 2, 3, 4, 5, 6]);
  for (j = 1, #R,
    my(E = R[j][8], v = verify(E, L, N));
    print("CAND|", R[j][7], "|", R[j][6], "|", fmt(E), "|", R[j][1], "|", R[j][2], "|", v[1], "|", v[2], "|", v[3], "|", v[4]);
    if (v[2] == 0 && v[4], break));
}
