\\ recover.gp -- PARI/GP helpers for recover.py (tested with PARI/GP 2.18.1).
\\
\\ A genus-3 hyperelliptic curve is a pair [P, Q] for the model y^2 + Q(x) y = P(x), deg P <= 8,
\\ deg Q <= 4; an elliptic curve is an ellinit.  L-polynomial data is a vector of [p, a1, a2] (full
\\ local factor of the surface A) or [p, a1] (trace only), with the local factor
\\ L_p(A, T) = 1 + a1 T + a2 T^2 + p a1 T^3 + p^2 T^4.  The curves sought have Jac(X) ~ A x E, so
\\ L_p(X, T) = L_p(A, T) (1 - a_p(E) T + p T^2) at every prime of good reduction.

lpread(fn) = apply(s -> eval(Str("[", s, "]")), readstr(fn));

\\ discriminant of the model y^2 + Q y = P:  2^-16 disc_8(4P + Q^2), with F = 4P + Q^2 viewed as an
\\ octic (if deg F = 7, disc_8(F) = lead(F)^2 disc_7(F)).  The model is smooth at p iff p does not
\\ divide it (for p = 2 as well).
g3disc(C) = my(F = 4*C[1] + C[2]^2); if (poldegree(F) == 8, poldisc(F), pollead(F)^2 * poldisc(F)) / 2^16;

\\ the elements of F_{2^k}, as combinations of the powers of a root of ffinit(2, k)
f2els(k) = my(g = ffgen(ffinit(2, k), 'w)); vector(2^k, i, my(b = binary(i - 1)); sum(j = 1, #b, b[j] * g^(#b - j)) + 0*g);

\\ #X(F_{2^k}) for the model y^2 + Q y = P: over each x, one y if Q(x) = 0 (squaring is bijective),
\\ else two or none as the trace of P(x)/Q(x)^2 is 0 or 1; at infinity, v^2 + h4 v = f8 in the
\\ coordinates (1/x, y/x^4) likewise.  (hyperellcharpoly does not handle genus 3 at p = 2.)
npts2(C, k) =
{
  my(els = f2els(k), P = C[1], Q = C[2], n = 0, o = els[2]^0);
  for (i = 1, #els,
    my(q = subst(Q, x, els[i]) * o, p = subst(P, x, els[i]) * o);
    n += if (q == 0, 1, if (trace(p / q^2) == 0, 2, 0)));
  n + if (polcoef(Q, 4) % 2 == 0, 1, if (trace(polcoef(P, 8) * o) == 0, 2, 0));
}

\\ L_p(X, T) of a model with good reduction at p.  For p = 2 it is determined by #X(F_2^k), k <= 3:
\\ S_k = 2^k + 1 - #X(F_2^k) are the power sums of the eigenvalues of Frobenius.
lpoly(C, p) =
{
  if (p > 2, return(polrecip(subst(hyperellcharpoly([C[1] * Mod(1, p), C[2] * Mod(1, p)]), x, T))));
  my(S = vector(3, k, 2^k + 1 - npts2(C, k)), e1 = S[1], e2 = (S[1]^2 - S[2]) / 2,
     e3 = (S[1]^3 - 3 * S[1] * S[2] + 2 * S[3]) / 6);
  1 - e1 * T + e2 * T^2 - e3 * T^3 + 2 * e2 * T^4 - 4 * e1 * T^5 + 8 * T^6;
}

\\ the coefficient of T in L_p(X, T), #X(F_p) - p - 1, for odd p where the model is smooth: over each
\\ x there are 1 + (F(x)/p) points, F = 4P + Q^2, and 1 + (lead(F)/p) or 1 at infinity as deg F = 8 or 7
lpoly1(C, p) =
{
  my(F = (4*C[1] + C[2]^2) * Mod(1, p), n = 0);
  for (t = 0, p - 1, n += 1 + kronecker(lift(subst(F, x, t)), p));
  n + if (poldegree(F) == 8, 1 + kronecker(lift(pollead(F)), p), 1) - p - 1;
}

\\ [#primes agreeing, #primes disagreeing, primes skipped (model bad there)]: at a prime p of the
\\ data where the model is smooth, L_p(X) must be L_p(A) (1 - a_p(E) T + p T^2) for a full factor,
\\ and its coefficient of T must be a1 - a_p(E) for a trace; E must have good reduction at p.
verify(C, L, E) =
{
  my(D = g3disc(C), NE = ellglobalred(E)[1], ok = 0, bad = 0, sk = List());
  for (i = 1, #L,
    my(v = L[i], p = v[1]);
    if (D % p == 0, listput(sk, p); next);
    if (NE % p == 0, bad++; next);
    if (#v == 3, ok += lpoly(C, p) == (1 + v[2]*T + v[3]*T^2 + p*v[2]*T^3 + p^2*T^4) * (1 - ellap(E, p)*T + p*T^2),
                 ok += if (p == 2, polcoef(lpoly(C, p), 1, T), lpoly1(C, p)) == v[2] - ellap(E, p));
    bad = i - ok - #sk);
  [ok, bad, Vec(sk)];
}

height(C) = vecmax(abs(concat(Vec(C[1]), Vec(C[2]))));

\\ y -> y + c with c = (Q - Q')/2, where Q' has the coefficients of Q reduced to {0,1}: the model
\\ y^2 + Q' y = P + Q c - c^2 of the same curve
hnorm(C) = my(Q = C[2], Qr = Pol(apply(c -> c % 2, Vec(Q))), c = (Q - Qr) / 2); [C[1] + Q * c - c^2, Qr];

\\ the images of y^2 + Q y = P under x -> -x, x -> 1/x and x -> -1/x (deg P <= 8, deg Q <= 4), with
\\ Q normalized by hnorm; these are isomorphisms over Q
images(C) =
{
  my(P = C[1], Q = C[2], Pr = x^8 * subst(P, x, 1/x), Qr = x^4 * subst(Q, x, 1/x));
  apply(hnorm, [C, [subst(P, x, -x), subst(Q, x, -x)], [Pr, Qr], [subst(Pr, x, -x), subst(Qr, x, -x)]]);
}

\\ coefficient vectors (f0,...,f8, h0,...,h4), the order key among models of equal height and |disc|
coeffs(C) = concat(vector(9, i, polcoef(C[1], i - 1)), vector(5, i, polcoef(C[2], i - 1)));

fmt(C) = Str(Vecrev(C[1]), "|", if (C[2] == 0, [], Vecrev(C[2])));

\\ Process the candidates of one g3match_hyp run: verify each, and print them in order of height,
\\ then |disc|, then coefficients, one line per candidate:
\\ CAND|i|f|h|height|disc|#agree|#disagree|skipped
process(lfile, Ev, cands) =
{
  my(L = lpread(lfile), E = ellinit(Ev), R);
  R = vecsort(vector(#cands, i, [height(cands[i]), abs(g3disc(cands[i])), coeffs(cands[i]), i]), [1, 2, 3]);
  for (j = 1, #R,
    my(i = R[j][4], C = cands[i], v = verify(C, L, E));
    print("CAND|", i, "|", fmt(C), "|", R[j][1], "|", R[j][2], "|", v[1], "|", v[2], "|", v[3]));
}

\\ is C one of the images of K under x -> -x, 1/x, -1/x (with Q normalized)?
sameq(C, K) = #select(M -> M == hnorm(C), images(K)) > 0;

\\ ---- plane quartics ----
\\ A plane quartic is a homogeneous polynomial F in x, y, z; g3match_spq reports the coefficients
\\ [c0,...,c14] of x^4, x^3y, x^3z, x^2y^2, x^2yz, x^2z^2, xy^3, xy^2z, xyz^2, xz^3, y^4, y^3z,
\\ y^2z^2, yz^3, z^4.

qmons = [x^4, x^3*y, x^3*z, x^2*y^2, x^2*y*z, x^2*z^2, x*y^3, x*y^2*z, x*y*z^2, x*z^3, y^4, y^3*z, y^2*z^2, y*z^3, z^4];
qform(c) = sum(i = 1, 15, c[i] * qmons[i]);
qcoeffs(F) = vector(15, i, my(m = qmons[i]); polcoef(polcoef(polcoef(F, poldegree(m, x), x), poldegree(m, y), y), poldegree(m, z), z));
qheight(F) = vecmax(abs(qcoeffs(F)));

\\ the elements of F_{p^k}, as combinations of the powers of a root of ffinit(p, k)
ffels(p, k) =
{
  my(g = ffgen(ffinit(p, k), 'w), o = g^0);
  vector(p^k, i, my(d = digits(i - 1 + p^k, p)); sum(j = 2, #d, d[j] * g^(#d - j)) * o);
}

\\ the number of distinct roots in F_q of a polynomial in y over F_q (q = p^k, k > 1)
nroots(P) = if (P == 0, error("nroots: zero polynomial"), my(f = factor(P)[, 1]); #select(t -> poldegree(t) == 1, f));

\\ #X(F_{p^k}): over each x the distinct roots y of F(x, y, 1), and on z = 0 the roots of F(x, 1, 0)
\\ and the point (1:0:0) if F(1,0,0) = 0
qnpts(F, p, k) =
{
  my(n = 0, Fz = subst(F, z, 1), F0 = subst(subst(F, z, 0), y, 1), Fx0 = subst(subst(subst(F, z, 0), y, 0), x, 1));
  if (k == 1,
    for (t = 0, p - 1, n += #polrootsmod(subst(Fz, x, t) * Mod(1, p), p));
    n += #polrootsmod(subst(F0, x, 'y) * Mod(1, p), p);
    return(n + (Fx0 % p == 0)));
  my(E = ffels(p, k), o = E[2]^0);
  for (i = 1, #E, n += nroots(subst(Fz, x, E[i]) * o));
  n + nroots(subst(F0, x, 'y) * o) + (Fx0 % p == 0);
}

\\ L_p(X, T) of a plane quartic smooth at p, from #X(F_p), #X(F_p^2), #X(F_p^3)
qlpoly(F, p) =
{
  my(S = vector(3, k, p^k + 1 - qnpts(F, p, k)), e1 = S[1], e2 = (S[1]^2 - S[2]) / 2,
     e3 = (S[1]^3 - 3 * S[1] * S[2] + 2 * S[3]) / 6);
  1 - e1 * T + e2 * T^2 - e3 * T^3 + p * e2 * T^4 - p^2 * e1 * T^5 + p^3 * T^6;
}

\\ a point of P^2(F_q) where G is nonzero, or 0 if there is none; o is 1 in F_q and G has coefficients
\\ in F_q.  Random points first, then all of P^2(F_q).
qpoint(G, o) =
{
  my(E, v);
  for (i = 1, 100, v = [random(o), random(o), random(o)];
    if (v != [0, 0, 0] && substvec(G, [x, y, z], v) != 0, return(v)));
  E = ffels(o.p, o.f);
  for (i = 1, #E, for (j = 1, #E, v = [o, E[i], E[j]]; if (substvec(G, [x, y, z], v) != 0, return(v))));
  for (j = 1, #E, v = [0, o, E[j]]; if (substvec(G, [x, y, z], v) != 0, return(v)));
  if (substvec(G, [x, y, z], [0, 0, o]) != 0, return([0, 0, o]));
  0;
}

\\ Is the plane quartic F smooth over F_p?  It is singular iff F and its three partial derivatives
\\ have a common zero over the algebraic closure.  After a change of coordinates over F_q taking a
\\ point where F is nonzero to (0:1:0), the zeros with z = 1 have x a root of the gcd of the
\\ resultants in y of F with each partial, and at each such root (in an extension) the four have a
\\ common root y iff their gcd is not constant; the zeros with z = 0 are those of F(x,1,0) and its
\\ partials, and (1:0:0).  Here q = p unless F vanishes on all of P^2(F_p), which a quartic nonzero
\\ mod p can do only for p <= 3; then q = p^2, since no nonzero form of degree at most q vanishes
\\ on all of P^2(F_q) (those that do are generated by x^q y - x y^q, x^q z - x z^q, y^q z - y z^q).
qsmooth(F, p) =
{
  my(o, v, G);
  for (k = 1, 2, o = ffgen(ffinit(p, k), 'w)^0; v = qpoint(F * o, o); if (v != 0, break));
  if (v == 0, return(0));   \\ F = 0 mod p
  my(c = setminus([1, 2, 3], [select(i -> v[i] != 0, [1 .. 3])[1]]), I = matid(3),
     M = matconcat([I[, c[1]], v~, I[, c[2]]]));
  G = substvec(F, [x, y, z], (M * [x, y, z]~)~) * o;   \\ G(0,1,0) = F(v) != 0
  my(D = [G, deriv(G, x), deriv(G, y), deriv(G, z)], A = apply(H -> subst(H, z, 1), D), R = 0);
  for (i = 2, 4, R = gcd(R, polresultant(A[1], A[i], y)));
  if (R == 0, return(0));
  if (poldegree(R) > 0,
    my(fa = factor(R)[, 1]);
    for (j = 1, #fa,
      my(e = ffextend(o, fa[j], 't), h = 0);
      for (i = 1, 4, h = gcd(h, subst(ffmap(e[2], A[i]), x, e[1])));
      if (h == 0 || poldegree(h, y) > 0, return(0))));
  my(B = apply(H -> subst(subst(H, z, 0), y, 1), D), h = 0);
  for (i = 1, 4, h = gcd(h, B[i]));
  if (h == 0 || poldegree(h) > 0, return(0));
  #select(H -> subst(subst(subst(H, z, 0), y, 0), x, 1) != 0, D) > 0;
}

\\ [#primes agreeing, #primes disagreeing, primes skipped (model bad there)] for a plane quartic:
\\ as verify, with point counts over F_p, F_p^2, F_p^3 for a full factor and over F_p for a trace
qverify(F, L, E) =
{
  my(NE = ellglobalred(E)[1], ok = 0, bad = 0, sk = List());
  for (i = 1, #L,
    my(v = L[i], p = v[1]);
    if (!qsmooth(F, p), listput(sk, p); next);
    if (NE % p == 0, bad++; next);
    if (#v == 3, ok += qlpoly(F, p) == (1 + v[2]*T + v[3]*T^2 + p*v[2]*T^3 + p^2*T^4) * (1 - ellap(E, p)*T + p*T^2),
                 ok += qnpts(F, p, 1) - p - 1 == v[2] - ellap(E, p));
    bad = i - ok - #sk);
  [ok, bad, Vec(sk)];
}

\\ the images of F under the 48 signed permutations of x, y, z, and their negatives
qimages(F) =
{
  my(R = List());
  forperm([1, 2, 3], s, forvec(e = vector(3, i, [0, 1]),
    my(v = [x, y, z], w = vector(3, i, (-1)^e[i] * v[s[i]]), G = substvec(F, [x, y, z], w));
    listput(R, G); listput(R, -G)));
  Vec(R);
}

\\ is the quartic C the image of K under a signed permutation of x, y, z (up to sign)?
qsameq(C, K) = #select(G -> G == C, qimages(K)) > 0;

\\ the canonical form of the quartic F: the lexicographically least coefficient vector of its images
qcanon(F) = vecsort(apply(qcoeffs, qimages(F)))[1];

\\ a matrix M in GL3(Z) with entries in [-B, B] such that F(M (x,y,z)^T) = +-G, or 0 if there is none.
\\ Such an M is an isomorphism over Q between the curves F = 0 and G = 0.  Its k-th column v must
\\ satisfy F(v) = +-G(e_k), which leaves few choices for each column.
qisom(F, G, B) =
{
  my(V = List(), g = [polcoef(polcoef(G, 4, x), 0, y), polcoef(polcoef(G, 4, y), 0, x), polcoef(G, 4, z)]);
  forvec(v = vector(3, i, [-B, B]), if (v != [0, 0, 0], listput(V, v)));
  my(Fv = apply(v -> substvec(F, [x, y, z], v), V));
  forstep (s = 1, -1, -2,
    my(C = vector(3, k, select(i -> Fv[i] == s * g[k], [1..#V])));
    foreach (C[1], i, foreach (C[2], j, foreach (C[3], l,
      my(M = matconcat([V[i]~, V[j]~, V[l]~]));
      if (abs(matdet(M)) == 1 && substvec(F, [x, y, z], (M * [x, y, z]~)~) == s * G, return(M))))));
  0;
}

\\ Process the candidates of one g3match_spq run, each [coefficients, |disc| as reported], in order of
\\ height, then |disc|, then canonical form, until one is verified; a candidate with the canonical form
\\ of an earlier one is passed over.  A candidate whose trace differs from that of A x E at one of the
\\ first ten primes of the data where it is smooth is also passed over (CAND|i|0); otherwise it is
\\ verified at every prime: CAND|i|canonical form|height|disc|#agree|#disagree|skipped
qprocess(lfile, Ev, cands) =
{
  my(L = lpread(lfile), E = ellinit(Ev), NE = ellglobalred(E)[1], R);
  R = vector(#cands, i, my(F = qform(cands[i][1])); [qheight(F), cands[i][2], qcanon(F), i]);
  R = vecsort(R, [1, 2, 3]);
  R = vector(#R, j, if (j > 1 && R[j][3] == R[j - 1][3], 0, R[j]));
  R = select(r -> r != 0, R);
  for (j = 1, #R,
    my(i = R[j][4], F = qform(R[j][3]), n = 0, ok = 1, v);
    for (t = 1, #L,
      my(p = L[t][1]);
      if (n == 10 || !ok, break);
      if (!qsmooth(F, p), next);
      n++; ok = NE % p && qnpts(F, p, 1) - p - 1 == L[t][2] - ellap(E, p));
    if (!ok, print("CAND|", i, "|0"); next);
    v = qverify(F, L, E);
    print("CAND|", i, "|", R[j][3], "|", R[j][1], "|", R[j][2], "|", v[1], "|", v[2], "|", v[3]);
    if (v[2] == 0, break));
}
