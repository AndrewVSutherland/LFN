// find_covers.m: computes the maps of pryms/covers.m with the endomorphisms package of Costa, Mascot,
// Sijsling and Voight, which is part of CHIMP (https://github.com/edgarcosta/CHIMP).  From the top
// directory:
//     magma -b chimp:=<path>/CHIMP.spec pryms/find_covers.m < /dev/null
// (optional: out:=<output file>, default pryms/covers.m; only:=N_k to do one label).  It has to be run from
// the top directory, since Magma's load takes a path relative to the current directory.
// The result is only a candidate: pryms/verify_covers.m checks it without using the package.
//
// For each label, with X and the isogeny class of E read from data/all_surfaces_1500.gp:
//  1. For each curve E0 of the isogeny class, MorphismOfSmallDegree computes, from the period matrices
//     of X and E0 (numerically, to 300 digits), the tangent representation of a morphism Jac(X) -> E0 of
//     least degree; the curve E0 with the least degree d is used (the first in Cremona's order on ties).
//  2. Correspondence turns it into an explicit map psi: X -> E0, psi(P) = pi(P - P0) + Q0, by Cantor's
//     algorithm on Puiseux expansions at a base point P0 of X that is not a Weierstrass point, and a
//     point Q0 of E0 (of order > 2 in cases (a) and (b), and O in case (c)).  The map is defined over the
//     field of definition of P0, and three cases occur:
//     (a) X has such a rational point P0 (11 curves); then psi is defined over Q.  The package works in the
//         chart z = 1, so for a point with z = 0 the coordinates are permuted first, and back afterwards.
//     (b) The rational points that a search to height 1000 finds on X are Weierstrass points (969_1,
//         three of them); the package chooses P0 over a number field K, and phi = psi - psi(W0), for a
//         rational point W0 of X, is P -> pi(P - W0), which is defined over Q.
//     (c) A search to height 1000 finds no rational point on X (1274_1, whose quartic has no point over
//         Q_3 or Q_7).  Then no translate of psi is defined over Q: over Q, X maps to a curve C of genus 1
//         with Jacobian E0, here a 2-covering of E0 without rational points, and the script finds a model
//         v^2 = g(u) of C and the map phi = (u, v): X -> C; see GenusOneBase below.
//  3. In cases (a) and (b), among the translates phi + R, R in a finite set of rational points of E0 that
//     does not depend on the generators Magma picks (with phi normalized by phi(P0) = O in case (a), and
//     phi(W0) = O in case (b)), the one with the shortest printed form is written to covers.m; ties go to
//     the first in the order of the translates.  In case (c) the shortest of the forms returned by
//     GenusOneBase is written, with the quartic g as a last component of the entry.
//  4. The twist: the squarefree s, a product of -1, 2 and the primes of bad reduction of the model of X,
//     of E0 and of the L-function, such that the Prym variety has the local factors L_p(A, chi_s(p) T), is
//     determined from the good primes p <= 100.  It must be the twist t of the description up to a square
//     factor (for 1274_1, s = t = 33); t is written.
// The map is written as u, v in the affine coordinates of X: x/z, y/z for a quartic, and x, y for
// y^2 + h(x)y = f(x); then phi(P) = (u(P), v(P)) on the Weierstrass model of E0, or on v^2 = g(u) in
// case (c).

SetQuitOnError(true);
if not assigned chimp then error "pass chimp:=<path to CHIMP.spec>"; end if;
root := ".";
if not assigned out then out := "pryms/covers.m"; end if;
AttachSpec(chimp);
SetColumns(0); SetVerbose("EndoFind", 0); SetVerbose("EndoCheck", 0);
load "pryms/surfaces.m";

F := RationalsExtra(300);
Rq<x, y> := PolynomialRing(Rationals(), 2);
Kq := FieldOfFractions(Rq);

// the printed form (num)/(den) with integer coefficients of content 1 and a positive leading
// coefficient in the denominator
function Pretty(g)
  n := Numerator(g); d := Denominator(g);
  L := LCM([Denominator(c) : c in Coefficients(n) cat Coefficients(d)]);
  n := Rq ! (L*n); d := Rq ! (L*d);
  c := GCD([Integers() ! a : a in Coefficients(n) cat Coefficients(d)]);
  if LeadingCoefficient(d) lt 0 then c := -c; end if;
  n := n div c; d := d div c;
  return d eq 1 select Sprint(n) else "(" cat Sprint(n) cat ")/(" cat Sprint(d) cat ")";
end function;

// an element sum_i a_i(X) Y^i of the function field FF = k(X)[Y]/(...) of X, with coefficients in Q, as
// an element of Kq
function ToKq(r)
  out := Kq ! 0;
  for i -> a in Eltseq(r) do
    n := Numerator(a); d := Denominator(a);
    nq := Polynomial(Rationals(), [Rationals() ! c : c in Coefficients(n)]);
    dq := Polynomial(Rationals(), [Rationals() ! c : c in Coefficients(d)]);
    out +:= Evaluate(nq, Kq ! x) / Evaluate(dq, Kq ! x) * (Kq ! y)^(i - 1);
  end for;
  return out;
end function;

// whether every coefficient of r in FF lies in Q, after making each denominator monic
function IsRationalElt(r)
  for a in Eltseq(r) do
    n := Numerator(a); d := Denominator(a); lc := LeadingCoefficient(d);
    if not forall{c : c in Coefficients(n/lc) cat Coefficients(d/lc) | c in Rationals()} then
      return false;
    end if;
  end for;
  return true;
end function;

// the function field of the affine curve fxy(x, Y) = 0 over the field k, monic in Y
function AffineFunctionField(fxy, k)
  kx<X1> := FunctionField(k); kY<Y1> := PolynomialRing(kx);
  g := Evaluate(ChangeRing(fxy, k), [kY ! X1, Y1]);
  return FunctionField(g / LeadingCoefficient(g));
end function;

// the curves of the isogeny class Es ("11a" or "[a1,a2,a3,a4,a6]"), in Cremona's order when labelled
function IsogenyClass(Es)
  if Es[1] eq "[" then
    E0 := EllipticCurve([StringToInteger(s) : s in Split(Es[2..#Es-1], ",")]);
    return [MinimalModel(E0)] cat [MinimalModel(c) : c in IsogenousCurves(E0) | not IsIsomorphic(c, E0)];
  end if;
  D := CremonaDatabase();
  N := StringToInteger(&cat[c : c in Eltseq(Es) | c in "0123456789"]);
  ci := StringToCode(Es[#Es]) - StringToCode("a") + 1;
  return [EllipticCurve(D, N, ci, j) : j in [1..NumberOfCurves(D, N, ci)]];
end function;

// a total order on rational points: by naive height, then by coordinates
function ComparePoints(P, Q)
  hP := Max([Height(c) : c in Eltseq(P)]); hQ := Max([Height(c) : c in Eltseq(Q)]);
  if hP ne hQ then return hP lt hQ select -1 else 1; end if;
  for i in [1..#Eltseq(P)] do
    if P[i] ne Q[i] then return P[i] lt Q[i] select -1 else 1; end if;
  end for;
  return 0;
end function;

// the rational points of E0 of order > 2 in the subgroup generated by the torsion and k*G, |k| <= 6,
// for the generators G of infinite order: a set that does not depend on the choice of generators
// (E0 has rank at most 1 here), in the order of ComparePoints
function SmallPoints(E0)
  T, mT := TorsionSubgroup(E0);
  G, mG := MordellWeilGroup(E0);
  assert #[i : i in [1..Ngens(G)] | Order(G.i) eq 0] le 1;
  pts := [E0 | mT(t) : t in T];
  pts cat:= [E0 | mG(k*G.i) + mT(t) : i in [1..Ngens(G)], k in [-6..6], t in T | Order(G.i) eq 0 and k ne 0];
  pts := [P : P in pts | P[3] ne 0 and Order(P) ne 2];
  Sort(~pts, ComparePoints);
  return pts;
end function;

// (c): X has no rational point.  The base point is P0 = (n : r : 1), on the first of the lines x = n z,
// n = 0, 1, -1, 2, -2, ..., whose four points on X are conjugate with the other three conjugate over the field
// K = Q(r) of the first; psi(P) = pi(P - P0) is defined over K, with psi(P0) = O.  Over Q, X maps to the curve
// C = pi_*(Pic^1 X) of genus 1, a principal homogeneous space of E0 (so E0 is its Jacobian), by a map phi
// which becomes psi over K, where C has the point phi(P0).  No translate psi + T need be defined over Q:
// that happens exactly when C has a rational point.  The function finds C and phi when C is a 2-covering
// of E0, as follows.
//  1. A map 2 psi + T' is defined over Q exactly when T' lies in E0(K) and s(T') - T' = 2 psi(s P0) for
//     every embedding s of K.  Summing over the four embeddings gives 4T' = Tr(T') - 2W, with Tr(T') in
//     E0(Q) and W the sum in E0(K) of psi over the four points of the line.  T' matters only
//     up to E0(Q), so Tr(T') only up to 4 E0(Q); the function tries Tr(T') = O alone, and takes the solutions
//     T' of 4T' = -2W in E0(K) for which 2 psi + T' is defined over Q, in the order of their coordinates (an
//     error if there is none; two of them differ by a rational point of order dividing 4).  Such a map is
//     the composite of phi with a 2-covering C -> E0.
//  2. Its fibre over O is a rational divisor of degree 4 on C, which over K is the divisor Delta of the points
//     Q of E0 with 2Q = -T'.  So the space psi^* L(Delta) in K(X), of dimension 4, has a basis in Q(X):
//     the traces to Q(X) of the products of a basis by the powers of the generator of K span such a space
//     (an error if their span has another dimension).  A reduced basis z1, ..., z4 of the functions in it
//     with integral coefficients (over a common denominator in Q[x]) embeds C in P^3 as the intersection of
//     two quadrics.
//  3. A singular quadric of the pencil, defined over Q, is a cone over a conic; if the conic has a rational
//     point, a parameter u of the conic is a function of degree 2 on C, and the other quadric gives v with
//     v^2 = g(u), g of degree 4, which is minimised and reduced.  Then phi = (u, v): X -> C: v^2 = g(u).
// The function returns, for each T' and each such quadric (in the order of its parameter in the pencil),
// the triples <g, u, v> obtained from one another by u -> -u, 1/u, -1/u and by the automorphisms of C of the
// form u -> (a u + b)/(c u - a) (the translations by the rational points of order 2 of E0), u and v in FFq.
function GenusOneBase(X, fxy, E0, Y, mor, FFq)
  // the line
  PQ<tq> := PolynomialRing(Rationals());
  found := false;
  for n in [0, 1, -1, 2, -2, 3, -3] do
    gn := Evaluate(fxy, [PQ ! n, tq]);
    if Degree(gn) ne 4 or not IsIrreducible(gn) then continue; end if;
    Kn := NumberField(gn);
    if IsIrreducible((PolynomialRing(Kn) ! gn) div (PolynomialRing(Kn).1 - Kn.1)) then
      n0 := n; found := true; break;
    end if;
  end for;
  error if not found,
        "no line x = n z with four conjugate points, three of them conjugate over the field of the fourth";
  // psi over K; the package needs an equation order, so K is given by the monic integral polynomial of lc*r
  S<t> := PolynomialRing(F);
  g0 := Evaluate(ChangeRing(fxy, F), [S ! n0, t]);
  lc := LeadingCoefficient(g0);
  L, rt, hFL := NumberFieldExtra(Evaluate(g0, t/lc) * lc^3);
  r := rt/lc;
  X`base_point := [* ChangeRingCurve(X, hFL) ! [n0, r, 1], hFL *];
  test, fs := Correspondence(X, Y, mor);
  assert test;
  K := BaseRing(Parent(Numerator(fs[1])));
  r := K ! r;
  FF := AffineFunctionField(fxy, K);
  xF := FF ! BaseField(FF).1; yF := FF.1;
  ev := func<g | Evaluate(Numerator(g), [xF, yF]) / Evaluate(Denominator(g), [xF, yF])>;
  E0q := EllipticCurve(aInvariants(E0));
  EK := BaseChange(E0q, K); EF := BaseChange(E0q, FF);
  u := ev(fs[1]); v := ev(fs[2]);
  psi := EF ! [u, v, 1];
  evK := func<g, pt | Evaluate(Numerator(g), pt) / Evaluate(Denominator(g), pt)>;
  // psi(P0) = O
  assert Evaluate(Denominator(fs[1]), [K ! n0, r]) eq 0 and Evaluate(Numerator(fs[1]), [K ! n0, r]) ne 0;
  // 1. W: the images R_2, R_3, R_4 of the other three points of the line, conjugate over K, are the zeros
  // other than R_1 of the function a + b x + c y + d x^2 on E0 vanishing at them, and W = R_2 + R_3 + R_4 = -R_1
  PK<s> := PolynomialRing(K);
  cub := Evaluate(ChangeRing(fxy, K), [PK ! n0, s]) div (s - r);
  assert IsIrreducible(cub);
  M := ext<K | cub>; rho := M.1;
  xR := evK(fs[1], [M ! n0, rho]); yR := evK(fs[2], [M ! n0, rho]);
  Ker := Kernel(Matrix(K, [Eltseq(M ! 1), Eltseq(xR), Eltseq(yR), Eltseq(xR^2)]));
  assert Dimension(Ker) eq 1;
  a, b, c, d := Explode(Eltseq(Ker.1));
  assert c ne 0 and d ne 0;
  a1, a2, a3, a4, a6 := Explode(ChangeUniverse(aInvariants(E0q), K));
  PX<X1> := PolynomialRing(K);
  Ysub := -(a + b*X1 + d*X1^2)/c;
  quart := Ysub^2 + a1*X1*Ysub + a3*Ysub - (X1^3 + a2*X1^2 + a4*X1 + a6);
  assert Degree(quart) eq 4;
  x1 := -Coefficient(quart, 3)/Coefficient(quart, 4) - Trace(xR);
  W := -(EK ! [x1, Evaluate(Ysub, x1), 1]);
  psi2 := 2*psi;
  Ts := [];
  for Tc in DivisionPoints(-2*W, 4) do
    phi := psi2 + EF ! Eltseq(Tc);
    if IsRationalElt(phi[1]/phi[3]) and IsRationalElt(phi[2]/phi[3]) then Append(~Ts, Tc); end if;
  end for;
  error if #Ts eq 0,
        "no T' with 4T' = -2W makes 2 psi + T' rational: C is not a 2-covering of E0, or Tr(T') is not in 4 E0(Q)";
  key := func<Tc | &cat[Eltseq(K ! cc) : cc in Eltseq(Tc)]>;
  Sort(~Ts, func<A, B | key(A) lt key(B) select -1 else key(A) eq key(B) select 0 else 1>);
  PZ<T> := PolynomialRing(Rationals());
  cands := [* *];
  for Tp in Ts do
    assert Tp[3] ne 0;
    nq := 0; nc := 0;
    // 2. Delta and L(Delta) on E0 over K, pulled back by psi
    Kx<xe> := FunctionField(K); Ky<Yv> := PolynomialRing(Kx);
    FE<ye> := FunctionField(Yv^2 + (a1*xe + a3)*Yv - (xe^3 + a2*xe^2 + a4*xe + a6));
    D2 := 2*(BaseChange(E0q, FE) ! [FE ! xe, ye, 1]);
    mT := -Tp;
    Delta := GCD(Numerator(Divisor(D2[1]/D2[3] - mT[1])), Numerator(Divisor(D2[2]/D2[3] - mT[2])));
    assert Degree(Delta) eq 4;
    V, mV := RiemannRochSpace(Delta);
    assert Dimension(V) eq 4;
    pb := [FF | ];
    for bb in Basis(V) do
      Append(~pb, &+[Evaluate(Numerator(cc), u) / Evaluate(Denominator(cc), u) * v^(i - 1)
                     : i -> cc in Eltseq(mV(bb))]);
    end for;
    // the common denominator dd in x of the pullbacks, and their numerators in K[x][y]
    dd := LCM([PK | Denominator(cc) : cc in Eltseq(h), h in pb]);
    dd := dd / LeadingCoefficient(dd);
    assert forall{cc : cc in Coefficients(dd) | cc in Rationals()};
    Ns := [[PK | (PK ! Numerator(cc)) * (dd div (PK ! Denominator(cc))) / LeadingCoefficient(Denominator(cc))
                 : cc in Eltseq(h)] : h in pb];
    assert forall{i : i in [1..4] |
                  &+[Evaluate(Ns[i][j], xF) * yF^(j - 1) : j in [1..4]] / Evaluate(dd, xF) eq pb[i]};
    maxdeg := Max([Degree(q) : q in row, row in Ns]);
    Mt := Matrix(Rationals(), [[Trace(K.1^k * Coefficient(Ns[i][j], e)) : e in [0..maxdeg], j in [1..4]]
                               : k in [0..3], i in [1..4]]);
    error if Rank(Mt) ne 4, "the traces of psi^* L(Delta) span a space of dimension", Rank(Mt);
    Bm := Matrix(Basis(RowSpace(Mt)));
    Bi := LLL(Saturation(ChangeRing(LCM([Denominator(cc) : cc in Eltseq(Bm)]) * Bm, Integers())));
    xq := FFq ! BaseField(FFq).1; yq := FFq.1;
    zs := [&+[Bi[i][(j - 1)*(maxdeg + 1) + e + 1] * xq^e * yq^(j - 1) : e in [0..maxdeg], j in [1..4]] : i in [1..4]];
    // the two quadrics through the image of C in P^3
    P4 := PolynomialRing(Rationals(), 4);
    mons := MonomialsOfDegree(P4, 2);
    prods := [Evaluate(m, zs) : m in mons];
    assert forall{cc : cc in Eltseq(p), p in prods | Denominator(cc) eq 1};
    D := Max([Degree(Numerator(cc)) : cc in Eltseq(p), p in prods]);
    Kr := Kernel(Matrix(Rationals(), [&cat[[Coefficient(Numerator(cc), e) : e in [0..D]] : cc in Eltseq(p)]
                                      : p in prods]));
    assert Dimension(Kr) eq 2;
    Kb := LLL(Saturation(ChangeRing(Matrix([Eltseq(bb * LCM([Denominator(cc) : cc in Eltseq(bb)]))
                                            : bb in Basis(Kr)]), Integers())));
    A1 := SymmetricMatrix(&+[Kb[1][i] * mons[i] : i in [1..10]]);
    A2 := SymmetricMatrix(&+[Kb[2][i] * mons[i] : i in [1..10]]);
    // 3. the singular quadrics l A1 + A2 of the pencil over Q (and A1, if it is singular)
    PL<lam> := PolynomialRing(Rationals());
    pencil := [<l, 1> : l in Sort([rt[1] : rt in Roots(Determinant(lam * ChangeRing(A1, PL) + ChangeRing(A2, PL)))])];
    if Determinant(A1) eq 0 then Append(~pencil, <1, 0>); end if;
    for lm in pencil do
      Sq := lm[1]*A1 + lm[2]*A2;
      Sq := Sq * LCM([Denominator(cc) : cc in Eltseq(Sq)]);
      if Rank(Sq) ne 3 then continue; end if;
      nq +:= 1;
      Aq := lm[2] ne 0 select A1 else A2;     // another quadric of the pencil
      Bs := ExtendBasis([Basis(Kernel(Sq))[1]], VectorSpace(Rationals(), 4));
      B := Matrix([Bs[2], Bs[3], Bs[4], Bs[1]]);     // new coordinates: the vertex of the cone is (0 : 0 : 0 : 1)
      Con := Conic(Submatrix(B * Sq * Transpose(B), 1, 1, 3, 3));
      if not HasRationalPoint(Con) then continue; end if;
      nc +:= 1;
      par := Parametrization(Con);
      ps := DefiningPolynomials(par);
      Ap := B * Aq * Transpose(B);
      alpha := Ap[4, 4];
      assert alpha ne 0;
      Lf := 2 * &+[Ap[i, 4] * ps[i] : i in [1..3]];
      G := Lf^2 - 4*alpha*(&+[Ap[i, j] * ps[i] * ps[j] : i, j in [1..3]]);
      Binv := B^-1;
      zp := [&+[zs[i] * Binv[i, j] : i in [1..4]] : j in [1..4]];
      ok := false;
      for iv in AllInverseDefiningPolynomials(par) do
        den := Evaluate(iv[2], zp[1..3]);
        if den ne 0 then uu := Evaluate(iv[1], zp[1..3]) / den; ok := true; break; end if;
      end for;
      assert ok;
      pu := [Evaluate(p, [uu, 1]) : p in ps];
      i0 := [i : i in [1..3] | pu[i] ne 0][1];
      vv := 2*alpha*zp[4]*pu[i0]/zp[i0] + Evaluate(Lf, [uu, 1]);
      g1 := Evaluate(G, [T, 1]);
      den := LCM([Denominator(cc) : cc in Coefficients(g1)]);
      g1 := den^2 * g1; vv := den * vv;
      assert Degree(g1) eq 4 and vv^2 eq Evaluate(g1, uu);
      // minimise and reduce: g1((a T + b)/(c T + d)) (c T + d)^4 = k^2 gr
      gm, M1 := QuarticMinimise(g1);
      gr, M2 := QuarticReduce(gm);
      gr := PZ ! gr;
      ok := false;
      for MM in [M1*M2, M2*M1, Transpose(M1*M2), Transpose(M2*M1), Transpose(M1)*Transpose(M2),
                 Transpose(M2)*Transpose(M1)] do
        ma, mb, mc, md := Explode(Eltseq(MM));
        q := (mc*T + md)^4 * Evaluate(FieldOfFractions(PZ) ! g1, (ma*T + mb)/(mc*T + md)) / gr;
        if Degree(Numerator(q)) eq 0 and Degree(Denominator(q)) eq 0 and IsSquare(Rationals() ! q) then
          ok, k := IsSquare(Rationals() ! q); break;
        end if;
      end for;
      assert ok;
      un := (md*uu - mb)/(-mc*uu + ma);
      vn := vv * (mc*un + md)^2 / k;
      assert vn^2 eq Evaluate(gr, un);
      // the automorphisms u -> (a u + b)/(c u - a) of C: g((a u + b)/(c u - a)) (c u - a)^4 = l g(u), l a square
      P3<qa, qb, qc, ql> := PolynomialRing(Rationals(), 4);
      PT<TT> := PolynomialRing(P3);
      lhs := &+[Coefficient(gr, i) * (qa*TT + qb)^i * (qc*TT - qa)^(4 - i) : i in [0..4]];
      eqs := [Coefficient(lhs, i) - ql * Coefficient(gr, i) : i in [0..4]];
      vars := [* <gr, un, vn> *];
      for sl in Sort([[tp[i] : i in [1..4]] : tp in Variety(ideal<P3 | eqs cat [qc - 1]>) cat
                                                    Variety(ideal<P3 | eqs cat [qc, qa - 1]>)]) do
        isq, kk := IsSquare(sl[4]);
        if sl[4] ne 0 and isq then
          Append(~vars, <gr, (sl[1]*un + sl[2])/(sl[3]*un - sl[1]), kk * vn / (sl[3]*un - sl[1])^2>);
        end if;
      end for;
      for w in vars do
        grev := PZ ! Reverse(Eltseq(w[1]));
        for w1 in [* w, <Evaluate(w[1], -T), -w[2], w[3]>, <grev, 1/w[2], w[3]/w[2]^2>,
                     <Evaluate(grev, -T), -1/w[2], w[3]/w[2]^2> *] do
          assert w1[3]^2 eq Evaluate(w1[1], w1[2]);
          Append(~cands, w1);
        end for;
      end for;
    end for;
    printf "  T' number %o of %o: %o singular quadrics of rank 3 over Q, %o over a conic with a rational point\n",
           Index(Ts, Tp), #Ts, nq, nc;
  end for;
  error if #cands eq 0, "no singular quadric of the pencil over Q is a cone over a conic with a rational point";
  return cands, n0;
end function;

lines := [];
for label in PRYM_LABELS do
  if assigned only and label ne only then continue; end if;
  t0 := Cputime();
  Xs, Es, tdesc := PrymDescription(root, label);
  hyp := not ("z" in Xs);
  if hyp then
    P<x1> := PolynomialRing(F);
    fh := (eval ("func<x | " cat Xs cat ">"))(x1);
    f := fh[1]; h := fh[2];
    X := HyperellipticCurve(f, h);
    Xq := HyperellipticCurve(ChangeRing(f, Rationals()), ChangeRing(h, Rationals()));
    Xsm, msm := SimplifiedModel(Xq);
    pts := [Inverse(msm)(Q) : Q in Points(Xsm : Bound := 1000)];
    fxy := Rq.2^2 + Evaluate(ChangeRing(h, Rationals()), Rq.1)*Rq.2 - Evaluate(ChangeRing(f, Rationals()), Rq.1);
  else
    R3<x1, y1, z1> := PolynomialRing(F, 3);
    Fq := ((eval ("func<x, y, z | " cat Xs cat ">"))(x1, y1, z1))[1];
    X := PlaneCurve(Fq);
    R3q := ChangeRing(R3, Rationals());
    Xq := Curve(ProjectiveSpace(R3q), R3q ! Fq);
    pts := PointSearch(Xq, 1000);
    fxy := Evaluate(ChangeRing(Parent(Fq), Rationals()) ! Fq, [Rq.1, Rq.2, 1]);
  end if;
  // 1. the curve of the isogeny class with a map of least degree
  deg := Infinity();
  for E1 in IsogenyClass(Es) do
    Y1 := HyperellipticCurve(ChangeRing(E1, F));
    mor1, d1 := MorphismOfSmallDegree(X, Y1 : Bound := 4);
    if d1 lt deg then E0 := E1; deg := d1; Y := Y1; mor := mor1[3]; end if;
  end for;
  printf "%o: E0 = %o, degree %o (%o s)\n", label, aInvariants(E0), deg, Cputime(t0);
  FFq := AffineFunctionField(fxy, Rationals());
  xq := FFq ! BaseField(FFq).1; yq := FFq.1;
  EFq := BaseChange(E0, FFq);
  forms := []; cands := [* *];
  // 2. the map
  Q0shift := E0 ! 0;
  Sort(~pts, ComparePoints);
  nonw := [Q : Q in pts | not IsWeierstrassPlace(Place(Q)) and (not hyp or Q[3] ne 0)];
  printf "  %o rational points of height <= 1000, %o usable as base points (%o s)\n", #pts, #nonw, Cputime(t0);
  if #nonw gt 0 then
    // (a) a rational base point
    c := Eltseq(nonw[1]); perm := [1, 2, 3]; X0 := X;
    if not hyp and c[3] eq 0 then
      perm := c[2] ne 0 select [1, 3, 2] else [3, 2, 1];
      X0 := PlaneCurve(Evaluate(Fq, [R3.(Index(perm, i)) : i in [1..3]]));
      c := [c[perm[i]] : i in [1..3]];
      mor0, d0 := MorphismOfSmallDegree(X0, Y : Bound := 4);   // in the basis of differentials of X0
      assert d0 eq deg;
      mor := mor0[3];
    end if;
    // the chart coordinates of X0 in terms of x, y
    xyz := [Kq | x, y, 1];
    ab := [xyz[perm[1]]/xyz[perm[3]], xyz[perm[2]]/xyz[perm[3]]];
    // Cantor's algorithm gives P -> pi(P - P0) + Q0 for each choice of Q0, in a form that is often
    // shorter than the reduced one below, so it is run for each of the first 12 small points
    for Q0c in SmallPoints(E0)[1..Min(12, #SmallPoints(E0))] do
      Q0 := Y ! Eltseq(Q0c);
      test, fs := Correspondence(X0, Y, mor : P := X0 ! c, Q := Q0);
      assert test;
      Append(~forms, [Evaluate(Rq ! Numerator(g), ab) / Evaluate(Rq ! Denominator(g), ab) : g in fs]);
      if #forms eq 1 then Q0shift := Q0c; end if;   // the translates below are those of phi - Q0
    end for;
    printf "  case (a): P0 = %o, Q0 among %o small points\n", Eltseq(nonw[1]), #forms;
  elif hyp then
    // (b) only Weierstrass points: a base point over K, then translate so that W0 goes to O
    W0 := [Q : Q in pts | Q[3] ne 0][1];
    Q0 := Y ! Eltseq(SmallPoints(E0)[1]);
    test, fs := Correspondence(X, Y, mor : Q := Q0);
    assert test;
    K := BaseRing(Parent(Numerator(fs[1])));
    FF := AffineFunctionField(fxy, K);
    ev := func<g | Evaluate(Numerator(g), [FF ! BaseField(FF).1, FF.1]) /
                   Evaluate(Denominator(g), [FF ! BaseField(FF).1, FF.1])>;
    EF := BaseChange(E0, FF);
    psi := EF ! [ev(fs[1]), ev(fs[2]), 1];
    w := [W0[1]/W0[3], W0[2]/W0[3]^4];   // weights 1, g + 1 = 4, 1
    pls := [pl : pl in Zeros(FF ! BaseField(FF).1 - w[1]) | Evaluate(FF.1, pl) eq w[2]];
    assert #pls eq 1;
    EK := BaseChange(E0, K);
    phi := psi - EF ! Eltseq(EK ! [Evaluate(psi[1]/psi[3], pls[1]), Evaluate(psi[2]/psi[3], pls[1]), 1]);
    assert IsRationalElt(phi[1]/phi[3]) and IsRationalElt(phi[2]/phi[3]);
    Append(~forms, [ToKq(phi[1]/phi[3]), ToKq(phi[2]/phi[3])]);
    printf "  case (b): base point over %o, W0 = %o goes to O\n", DefiningPolynomial(K), w;
  else
    // (c) no rational point: a base of genus 1
    cands, n0 := GenusOneBase(X, fxy, E0, Y, mor, FFq);
    printf "  case (c): base point on the line x = %o z, over its quartic field; %o forms of the map to a " cat
           "curve of genus 1\n", n0, #cands;
  end if;
  if #cands eq 0 then
    // 3. the shortest translate
    phi := EFq ! [Evaluate(Numerator(forms[1][1]), [xq, yq]) / Evaluate(Denominator(forms[1][1]), [xq, yq]),
                  Evaluate(Numerator(forms[1][2]), [xq, yq]) / Evaluate(Denominator(forms[1][2]), [xq, yq]), 1];
    phi := phi - EFq ! Eltseq(Q0shift);
    for R in [E0 ! 0] cat SmallPoints(E0) do
      psiR := phi + EFq ! Eltseq(R);
      if psiR[3] ne 0 then Append(~forms, [ToKq(psiR[1]/psiR[3]), ToKq(psiR[2]/psiR[3])]); end if;
    end for;
    strs := [[Pretty(uv[1]), Pretty(uv[2])] : uv in forms];
  else
    // 3. the shortest form on C: v^2 = g(u), with the sign of v that prints shorter
    strs := [];
    for w in cands do
      sv := [Pretty(ToKq(w[3])), Pretty(ToKq(-w[3]))];
      Append(~strs, [Pretty(ToKq(w[2])), #sv[2] lt #sv[1] select sv[2] else sv[1]]);
    end for;
  end if;
  printf "  map found (%o s)\n", Cputime(t0);
  _, i := Min([#s[1] + #s[2] : s in strs]);
  gstr := #cands eq 0 select "" else Sprintf(",\n   %o", Eltseq(cands[i][1]));
  // 4. the twist: the squarefree s, supported on 2 and the primes of bad reduction of X, E0 and the
  // L-function, with a1(Prym) = chi_s(p) a1(A) at the good primes p <= 100 at which a1(A) != 0; it must be
  // the twist of the description up to a square factor
  good := func<p | (hyp select Valuation(Discriminant(Xq), p) eq 0 else IsNonsingular(ChangeRing(Xq, GF(p))))
                   and Valuation(Discriminant(E0), p) eq 0>;
  eps := [];
  for tf in TargetFactors(root, label) do
    p := tf[1];
    if p gt 100 or tf[2] eq 0 or not good(p) then continue; end if;
    a1P := #Points(ChangeRing(Xq, GF(p))) - p - 1 + TraceOfFrobenius(ChangeRing(E0, GF(p)));
    assert Abs(a1P) eq Abs(tf[2]);
    Append(~eps, <p, a1P div tf[2]>);
  end for;
  N := StringToInteger(Split(label, "_")[1]);
  S := Sort(SetToSequence({2} join Set(PrimeDivisors(N)) join Set(PrimeDivisors(Conductor(E0))) join
            {p : p in PrimeDivisors(Numerator(Discriminant(E0)) * Denominator(Discriminant(E0)))} join
            {p : p in PrimesUpTo(1000) | not good(p)}));
  ts := [t : t in [s * &*([1] cat [S[i] : i in I]) : s in [1, -1], I in Subsets({1..#S})]
           | forall{e : e in eps | KroneckerSymbol(t, e[1]) eq e[2]}];
  assert #ts eq 1;
  tw := ts[1];
  error if tw*tdesc le 0 or not IsSquare(tw*tdesc),
        "the twist", tw, "of the Prym variety is not the twist", tdesc, "of the description up to a square factor";
  printf "  twist %o (from %o primes), %o in the description\n", tw, #eps, tdesc;
  lab0 := Conductor(E0) le 500000 select CremonaReference(E0) else "";
  Append(~lines, Sprintf("  <\"%o\", \"%o\", %o, %o, %o,\n   func<x, y | %o>,\n   func<x, y | %o>%o>",
                         label, lab0, aInvariants(E0), deg, tdesc, strs[i][1], strs[i][2], gstr));
end for;

hdr := "// The explicit covers of the 13 Prym varieties of data/all_surfaces_1500.gp, written by\n" cat
       "// pryms/find_covers.m and checked by pryms/verify_covers.m (see the README).  Each entry is\n" cat
       "// <label, Cremona label of E0, a-invariants of E0, degree d, twist t, u, v> or\n" cat
       "// <label, Cremona label of E0, a-invariants of E0, degree d, twist t, u, v, g>.\n" cat
       "// X is the curve of the entry [X]/E, or [X]/E twisted by t, of the label in all_surfaces_1500.gp, and\n" cat
       "// E0 is a curve in the isogeny class E (its Cremona label is \"\" if its conductor is above 500000).\n" cat
       "// An entry without g gives a morphism phi: X -> E0 of degree d: phi(P) = (u(P), v(P)) on the\n" cat
       "// Weierstrass model of E0, in the affine coordinates x/z, y/z of a quartic X and x, y of\n" cat
       "// y^2 + h(x)y = f(x).  An entry with g = [g0, g1, g2, g3, g4] (that of 1274_1) gives a morphism\n" cat
       "// phi = (u, v): X -> C of degree d to the curve C: v^2 = g0 + g1 u + g2 u^2 + g3 u^3 + g4 u^4 of genus\n" cat
       "// 1, whose Jacobian is E0; C is not given as an elliptic curve because it has no rational point (it\n" cat
       "// has none over Q_3 or Q_7).  In both cases the Prym variety ker(phi_*)^0 of phi has local factors\n" cat
       "// L_p(A, chi_t(p) T), with L_p(A, T) those of the label's L-function.\n";
PrintFile(out, hdr cat "COVERS := [*\n" cat Join(lines, ",\n") cat "\n*];" : Overwrite := true);
printf "wrote %o (%o covers)\n", out, #lines;
quit;
