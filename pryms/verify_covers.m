// verify_covers.m: checks the explicit covers of pryms/covers.m in plain Magma.  From the top directory:
//     magma -b pryms/verify_covers.m < /dev/null
// (optional: pmax:=P to compare local factors at p <= P only, default 1000).  It has to be run from the
// top directory, since Magma's load takes a path relative to the current directory.
//
// For each label of PRYM_LABELS (pryms/surfaces.m), with "[X]/E" or "[X]/E twisted by t'" its entry in
// data/all_surfaces_1500.gp (t' = 1 for the first form) and <label, Cremona label of E0, a-invariants
// of E0, d, t, u, v> or <label, Cremona label of E0, a-invariants of E0, d, t, u, v, g> its entry in
// covers.m, it checks that t = t', and:
//  1. X is a smooth projective curve of genus 3: a nonsingular plane quartic, or y^2 + h(x)y = f(x)
//     with 4f + h^2 squarefree of degree 7 or 8; and its function field Q(X) has genus 3.
//  2. E0 is isogenous over Q to E (to Cremona's curve E1 for a label E of an isogeny class, or to the
//     curve with the given a-invariants), and has the given Cremona label.  The base B of the cover is E0
//     for an entry without g.  For an entry with g = [g0, ..., g4] it is the curve C: v^2 = g(u) =
//     g0 + g1 u + ... + g4 u^4: g has integer coefficients and degree 4 and is squarefree, so C is a
//     smooth curve of genus 1, and its Jacobian y^2 = x^3 - 27 I x - 27 J, where I = 12 g0 g4 - 3 g1 g3 +
//     g2^2 and J = 72 g0 g2 g4 + 9 g1 g2 g3 - 27 g0 g3^2 - 27 g1^2 g4 - 2 g2^3 are the invariants of g, is
//     isomorphic over Q to E0 (Magma's Jacobian of the genus one model of g is checked to be isomorphic
//     to E0 as well).
//  3. (u, v) satisfies the equation of B in Q(X) (the Weierstrass equation of E0, or v^2 = g(u)), and u
//     has degree 2d.  So phi = (u, v) is a nonconstant rational map from X to B defined over Q, which
//     extends to a morphism since X is smooth and projective, and its degree is deg(u)/2 = d, since u has
//     degree 2 on B.
//  4. At every prime p of jacobians/lpolys/lpolys_<label>.txt, p <= pmax, at which the model of X and
//     E0 have good reduction: L_p(X)(T) = L_p(E0)(T) L_p(A)(chi_t(p) T) for a line p,a1,a2, where
//     L_p(A)(T) = 1 + a1 T + a2 T^2 + p a1 T^3 + p^2 T^4, and #X(F_p) = p + 1 + chi_t(p) a1 - a_p(E0) for
//     a line p,a1.  Here chi_t is the quadratic character of Q(sqrt(t)) (trivial for t = 1).
//  5. If d is not prime (1274_1, where d = 6): there are an odd prime p and a point Q of B over F_p with
//     the following properties, and the script prints the first such p and Q (p = 5 and Q = (3, 4) for
//     1274_1).  The model of X has good reduction X_p at p, and p does not divide the discriminant of the
//     model of B (that of E0, or g4 disc(g)), so that the same equation defines a smooth curve B_p of
//     genus 1 over F_p.  The functions u and v reduce to functions on X_p (their denominators are not
//     zero in F_p(X_p)) which satisfy the equation of B_p, and the reduction of u has degree 2d, so that
//     phi_p = (u, v) mod p is a morphism X_p -> B_p of degree d.  The fibre of phi_p over Q, a divisor of
//     degree d on X_p, is a sum of distinct points, one of which has degree l over F_p for a prime l > d/2.
// phi^*: Jac(B) -> Jac(X) is injective.  Indeed phi factors through a largest unramified abelian cover
// B' -> B, whose degree e is the order of the kernel of phi^*.  It is unique, so it is defined over Q; e
// divides d; and e < d, since B' has genus 1 and X has genus 3.  If d is prime, e = 1.  If not, check 5
// shows that Q(X) has no subfield strictly between Q(B) and Q(X), so e = 1 again:
//   - The valuation w of Q(X) defined by X_p (it extends the p-adic valuation, and its residue field is
//     F_p(X_p)) restricts on Q(B) to the valuation defined by B_p, with residue field F_p(B_p), since u
//     and v reduce to the functions that define phi_p.  The residue extension has the degree d of phi_p,
//     which is [Q(X) : Q(B)], and it is separable since phi_p has a fibre of d distinct points.  So w is
//     unramified over Q(B), and the only valuation above its restriction.
//   - So the Galois group G of the Galois closure of Q(X)/Q(B), acting on the d embeddings of Q(X),
//     contains as a decomposition group the Galois group of the Galois closure of F_p(X_p)/F_p(B_p), acting
//     on the d embeddings of F_p(X_p).  That group contains the Frobenius element of Q, whose cycles have
//     the degrees of the points of the fibre, and a power of it is a cycle of length l (the other cycles
//     have lengths less than l).
//   - A transitive group of degree d containing a cycle c of prime length l > d/2 is primitive.  A block
//     that contains a point moved by c and is not stable under c has l distinct images under the powers of
//     c, all made of points moved by c, so it has one point; and a block stable under c that contains a
//     point moved by c contains the l points moved by c, so it has more than d/2 points and is everything.
// So Jac(X) is isogenous to Jac(B) x P, where Jac(B) is isomorphic to E0 and
// P = ker(phi_*: Jac(X) -> Jac(B))^0 is the Prym variety of phi, and the principal polarization of Jac(X)
// restricts to one of type (1, d) on P.  Check 4 shows that the twist of P by t, the surface that the
// description names, has the local factors of the L-function at those primes.
// For a composite d the script also checks that E0 has no rational subgroup of order l for an odd prime
// l dividing d (its l-division polynomial has no factor of degree at most (l - 1)/2).  The argument above
// does not use this.  It is what the paper uses for 1274_1: the kernel of phi^* has order e dividing 6 and
// meets E0[3] in a subgroup defined over Q, so e divides 2, which gives type (1, 6) or (1, 3) without
// check 5.
// For an entry with g the script also prints the primes p for which C has no point over Q_p (3 and 7,
// for 1274_1), and the first prime p of check 4 at which L_p(X)/L_p(E0) is irreducible over Q (17).
// These are not used in the argument above; they show why the base is given as C and not as an elliptic
// curve.  C has no rational point, and X has no morphism of degree d = 6 to an elliptic curve over Q.
// Indeed P is simple over Q, since its local factor L_p(X)/L_p(E0) is irreducible, so phi^* Jac(C) is the
// only elliptic curve in Jac(X), and the principal polarization of Jac(X) induces d times the principal
// one on it.  So for a morphism psi: X -> E of degree d to an elliptic curve over Q, psi^* is phi^*
// composed with an isomorphism E -> Jac(C), and psi_* and phi_* have the same kernel.  Then the maps
// Pic^1(X) -> E and Pic^1(X) -> Pic^1(C) = C induced by psi and phi have the same fibres, so C is
// isomorphic to E over Q, and has a rational point.

SetQuitOnError(true); SetColumns(0);
root := ".";
pmax := assigned pmax select StringToInteger(pmax) else 1000;
load "pryms/surfaces.m";
load "pryms/covers.m";
error if [c[1] : c in COVERS] ne PRYM_LABELS, "covers.m does not list the labels of PRYM_LABELS in order";

Rq<x, y> := PolynomialRing(Rationals(), 2);
Pt<t> := PolynomialRing(Integers());
Pu<u> := PolynomialRing(Rationals());
t0 := Cputime();
nok := 0;
for cov in COVERS do
  label, lab0, ainv, d, tw, U, V := Explode(cov);
  genus1 := #cov eq 8;     // a base of genus 1 given by v^2 = g(u)
  Xs, Es, tdesc := PrymDescription(root, label);
  assert tw eq tdesc;
  hyp := not ("z" in Xs);
  // 1. X
  if hyp then
    P1<x1> := PolynomialRing(Rationals());
    fh := (eval ("func<x | " cat Xs cat ">"))(x1);
    f := P1 ! fh[1]; h := P1 ! fh[2];
    g := 4*f + h^2;
    assert Degree(g) in {7, 8} and Discriminant(g) ne 0;
    X := HyperellipticCurve(f, h);
    fxy := y^2 + Evaluate(h, x)*y - Evaluate(f, x);
  else
    R3<x1, y1, z1> := PolynomialRing(Rationals(), 3);
    Fq := ((eval ("func<x, y, z | " cat Xs cat ">"))(x1, y1, z1))[1];
    assert IsHomogeneous(Fq) and TotalDegree(Fq) eq 4;
    X := Curve(ProjectiveSpace(R3), Fq);
    assert IsNonsingular(X);
    fxy := Evaluate(Fq, [x, y, 1]);
  end if;
  kx<X1> := FunctionField(Rationals()); kY<Y1> := PolynomialRing(kx);
  gF := Evaluate(fxy, [kY ! X1, Y1]);
  FF := FunctionField(gF / LeadingCoefficient(gF));
  assert Genus(FF) eq 3;
  // 2. E0
  E0 := EllipticCurve(ainv);
  E1 := Es[1] eq "[" select EllipticCurve(eval Es) else EllipticCurve(CremonaDatabase(), Es cat "1");
  assert IsIsogenous(E0, E1);
  if lab0 ne "" then assert CremonaReference(E0) eq lab0; end if;
  if genus1 then
    g := Pu ! cov[8];
    assert #cov[8] eq 5 and forall{c : c in cov[8] | IsIntegral(c)} and Degree(g) eq 4 and Discriminant(g) ne 0;
    g0, g1, g2, g3, g4 := Explode(Eltseq(g));
    I := 12*g0*g4 - 3*g1*g3 + g2^2;
    J := 72*g0*g2*g4 + 9*g1*g2*g3 - 27*g0*g3^2 - 27*g1^2*g4 - 2*g2^3;
    assert IsIsomorphic(EllipticCurve([-27*I, -27*J]), E0);
    assert IsIsomorphic(Jacobian(GenusOneModel(g)), E0);
  end if;
  // 3. the map
  uX := U(FF ! X1, FF.1); vX := V(FF ! X1, FF.1);
  if genus1 then
    assert vX^2 eq Evaluate(g, uX);
  else
    a1, a2, a3, a4, a6 := Explode(ChangeUniverse(ainv, Rationals()));
    assert vX^2 + a1*uX*vX + a3*vX - (uX^3 + a2*uX^2 + a4*uX + a6) eq 0;
  end if;
  assert d ge 2 and Degree(Denominator(Divisor(uX))) eq 2*d;
  // 5. a composite degree: a fibre of the reduction of phi at a prime p with a point of prime degree l > d/2
  fibre := "";
  if not IsPrime(d) then
    for l in PrimeDivisors(d) do
      if IsOdd(l) then
        assert forall{fc : fc in Factorization(DivisionPolynomial(E0, l)) | Degree(fc[1]) gt (l - 1) div 2};
      end if;
    end for;
    for p in PrimesInInterval(3, 100) do
      k := GF(p);
      badB := genus1 select Integers() ! (cov[8][5] * Discriminant(g)) else Integers() ! Discriminant(E0);
      if badB mod p eq 0 then continue; end if;
      if hyp and Valuation(Discriminant(X), p) gt 0 then continue; end if;
      if not hyp and IsSingular(ChangeRing(X, k)) then continue; end if;
      kxp<Xp1> := FunctionField(k); kYp<Yp1> := PolynomialRing(kxp);
      gFp := Evaluate(ChangeRing(fxy, k), [kYp ! Xp1, Yp1]);
      FFp := FunctionField(gFp / LeadingCoefficient(gFp));
      try
        up := U(FFp ! Xp1, FFp.1); vp := V(FFp ! Xp1, FFp.1); red := true;
      catch e
        red := false;
      end try;
      if not red then continue; end if;
      if genus1 then
        eqn := func<a, b | b^2 - Evaluate(ChangeRing(g, k), a)>;
        other := func<a, b | -b>;
      else
        ak := ChangeUniverse(ainv, k);
        eqn := func<a, b | b^2 + ak[1]*a*b + ak[3]*b - (a^3 + ak[2]*a^2 + ak[4]*a + ak[5])>;
        other := func<a, b | -b - ak[1]*a - ak[3]>;
      end if;
      if eqn(up, vp) ne 0 or Degree(Denominator(Divisor(up))) ne 2*d then continue; end if;
      // the fibre over Q = (u0, v0): the common zeros of u - u0 and v - v0, when the other point of B_p
      // with u = u0 is not Q
      for iu, iv in [0..p-1] do
        u0 := k ! iu; v0 := k ! iv;
        if eqn(u0, v0) ne 0 or other(u0, v0) eq v0 then continue; end if;
        D := GCD(Numerator(Divisor(up - u0)), Numerator(Divisor(vp - v0)));
        assert Degree(D) eq d;
        pls, mult := Support(D);
        degs := Sort([Degree(pl) : pl in pls]);
        if forall{m : m in mult | m eq 1} and exists(l){dg : dg in degs | IsPrime(dg) and 2*dg gt d} then
          fibre := Sprintf("modulo %o the fibre over (%o, %o) has points of degrees %o", p, u0, v0, degs);
          break p;
        end if;
      end for;
    end for;
    assert fibre ne "";
  end if;
  // 4. local factors
  nfull := 0; ntr := 0; pirr := 0;
  for tf in TargetFactors(root, label) do
    p := tf[1];
    if p gt pmax or Valuation(Discriminant(E0), p) gt 0 then continue; end if;
    if hyp and Valuation(Discriminant(X), p) gt 0 then continue; end if;
    Xp := ChangeRing(X, GF(p));
    if not hyp and IsSingular(Xp) then continue; end if;
    chi := KroneckerSymbol(tw, p);
    if #tf eq 3 then
      LA := 1 + chi*tf[2]*t + tf[3]*t^2 + chi*p*tf[2]*t^3 + p^2*t^4;
      assert Pt ! LPolynomial(Xp) eq (Pt ! LPolynomial(ChangeRing(E0, GF(p)))) * LA;
      nfull +:= 1;
      if pirr eq 0 and IsIrreducible(LA) then pirr := p; end if;
    else
      assert #Points(Xp) eq p + 1 + chi*tf[2] - TraceOfFrobenius(ChangeRing(E0, GF(p)));
      ntr +:= 1;
    end if;
  end for;
  assert nfull gt 0;
  nok +:= 1;
  printf "%-7o %-10o -> %-9o %-33o degree %o, twist %5o: %o full factors and %o traces agree%o\n",
         label, hyp select "hyperell." else "quartic", lab0 eq "" select "-" else lab0, Sprint(ainv), d, tw,
         nfull, ntr, genus1 select " (genus-1 base)" else "";
  if fibre ne "" then
    printf "        degree %o is not prime: %o\n", d, fibre;
  end if;
  if genus1 then
    // not part of the argument: the primes p with C(Q_p) empty; they divide 2 disc(g), since at the other
    // primes v^2 = g(u) has good reduction, and so a point over F_p, which lifts
    C := HyperellipticCurve(g);
    nopt := [p : p in PrimeDivisors(2 * (Integers() ! Discriminant(g))) | not IsLocallySolvable(C, p)];
    AssignNames(~Pu, ["u"]);
    printf "        genus-1 base C: v^2 = %o, with Jacobian E0; %o; %o\n", g,
           #nopt eq 0 select "C has points over Q_p for every prime p"
                      else "C has no point over Q_p for p in " cat Sprint(nopt),
           pirr eq 0 select "L_p(X)/L_p(E0) is reducible at every prime with a full factor"
                     else Sprintf("L_p(X)/L_p(E0) is irreducible at p = %o", pirr);
  end if;
end for;
printf "%o of %o covers verified (%o s)\n", nok, #PRYM_LABELS, Cputime(t0);
quit;
