// verify_1274_map.m: checks the short form of the cover phi: X -> C of 1274_1, in plain Magma.  From the
// top directory (the script loads pryms/surfaces.m and pryms/covers.m by paths relative to it):
//     magma -b pryms/verify_1274_map.m < /dev/null
//
// X: f(x,y,z) = 0 is the plane quartic of the entry of conductor 1274 in data/all_surfaces_1500.gp, and
// C: v^2 = g(u), with g = 21(17 + 58u + 81u^2 - 40u^3 - 4u^4), is the curve of genus 1 of the entry of
// 1274_1 in pryms/covers.m.  That entry gives phi = (u, v) by two rational functions in x/z and y/z: the
// numerator and denominator of u have degree 12 and coefficients of up to 8 digits, those of v degree 24
// and coefficients of up to 16 digits.  pryms/verify_covers.m checks that form.  The short form, which
// is the one given in the paper, is
//
//     u = F1/F0,      v = D/(4 l F0^2),      D = det d(F1, F0, f)/d(x, y, z),
//
// for the quartic forms F1, F0 and the linear form l = 3x + 4y - 2z below (D is a form of degree 9).
// The script checks:
//
//  1. In the function field Q(X), F1/F0 and D/(4 l F0^2) are the functions u and v of covers.m.  So what
//     verify_covers.m proves about phi holds for the short form: phi has degree 6, phi^* is injective on
//     Jac(C), and the local factors of the Prym variety of phi are those of the L-function twisted by 33.
//  2. Without covers.m: f divides D^2 - 16 l^2 (g0 F0^4 + g1 F1 F0^3 + g2 F1^2 F0^2 + g3 F1^3 F0 + g4 F1^4),
//     where g = g0 + ... + g4 u^4, and f does not divide F0 (X is nonsingular, so f is irreducible, and
//     l F0 is not zero on X).  So v^2 = g(u) in Q(X).
//  3. The scheme F1 = F0 = f = 0 has dimension 0 and degree 4, and is reduced: the quartics F1 = 0 and
//     F0 = 0 meet X in four common points.  The length of this scheme at a point P of X is the minimum of
//     the orders of vanishing of F1 and F0 at P on X, so u has 4*4 - 4 = 12 poles on X (the script also
//     computes the degree of the divisor of poles of F1/F0 in Q(X)).  As u has degree 2 on C, this gives
//     the degree 12/2 = 6 of phi again.
//  4. du = -l v dx/f_y in the chart z = 1, where f_y is the derivative of f(x, y, 1); and the divisor of
//     phi^*(du/v), computed in Q(X), is the divisor cut on X by the line l = 0, which consists of four
//     distinct points.  As du/v has no zero and no pole on C, this is the ramification divisor of phi: phi
//     is ramified at these four points, with index 2, and nowhere else.  (The formula for v says the
//     same.  By Euler's relation z D = -4 F0^2 (u_x f_y - u_y f_x) on X, with the derivatives taken in
//     the chart z = 1, and du = (u_x f_y - u_y f_x) dx/f_y on X.)
//  5. g/21 has integer coefficients and no root in P^1(F_3).  So W^4 g(U/W) has valuation 1 at 3 for all
//     U, W in Z_3 that are not both divisible by 3, and C has no point over Q_3, hence none over Q
//     (Magma's IsLocallySolvable agrees).  The Jacobian of C is isomorphic to the curve E0 of covers.m,
//     and E0 is the quadratic twist by 33 of Cremona's 49a3.

SetQuitOnError(true); SetColumns(0);
root := ".";
load "pryms/surfaces.m";
load "pryms/covers.m";
label := "1274_1";
covs := [* c : c in COVERS | c[1] eq label *];
error if #covs ne 1 or #covs[1] ne 8, "covers.m should have one entry for 1274_1, with a genus-1 base";
_, lab0, ainv, d, tw, U, V, gseq := Explode(covs[1]);
Xs, Es, tdesc := PrymDescription(root, label);
assert d eq 6 and tw eq 33 and tdesc eq 33 and lab0 eq "53361bd3";
t0 := Cputime();

R3<x, y, z> := PolynomialRing(Rationals(), 3);
f := ((eval ("func<x, y, z | " cat Xs cat ">"))(x, y, z))[1];
F1 := 181*x^4 - 137*x^3*y - 38*x^3*z + 76*x^2*y^2 + 129*x^2*y*z + 159*x^2*z^2 + 445*x*y^3 + 453*x*y^2*z
      - 143*x*y*z^2 - 86*x*z^3 + 163*y^4 + 282*y^3*z + 9*y^2*z^2 - 22*y*z^3 + 53*z^4;
F0 := 317*x^4 + 59*x^3*y + 406*x^3*z - 243*x^2*y^2 + 369*x^2*y*z + 691*x^2*z^2 + 105*x*y^3 + 153*x*y^2*z
      + 601*x*y*z^2 + 510*x*z^3 + 175*y^4 + 290*y^3*z + 441*y^2*z^2 + 682*y*z^3 + 321*z^4;
l := 3*x + 4*y - 2*z;
D := Determinant(Matrix(R3, [[Derivative(h, i) : i in [1..3]] : h in [F1, F0, f]]));
Pu<u> := PolynomialRing(Rationals());
g := Pu ! gseq;
assert g eq 21*(17 + 58*u + 81*u^2 - 40*u^3 - 4*u^4);

P2 := ProjectiveSpace(R3);
X := Curve(P2, f);
assert IsHomogeneous(f) and TotalDegree(f) eq 4 and IsNonsingular(X);
assert forall{h : h in [F1, F0] | IsHomogeneous(h) and TotalDegree(h) eq 4};
assert IsHomogeneous(D) and TotalDegree(D) eq 9;

// the function field Q(X), as in verify_covers.m: X1 = x/z, and FF.1 = y/z
kx<X1> := FunctionField(Rationals()); kY<Y1> := PolynomialRing(kx);
gF := Evaluate(f, [kY ! X1, Y1, 1]);
FF := FunctionField(gF / LeadingCoefficient(gF));
assert Genus(FF) eq 3;
onX := func<h | Evaluate(h, [FF ! X1, FF.1, FF ! 1])>;

// 1. the short form is the map of covers.m
uX := U(FF ! X1, FF.1); vX := V(FF ! X1, FF.1);
assert onX(F1)/onX(F0) eq uX;
assert onX(D)/(4*onX(l)*onX(F0)^2) eq vX;

// 2. v^2 = g(u), from the forms alone
assert not IsDivisibleBy(F0, f);
assert IsDivisibleBy(D^2 - 16*l^2*(&+[Coefficient(g, i)*F1^i*F0^(4 - i) : i in [0..4]]), f);

// 3. the common points of F1 = 0 and F0 = 0 on X, and the degree of u
B := Scheme(P2, [F1, F0, f]);
assert Dimension(B) eq 0 and Degree(B) eq 4 and IsReduced(B);
assert Degree(Denominator(Divisor(onX(F1)/onX(F0)))) eq 4*4 - Degree(B);
assert 4*4 - Degree(B) eq 2*d;

// 4. the ramification divisor of phi
fy := onX(Derivative(f, y));
assert Differential(uX)/Differential(FF ! X1) eq -onX(l)*vX/fy;
ram := Divisor(Differential(uX)) - Divisor(vX);
Dl := Numerator(Divisor(onX(l)));          // the zeros of l/z: the divisor of l = 0 on X, if it has degree 4
assert Degree(Dl) eq 4 and ram eq Dl;
places, mults := Support(Dl);
assert forall{m : m in mults | m eq 1};    // distinct points: a place of degree n is n points over Qbar
A2<a, b> := PolynomialRing(Rationals(), 2);
sec := Evaluate(f, [2*a, 2*b, 3*a + 4*b]);  // f on the line l = 0, which is the set of (2a : 2b : 3a + 4b)
assert Discriminant(Evaluate(sec, [u, 1])) ne 0 and Evaluate(sec, [1, 0]) ne 0;

// 5. C has no point over Q_3, and its Jacobian
assert forall{c : c in gseq | IsIntegral(c) and Integers() ! c mod 21 eq 0} and Valuation(21, 3) eq 1;
q3 := PolynomialRing(GF(3)) ! [Integers() ! c div 21 : c in gseq];
assert Degree(q3) eq 4 and #Roots(q3) eq 0;
C := HyperellipticCurve(g);
assert not IsLocallySolvable(C, 3);
E0 := EllipticCurve(ainv);
assert IsIsomorphic(Jacobian(GenusOneModel(g)), E0);
assert IsIsomorphic(E0, QuadraticTwist(EllipticCurve(CremonaDatabase(), "49a3"), 33));

printf "1274_1: u = F1/F0 and v = D/(4 l F0^2) are the functions of covers.m; v^2 = g(u) on X\n";
printf "        F1 = F0 = 0 has %o common points on X, so u has %o poles and phi has degree %o\n",
       Degree(B), 4*4 - Degree(B), d;
printf "        phi is ramified at the %o points of X on l = 0 (places of degree %o), with index 2\n",
       Degree(Dl), [Degree(P) : P in places];
printf "        C has no point over Q_3; its Jacobian is %o, the twist by 33 of 49a3\n", lab0;
printf "short form of the 1274_1 cover verified (%o s)\n", Cputime(t0);
quit;
