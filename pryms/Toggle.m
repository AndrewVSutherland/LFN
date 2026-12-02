// Good reduction of a quadratic twist of a plane-quartic Jacobian.
// See the lemma in the section "The isogeny class of conductor 1274" of the
// paper for the precise statement and its proof.

function IsFormOfDegree(f, d)
    return f ne 0 and &and[TotalDegree(t) eq d : t in Terms(f)];
end function;

intrinsic VerifyQuadraticTwistGoodReductionCertificate(
    f::RngMPolElt, q::RngIntElt, c::RngIntElt,
    Q::RngMPolElt, G::RngMPolElt) -> BoolElt
{Verify f=c*Q^2+q*G, with c a q-adic unit, Q a quadratic form
whose reduction is a smooth conic, and G a quartic cutting that conic
transversely in eight geometric points. The input ring must be Z[x,y,z]
and q an odd prime. This checker does not search for or factor a certificate.}
    R := Parent(f);
    require BaseRing(R) cmpeq Integers() and Rank(R) eq 3:
        "The polynomial ring must be Z[x,y,z]";
    require q gt 2 and IsPrime(q): "q must be an odd prime";
    if Parent(Q) cmpne R or Parent(G) cmpne R then return false; end if;
    if not IsFormOfDegree(f, 4) or not IsFormOfDegree(Q, 2)
        or not IsFormOfDegree(G, 4) then return false; end if;
    if c mod q eq 0 or f ne c*Q^2 + q*G then return false; end if;

    k := GF(q);
    S := PolynomialRing(k, 3);
    qb := S!Q; gb := S!G;
    // In odd characteristic a ternary quadratic form is nonsingular
    // exactly when its Hessian is invertible.
    H := Matrix(k, 3, 3,
        [k!Derivative(Derivative(qb, S.i), S.j) : i,j in [1..3]]);
    if Determinant(H) eq 0 then return false; end if;

    dq := [Derivative(qb, S.i) : i in [1..3]];
    dg := [Derivative(gb, S.i) : i in [1..3]];
    minors := [dq[i]*dg[j]-dq[j]*dg[i] : i,j in [1..3] | i lt j];
    // Check every projective chart over the algebraic closure, rather
    // than just enumerating F_q-points. A common zero of these equations
    // is a nontransverse intersection. Smoothness of the conic and
    // Bezout then give exactly eight distinct geometric branch points.
    for i in [1..3] do
        I := ideal<S | [qb, gb, S.i-1] cat minors>;
        if not S!1 in I then return false; end if;
    end for;
    return true;
end intrinsic;

intrinsic QuadraticTwistGoodReductionCertificate(
    f::RngMPolElt, q::RngIntElt) -> BoolElt, RngIntElt, RngMPolElt, RngMPolElt
{Search in the given coordinates for a certificate f=c*Q^2+q*G proving
good reduction at the odd prime q of Jac(f=0) twisted by any ramified
quadratic character. Return true,c,Q,G on success, and false,0,0,0
(polynomial zeros in Parent(f)) otherwise. The input ring must be
Z[x,y,z]. Only homogeneous quartics are supported; other polynomials
return false. No change of coordinates or higher-order toggle search
is performed. A false result does not imply bad reduction of the twist.
Success itself implies that f=0 is a smooth plane quartic over Q.}
    R := Parent(f);
    require BaseRing(R) cmpeq Integers() and Rank(R) eq 3:
        "The polynomial ring must be Z[x,y,z]";
    require q gt 2 and IsPrime(q): "q must be an odd prime";
    if not IsFormOfDegree(f, 4) then return false, 0, R!0, R!0; end if;
    S := PolynomialRing(GF(q), 3);
    fb := S!f;
    if fb eq 0 then return false, 0, R!0, R!0; end if;
    fac := Factorization(fb);
    if #fac ne 1 or fac[1][2] ne 2 or TotalDegree(fac[1][1]) ne 2 then
        return false, 0, R!0, R!0;
    end if;
    qb := fac[1][1];
    cb := GF(q)!(fb div qb^2);
    c := Integers()!cb;
    Q := &+[(Integers()!MonomialCoefficient(qb,m))*Monomial(R,Exponents(m))
        : m in Monomials(qb)];
    difference := f-c*Q^2;
    assert &and[a mod q eq 0 : a in Coefficients(difference)];
    G := R!0;
    for m in Monomials(difference) do
        G +:= ExactQuotient(MonomialCoefficient(difference,m),q)*m;
    end for;
    if not VerifyQuadraticTwistGoodReductionCertificate(f,q,c,Q,G) then
        return false, 0, R!0, R!0;
    end if;
    return true, c, Q, G;
end intrinsic;
