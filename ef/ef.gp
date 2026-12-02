\\ p^k-th coefficient of -L/L, divided by log(p)
\\ or, if k=0, degree of the Euler factor at p
c(g,N,A,p,k)={
	if(k==0,
		my(f=valuation(N,p));
		if(f<=2||p>2*g+1,2*g-f,poldegree(1-A[p]*x+(A[p]^2-A[p^2])*x^2));
	,
  	my(L=sum(j=0,k,A[p^j]*x^j)+O(x^(k+1)));
  	polcoef(x*L'/L,k);
	);
}

\\ Swan conductor at p
\\ coeffs are only needed if f > 2 and p <= 2*g+1
swan(g,N,A,p)=valuation(N,p)+c(g,N,A,p,0)-2*g;

\\ compute w_{p^k} from the L-poly at p
\\ set k=0 to compute d0
w_from_poly(L,p,k)={
	L=gcd(L,(1-x)^2*(1+x)^2*(1+x^2)*(1+x+x^2)*(1-x+x^2));
	L/=polcoef(L,0);
	my(d=poldegree(L),a=-polcoef(L,1));
	if(d==0,return(0));
	if(d==1,return(a^k));
	if(polcoef(L,2)==-1,return(1+(-1)^k)); \\ 1-x^2

	\\ remaining possibilities are all of the form 1-a*x+x^2
	my(z=Mod(a+'T,'T^2-(a^2-4))/2);
	polcoef(lift(z^k+z^-k),0);
}

\\ try to determine w_{p^k} from coefficients and root numbers
\\ returns oo if it can't be determined
\\ set k=0 to compute d0
w_from_coeffs(N,r,A,p,k)={
	if(N%p,return(0));
	my(f=factor(N),j=select(i->f[i,1]==p,[1..#f[,1]])[1],eps=(-1)^bittest(r,j-1));
	f=f[j,2];
	if(f==1,return((-eps)^k));
	if(abs(A[p])>2,return(0));
	if(f>2&&p>5,return(if(A[p],A[p]^k,0)));
	if(#A>=p^2,return(w_from_poly(1-A[p]*x+(A[p]^2-A[p^2])*x^2,p,k)));
	\\ the following case is not uniform with respect to k,
	\\ but it returns answers consistent with the naive R-S L-factor
	if(A[p]==0&&k%2,return(0));
	oo;
}

\\ p^k-th coefficient of -L'/L, where L is either the semistable Rankin-Selberg
\\ product or the naive product (without the extra root of unity factors).
\\ We use the semistable factor when it can be computed from the given data,
\\ and this choice is uniform over all k for a fixed p.
\\ Setting k=0 returns the degree.
\\ v1 = [g1,N1,A1,r1], v2 = [g2,N2,A2,B2]
rsc0(v1,v2,p,k)={
  my(g1,N1,A1,r1,g2,N2,A2,B2,t,j,w2,w1);
	[g1,N1,A1,r1]=v1;
	[g2,N2,A2,B2]=v2;
	t=c(g1,N1,A1,p,k)*c(g2,N2,A2,p,k);
	if(N1%p||N2%p,return(t));
	j=select(i->B2[i][1]==p,[1..#B2])[1];
	w2=w_from_poly(B2[j][2],p,k);
	if(w2,
		w1=w_from_coeffs(N1,r1,A1,p,k);
		if(w1<oo,t+=p^k*w1*w2);
	);
	t;
}

\\ upper bound for the conductor exponent at p
\\ of the semistable Rankin-Selberg L-function
rscond0(v1,v2,p)={
	my(g1,N1,A1,r1,g2,N2,A2,B2,s1,s2,d);
	[g1,N1,A1,r1]=v1;
	[g2,N2,A2,B2]=v2;
	s1=swan(g1,N1,A1,p);
	s2=swan(g2,N2,A2,p);
	d=rsc(v1,v2,p,0);
	2*g1*s2 + 2*g2*s1 - max(2,p-1)*min(s1,s2) + 4*g1*g2 - d;
}

\\ Weil restrictions B = Res_{K/Q} E (Proposition 2.8 of the paper).
\\ At the prime p | disc(K) we use the semistable factor L_P(A_K,E,T) =
\\ L_p(A,B,T) L_p(A',B,T) and the conductor term f_p^K(A,B), where A' is the
\\ quadratic twist of A by the character of K, whose local data at p are taken
\\ from the qtwist field. weil_twist is [p,D,f',L'] or [] and is set by go/golp.
weil_twist=[];

\\ Quadratic twists A' of A recorded in the qtwist field give the divisor
\\ L_p(A,B,T)L_p(A',B',T) of L_p(A x B,T) (remark following Lemma 2.7 of the
\\ paper), where B' is the twist of B by the same discriminant D. qtw_twist is a
\\ list of [p,L_p(A'),L_p(B')] for the entries with L_p(A') nontrivial, and is
\\ set by go/golp for the surface B (or the elliptic curve factor of B) in use.
qtw_twist=[];

\\ L-factor at p of the twist by D of the elliptic curve E
ell_twist_lpoly(E,D,p)=my(T=ellinit(elltwist(E,D)));1-ellap(T,p)*x+if(elllocalred(T,p)[1],0,p)*x^2;

\\ L-factor at p of the twist by D of the surface with description desc, or of
\\ its k-th elliptic curve factor if k>0; 0 if it cannot be computed
twist_lpoly(desc,D,p,k)={
	my(s=strsplit(desc,"*"),c);
	if(#s==2,
		my(E=apply(x->ell_from_label(Str(x"1")),s));
		return(if(k,ell_twist_lpoly(E[k],D,p),ell_twist_lpoly(E[1],D,p)*ell_twist_lpoly(E[2],D,p)));
	);
	\\ genus 2 curve; PARI's Euler factors at 2 are not used (see expand_surface)
	c=strsplit(desc);
	if(p>2&&#c>0&&c[1]=="["&&c[#c]=="]"&&#strsplit(desc,"/")==1,
		my(C=apply(v->sum(i=1,#v,v[i]*x^(i-1)),eval(desc)));
		return(1/lfuneuler(lfungenus2([D*(4*C[1]+C[2]^2),0]),p));
	);
	0;
}

\\ qtw_twist for the qtwist field of a line and the description of the surface
\\ (k as in twist_lpoly); Weil restrictions are handled by weil_twist instead
qtw_data(desc,qtwist,k)={
	my(res=List());
	if(qtwist==""||weil_disc(desc),return([]));
	foreach(strsplit(qtwist,"."),t,
		my(q=eval(Str("[",t,"]")),D=q[1],p=factor(abs(D))[1,1],LA=Polrev(q[4]),LB);
		if(poldegree(LA)==0,next);
		LB=twist_lpoly(desc,D,p,k);
		if(LB==0,next);
		listput(res,[p,LA,Pol(LB)]);
	);
	Vec(res);
}

\\ discriminant of K if desc is an LMFDB label of an elliptic curve over a
\\ quadratic field (i.e. the surface is a Weil restriction), else 0
weil_disc(desc)={
	my(s=strsplit(desc,"-"),f);
	if(#s!=3||#strsplit(desc,"[")>1,return(0));
	f=strsplit(s[1],".");
	if(#f!=4||f[1]!="2",return(0));
	if(f[2]=="0",-eval(f[3]),eval(f[3]));
}

\\ local data [p,D,f',L'] of the twist by the character of K, from the qtwist field
weil_data(desc,qtwist)={
	my(D=weil_disc(desc),p,q);
	if(!D||qtwist=="",return([]));
	p=factor(abs(D))[1,1];
	foreach(strsplit(qtwist,"."),t,
		q=eval(Str("[",t,"]"));
		if(coredisc(q[1])==D,return([p,D,q[2],Polrev(q[4])]));
	);
	[];
}

\\ p^k-th coefficient of -L'/L for the L-polynomial P (degree if k=0)
cpoly(P,p,k)=if(k==0,poldegree(P),my(L=1/P+O(x^(k+1)));polcoef(x*deriv(L)/L,k));

rsc(v1,v2,p,k)={
	my(t=rsc0(v1,v2,p,k),P,w2);
	foreach(qtw_twist,u,
		if(u[1]==p,
			t+=cpoly(u[2],p,k)*cpoly(u[3],p,k);
			my(wa=w_from_poly(u[2],p,k),wb=w_from_poly(u[3],p,k));
			if(wa&&wb,t+=p^k*wa*wb);
		);
	);
	if(weil_twist!=[]&&p==weil_twist[1],
		my([g2,N2,A2,B2]=v2,j=select(i->B2[i][1]==p,[1..#B2])[1]);
		P=weil_twist[4];
		t+=cpoly(P,p,k)*c(g2,N2,A2,p,k);
		w2=w_from_poly(B2[j][2],p,k);
		if(w2,t+=p^k*w_from_poly(P,p,k)*w2);
	);
	t;
}

rscond(v1,v2,p)={
	if(weil_twist==[]||p!=weil_twist[1],return(rscond0(v1,v2,p)));
	my([g1,N1,A1,r1]=v1,[g2,N2,A2,B2]=v2,v,sAK,sE);
	v=valuation(weil_twist[2],p);
	\\ Swan conductors of A_K and E at the prime above p, from (2.9)
	sAK=valuation(N1,p)+weil_twist[3]+c(g1,N1,A1,p,0)+poldegree(weil_twist[4])-2*g1*(v+1);
	sE=valuation(N2,p)+c(g2,N2,A2,p,0)-g2*(v+1);
	2*g1*g2*(v+1)-rsc(v1,v2,p,0)+2*g1*sE+g2*sAK-max(2,p-1)*min(sAK,sE);
}

rscondbound(v1,v2)=vecprod(apply(p->p^rscond(v1,v2,p),factor(v1[2]*v2[2])[,1]));

\\ coefficients of logarithmic derivative of the semistable Rankin-Selberg L-function
\\ divided by log(p)
\\ v1 = [g1,N1,A1,r1], v2 = [g2,N2,A2,B2]
\\ g = dimension
\\ N = conductor
\\ A = coefficients
\\ r = rootnums bit field
\\ B = ramified Euler factors (vector of pairs [p,L])
rscoeffs(v1,v2)={
	my(nmax=min(#v1[3],#v2[3]),C=vector(nmax),f);
	for(n=1,nmax,
		f=factor(n);
		C[n]=if(#f[,1]==1,rsc(v1,v2,f[1,1],f[1,2]),0);
	);
	C;
}

\\ Attempt to determine local root numbers from L-series coefficients
\\ Returns 0 when the root number could not be determined.
rootnumber_from_coeffs(N,A,p)={
	my(f=valuation(N,p));
	if(f==0,return(1));
	if(f==1,
		if(#A<p^2,return(0));
		if(A[p]!=0,return((A[p^2]+p-1)/A[p]-A[p]));
		if(#A<p^3,return(0));
		return(-A[p^3]/p);
	);
	if(f==2,
		if(#A<p^2,return(0));
		if(abs(A[p]^2-A[p^2])==1,return(A[p]^2-A[p^2]));
		return(0);
	);
	return(0);
}

\\ Return the full L-poly at p from partial information,
\\ or 0 if there is insufficient data
lpoly_from_coeffs(N,A,w,p)={
	my(f=valuation(N,p));
	if(f==0,
		return(if(#A>=p^2,1-A[p]*x+(A[p]^2-A[p^2])*x^2-p*A[p]*x^3+p^2*x^4,0));
	);
	if(f==1,
		if(w&&#A>=p,return((1-(A[p]+w)*x+p*x^2)*(1+w*x)));
		if(#A>=p^3,return(1-A[p]*x+(A[p]^2-A[p^2])*x^2
		+(A[p]*(2*A[p^2]-A[p]^2)-A[p^3])*x^3));
		return(0);
	);
	if(#A>=p^2,return(1-A[p]*x+(A[p]^2-A[p^2])*x^2));
	if(f==2&&#A>=p&&abs(A[p])>2,return(1-A[p]*x+p*x^2));
	if(f>2&&p>5&&#A>=p,return(1-A[p]*x));
	if(f>3&&p>5,return(1));
	0;
}

\\ norm L-function of A (Dirichlet convolution of A and its conjugate)
Lnorm(A)=vector(#A,n,polcoef(lift(sumdiv(n,d,A[d]*conj(A[n/d]))),0));

\\ Euler factor of norm L-function of quadratic CMF f at p
mf_lpoly(f,p)={
	my(a1=mfcoef(f,p),a2=mfcoef(f,p^2),P);
	P=1-a1*x+(a1^2-a2)*x^2;
	P=lift(P*conj(P));
	sum(i=0,poldegree(P),polcoef(polcoef(P,i),0)*x^i);
}

\\ find a quadratic CMF of the given level and norm L-function
\\ return its bad Euler factors and L-function extended to n0
find_mf(level,A,n0)={
	my(count,S,b,P,res,p=factor(level)[,1]);
	count=0;
	S=mfinit([level,2,0],0);
	for(i=1,#S,
		b=mfeigenbasis(S[i]);
		for(j=1,#b,
			P=mfparams(b[j]);
			if(poldegree(P[4])*poldegree(P[5])==2&&Lnorm(mfcoefs(b[j],#A+1)[2..#A+1])==A,
				res=[2,level^2,Lnorm(mfcoefs(b[j],n0+1)[2..n0+1]),apply(q->[q,mf_lpoly(b[j],q)],p)];
				count++;
			);
		);
	);
	if(count==1,res,[]);
}

\\ elliptic curve with the given Cremona label, from PARI's elldata package
ell_from_label(label)={
	iferr(ellinit(label),e,
		error("cannot read elliptic curve ",label," from elldata in ",default(datadir),".\n",
		"Install PARI's elldata package, or if it is installed in a nonstandard\n",
		"location, set the environment variable GP_DATA_DIR to the directory containing it."),
		errname(e)=="e_FILE");
}

get_ec_factor(v,n0=0)={
	my(s,n,i,N,E,A,B,res=[]);
	s=strsplit(v[3],"*");
	if(#s!=2,return([]));
	n=apply(x->ellconvertname(Str(x"1")),s);
	for(i=1,2,
		N=n[i][1];
		E=ell_from_label(Str(s[i]"1"));
		A=ellan(E,max(n0,#v[4]));
		B=apply(q->[q,ell_lpoly(E,q)],factor(N)[,1]);
		res=concat(res,[[1,N,A,B]]);
	);
	res;
}

\\ L-factor polynomial of elliptic curve E at p
\\ assumes discriminant of E is minimal
ell_lpoly(E,p)=1-ellap(E,p)*x+if(E.disc%p,p,0)*x^2;

\\ L-factor polynomial at p of the Weil restriction of an elliptic curve E
\\ over a number field
ellnf_lpoly(E,p)={
	my(P=idealprimedec(E.nf,p));
	prod(i=1,#P,
		my(pr=P[i],f=pr.f,good=(elllocalred(E,pr)[1]==0));
		1-ellap(E,pr)*x^f+if(good,p^f*x^(2*f),0));
}

\\ Dirichlet convolution of A1 and A2
Lprod(A1,A2)=vector(min(#A1,#A2),n,sumdiv(n,d,A1[d]*A2[n/d]));

\\ Given surface data in the form [N,epsilon,desc,A],
\\ determine full L-polys at all primes dividing N,
\\ and expand the prefix to length n0 when we know
\\ an associated EC product, CMF, genus 2 curve, or EC/K.
\\ Returns 0 if there is insufficient information.
expand_surface(v,n0=0)={
	my(N,eps,desc,A,p,s,E,B,C,L,level,K,w);
	[N,eps,desc,A]=v;
	n0=max(n0,#A);
	p=factor(N)[,1]~;

	\\ product of elliptic curves
	s=strsplit(desc,"*");
	if(#s==2,
		E=apply(x->ell_from_label(Str(x"1")),s);
		B=apply(q->[q,prod(i=1,2,ell_lpoly(E[i],q))],p);
		A=Lprod(ellan(E[1],n0),ellan(E[2],n0));
		return([2,N,A,B]);
	);

	\\ genus 2 curve
	s=strsplit(desc);
	if(#s>0&&s[1]=="["&&s[#s]=="]"&&#strsplit(desc,"/")==1,
		C=apply(c->sum(i=1,#c,c[i]*x^(i-1)),eval(desc));
		L=lfungenus2(C);
		my(L2=lpoly_from_coeffs(N,A,0,2));
		B=apply(q->[q,if(q==2,L2,1/lfuneuler(L,q))],p);
		A=lfunan(L,n0);
		\\ don't trust lfunan's Euler factor at 2
		for(n=1,#A,
			my(k=valuation(n,2));
			A[n]=polcoef(1/L2+O(x^(k+1)),k)*A[n>>k];
		);
		return(if(prod(i=1,#p,B[i][2]),[2,N,A,B],0));
	);

	\\ quadratic CMF
	s=strsplit(desc,".");
	if(#s==4,
		level=eval(s[1]);
		if(level^2==N,
			L=find_mf(level,A,n0);
			if(L!=[],return(L));
		);
	);

	\\ Weil restriction
	K=[];
	if(desc=="2.0.3.1-73.1-a",K=[1,-1,1];E=[[1,1],[1,0],[1,0],[0,0],[0,0]]);
	if(desc=="2.2.5.1-31.1-a",K=[-1,-1,1];E=[[1,0],[1,1],[0,1],[0,1],[0,0]]);
	if(desc=="2.2.5.1-41.1-a",K=[-1,-1,1];E=[[0,0],[0,-1],[0,1],[0,0],[0,0]]);
	if(desc=="2.0.4.1-65.2-a",K=[1,0,1];E=[[1,1],[0,0],[0,1],[1,-1],[0,0]]);
	if(desc=="2.2.8.1-17.1-a",K=[-2,0,1];E=[[0,1],[1,1],[1,1],[-1,1],[-1,0]]);
	if(desc=="2.0.3.1-124.1-a",K=[1,-1,1];E=[[1,1],[0,1],[0,1],[0,0],[0,0]]);
	if(desc=="2.2.5.1-55.1-a",K=[-1,-1,1];E=[[1,1],[0,0],[1,1],[-1,-1],[0,-1]]);
	if(K!=[],
		K=nfinit(Polrev(K));
		E=ellinit(apply(Polrev,E),K);
		B=apply(q->[q,ellnf_lpoly(E,q)],p);
		return([2,N,ellan(E,n0),B]);
	);

	\\ In the remaining cases we determine the bad L-polys
	\\ from the coefficient vector, sometimes using root numbers.
	\\ We have enough coefficients in all cases to do this.
	w=apply(x->rootnumber_from_coeffs(N,A,x),p);

	\\ If there is a single unknown local root number,
	\\ we can determine it from the global root number.
	if(#select(x->!x,w)==1,
		eps*=vecprod(select(x->x!=0,w));
		for(i=1,#w,if(!w[i],w[i]=eps));
	);
	B=vector(#p,i,[p[i],lpoly_from_coeffs(N,A,w[i],p[i])]);
	if(prod(i=1,#p,B[i][2]),[2,N,A,B],0);
}

find_surface(N,A,V)={
	my(n,j,count=0);
	for(i=1,#V,
		if(V[i][1]==N,
			n=min(#A,#V[i][4]);
			if(V[i][4][1..n]==A[1..n],
				j=i;
				count++;
			);
		);
	);
	if(count==1,j,0);
}

expand_lfn(v)=[2,v[1],v[4],v[2]];

F(x)=if(GRH,2*dilog(exp(-x))-8*dilog(exp(-x/2))+4*exp(-x/2),-2*dilog(exp(-x))+exp(-x));

init_trace(M_in,X,GRH_in)={
	[M,scale,GRH]=[M_in,(2*M_in+1)/X,GRH_in];
	traces=vector(2*M+1);
}

\\ g0(x)=max(1-abs(x),0);
record(x,c)={
	x*=scale;
	my(k=floor(x));
	traces[k+1]+=c*(k+1-x); \\ g0(x0-k)
	if(k<2*M,traces[k+2]+=c*(x-k)); \\ g0(k+1-x)
}
recordint(c)={
	my(t=1/scale);
	c*=scale;
	traces[1]+=c*(F(t)-F(0));
	for(k=1,2*M,traces[k+1]+=c*(F((k+1)*t)-2*F(k*t)+F((k-1)*t)));
}
max_trace()={
	my(Q=matrix(2*M+1,2*M+1));
	for(n=-M,M,Q[n+M+1,n+M+1]=traces[1]);
	for(k=1,2*M,
		for(n=-M,M-k,
			Q[n+M+1,n+k+M+1]=Q[n+k+M+1,n+M+1]=traces[k+1]/2;
		);
	);
	vecmax(qfjacobi(Q)[1]);
}

Lambda(n)=my(p=factor(n)[,1]);if(#p==1,log(p[1]),0);

\\ Compute R-S sum. A positive result means the inequality is violated.
S(v1,v2,rs,M_in=0,grh=0,nmax=0)={
	my(g1=v1[1],g2=v2[1],s=if(grh,3/2,2));
	if(!nmax,nmax=#rs,rs=rs[1..nmax]);
	until(omega(nmax)==1,nmax++);
	init_trace(M_in,log(nmax),grh);
	for(n=2,#rs,record(log(n),Lambda(n)*rs[n]/n^s));
	record(0,-log(rscondbound(v1,v2))/2-g1*g2*(psi(s-1)+psi(s)-2*log(2*Pi)));
	recordint(-g1*g2);
	max_trace();
}

\\ all_surfaces_1500 is read by ef and eflp from the file given on the command line
go(v)={
	my(v1,v2,v3,j,k,rs,res);
	v1=expand_lfn(v);
	j=find_surface(v1[2],v1[3],all_surfaces_1500);
	if(!j||(v2=expand_surface(all_surfaces_1500[j],5000))==[],return([]));
	weil_twist=weil_data(all_surfaces_1500[j][3],v[3]);
	v3=get_ec_factor(all_surfaces_1500[j],5000);
	if(v3==[],v3=[v2]);
	rs=vector(#v3,n,qtw_twist=qtw_data(all_surfaces_1500[j][3],v[3],if(#v3>1,n,0));rscoeffs(v1,v3[n]));
	k=1;
	if(#rs>1,
		\\ try to quickly determine the best EC factor to use
		res=vector(#rs,n,qtw_twist=qtw_data(all_surfaces_1500[j][3],v[3],n);S(v1,v3[n],rs[n],0,0));
		vecmax(res,&k);
	);
	v2=v3[k];
	qtw_twist=qtw_data(all_surfaces_1500[j][3],v[3],if(#v3>1,k,0));
	[v1[1]*v2[1],rscondbound(v1,v2),rs[k]];
}
golp(v,nmax)={
	my(v1,v2,v3,j,k,rs,res);
	v1=expand_lfn(v);
	j=find_surface(v1[2],v1[3],all_surfaces_1500);
	if(!j||(v2=expand_surface(all_surfaces_1500[j],nmax))==[],return([]));
	weil_twist=weil_data(all_surfaces_1500[j][3],v[3]);
	v1[3]=v2[3];
	v3=get_ec_factor(all_surfaces_1500[j],nmax);
	if(v3==[],v3=[v2]);
	rs=vector(#v3,n,qtw_twist=qtw_data(all_surfaces_1500[j][3],v[3],if(#v3>1,n,0));rscoeffs(v1,v3[n]));
	k=1;
	if(#rs>1,
		\\ try to quickly determine the best EC factor to use
		res=vector(#rs,n,qtw_twist=qtw_data(all_surfaces_1500[j][3],v[3],n);S(v1,v3[n],rs[n],0,0));
		vecmax(res,&k);
	);
	v2=v3[k];
	qtw_twist=qtw_data(all_surfaces_1500[j][3],v[3],if(#v3>1,k,0));
	rs=rs[k];
	my(a=v1[3],b=v2[3],c=vector(3*nmax));
	for(i=1,nmax,
		c[3*i-2]=a[i];
		c[3*i-1]=b[i];
		c[3*i]=rs[i];
	);
	[v1[1]*v2[1],rscondbound(v1,v2),c];
}
