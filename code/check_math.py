"""Finite calculations in the proofs. Exact rationals and Arb real balls.

No sample data are loaded. Comparisons with balls mean separation of intervals.
The precision can be raised at the command line, e.g. check_math.py 320.
"""
from fractions import Fraction as F
import sys
from flint import arb, ctx


def A(x):
    f = F(x)
    return arb(f.numerator)/f.denominator


def recorded(name, value):
    print(f'{name:45s}', value.str(24, radius=True) if isinstance(value,arb) else value)


def phi(x):
    return (-x/arb(2).sqrt()).erfc()/2


def switching():
    q, w = F('.9'), F('.1')
    h, f, p = F('.42'), F('.78'), F('1.2')
    a, l = F('.001'), F('.006')
    shock = 1/F(6000)
    delta = (p+f)*(1+a)*shock
    assert (a-h*a-delta)/l >= F('.01')
    assert (a-h*a+F('.75')*l+delta)/l <= F('.99')
    assert F('.01') <= (a-p*shock)/l <= (a+p*shock)/l <= F('.99')
    assert 1-(1-h)/F('1.09364') < F('.48')
    assert q + w*F('.99') == F('.999')
    assert F('1.4')*(w+F('.4')*F('.48')*q) < F('.4')
    assert h>F('.4')*f and F('1.61')*h < F('.75')
    for x,y,n,num,cap in [(F(1), F(0), 10,100232311,F('1.61')),
                          (h,f,9,46503807,F('.75'))]:
        bnd,forced = 0,0
        print('row',x,y,'step   first   second   maximum')
        for j in range(n+1):
            bnd=max(bnd,max(0,x)+forced)
            print(' ', j,x,y,bnd)
            if j==n:
                assert x<0 and y<0
            x,y,forced=q*x-w*y,q*(x+y),forced+w*max(0,x+y)
        assert bnd==F(num,62500000)<cap
    xmin=a-F('1.61')*l
    assert xmin==F('-.00866')
    dmax=l*F('.4')*F('1.61')
    assert dmax==F('.003864') and 1+xmin-l/w>0
    demand=1+a+dmax/w
    assert demand==F('1.03964')
    assert demand+q*l/w==F('1.09364')
    assert F('2.34')*(1+xmin)*(1-shock)-q*18*dmax/w>F('1.15')
    assert F('2.34')*(1+a)*(1+shock)<F('2.35')<F('3.6')*(1+xmin)*(1-shock)
    assert min(F('1.15'),F(18*29,300))/(1+shock)>demand
    print('all switching and feasibility inequalities verified')


def flows():
    q=A('.9')
    b=A('3.6')
    v=((54+26*b)/81).log()
    service=-q.log()/v
    gross=service*A('.58')/(1-A('10/27'))
    recorded('rolling service floor',service)
    recorded('rolling gross output floor',gross)
    assert service>A('.1755') and gross>A('.1617')
    # Intersection points, single-step inequality and slope bounds for V.
    lines=[(F(1),F(1,9)), (F(8,9), F(2,9)), (F(54,81),F(26,81))]
    for i,(a,h) in enumerate(lines):
        assert h>=a/9
        if i>0:
            aa,hh=lines[i-1]
            assert (aa-hh,aa/9+hh)==(a,h)
            x=(aa-a)/(h-hh)
            assert x==[0,1,F(9,4)][i]
            assert h/(a+h*x)<= [0,F('.2'),F('.232')][i]
            y=[0,F(9,4),F('3.6')][i]
            assert A(y*h/(a+h*y))>A(a+h*y).log()
    assert A('2.6')/A('1.4')<A('2.25')
    assert v/b>A('1/9')
    assert A('1.25').log()+A('.232')*(b-A('2.25'))<A('.21')*(b-1)<v
    assert A('.232')*(b-A('2.25'))<v
    I=A('6.5')*A('6/7')*q.log()**2
    T=-q.log()*A('.7833')**2
    assert I<A('.062')<A('.064')<T
    recorded('two-level cost I2',I)
    recorded('2 lambda sigma^2 at .7833',T)


def low_region():
    from math import ceil
    assert (1/F('2.6')+F('.1'))/F('.9') < 1
    assert (F('.36')*F('1.6')+F('.9'))/3 < F('.5')
    assert (F('.36')*F('3.6')+F('.9'))/3 == F('.732')
    for x,y in [(F('.5'),F('-.068')),(F('1.2'),F('-.054'))]:
        value=F('.732')-F('.36')*x-F('.56')+(F('.4')+x)/2
        assert value-F('.18')*x*(F('5.6')-x)/(F('.4')+x)==y
    u,y,g=F(15),F(4,10**10),F(81)
    bounds={6:('7.972','.0000033'),12:('4.237','.00138'),
            18:('2.267','.022'),22:('1.529','.056')}
    def upward(a):
        return F(ceil(a*10**15),10**15)
    print('day  upper bounds for plan, output (units of 1e-15) and surplus')
    for day in range(1,23):
        u,y,g=(upward(F('.9')*u+F('.36')*y),
               upward(y*max(F('1.26'),F('3.24')*u/(6+u/5))),
               F('.9')*max(0,g+F('.06')-6))
        print(day,u*10**15,y*10**15,g)
        assert y < F('.06')
        if day in bounds:
            cap_u,cap_y=map(F,bounds[day])
            assert u<=cap_u and y<=cap_y
    assert g==0 and max(u,F('3.6')*y)<F('1.6')
    assert F('3.6')*F('1.6')/6==F('.96')
    # One-sided expansion in a random pairing, upper bound at s/N=1/2.
    expr=arb(1).exp()*(10*arb(1).exp())**A('.1')*A('1.1')**6*A('.5')**A('4.9')
    recorded('pairing union bound base at 1/2',expr)
    assert expr < A('.25')
    print('whole-region contraction estimates verified')


def gain():
    U,s,b,r=F(300,29),F(39,29),F('3.6'),F('.9')
    # An individual benefit under unilateral action and loss under common action.
    initial_order=18
    assert b*U/(initial_order+s)<U
    receipt=F(initial_order,2*(6+initial_order))
    assert receipt==F(3,8) and initial_order*U/(6+initial_order+2*b*U)>1
    assert r*(s-1+receipt)<1 and 10*r*(s-1+receipt)<r*U
    H=5*s-6
    a=s*6/H
    share=s/(s+H)
    zstar=b*U/(s+a)
    level=(1/r-(s-1))/share
    assert initial_order>a>0
    assert (H,a,share,zstar,level)==(F(21,29),F(78,7),F(13,20),F(504,169),F(4000,3393))
    assert 1-r*(s-1)==F(20,29)
    harm=A((r*U+zstar/10)*F(20,29)*H/b)/(A(a).sqrt()+A(a+6).sqrt())**2
    recorded('per-unit harm upper bound',harm)
    assert harm<A('.024')
    m=3*s/b
    assert m==F(65,58) and F('1.2')*m<=6*s-6
    assert 6*b*U/18 <17
    for z in (17,50):
        assert 17*min(1,r*(s-U/z)) > r*U+F(z,10)
    sigma=A('.8')
    def S(y):
        return phi(-(A(y)/18).log()/sigma-sigma/2)
    v=F(17,6)
    assert v>s
    k=b*U/18
    assert k/s==F(20,13)
    u=A(k/v).log()/sigma+sigma/2
    EA=17+6*(A(k)*(sigma**2).exp()*phi(u+sigma)-A(v)*phi(u))
    assert EA<A('27.056')
    slope=-(-((A('27/18').log()/sigma+sigma/2)**2)/2).exp()/(27*sigma*(2*arb.pi()).sqrt())
    assert 18*(-3*sigma**2/2).exp()<17
    assert S(27)>A('.18224') and A('-.01225')<slope<A('-.01224')
    assert S(27)+23*slope<0
    a0=phi(-(2*A('20/13').log()).sqrt())
    fail=a0**6+6*a0**5*(1-a0)+15*a0**4*(1-a0)**2
    assert fail<A('.0108')
    assert F('.18224')-F('.01225')*F('.056')-F('.0108')>F('.17')
    recorded('upper bound on E A',EA)
    recorded('survival at 27',S(27))
    recorded('derivative of survival at 27',slope)
    recorded('probability fewer than three qualifying',fail)
    recorded('bound on gain event',S(27)+slope*(EA-27)-fail)
    recorded('fresh mark success',S(17))
    recorded('low seller event',1-S(level))
    assert S(17)>A('.37') and 1-S(level)<A('.00132')
    p,n,x,g=F('.17'),F('.37'),F('.00132'),m/10
    assert g*p*n-F('.024')*x>F('.007')
    M=1+A(x)*(A(84*F('.024')).exp()-1)-A(p)*(1-(1-A(n)*(1-A(-12*g).exp()))**7)
    assert M>0
    rate=-M.log()/7
    assert rate>A('.022')
    probability=A(F(1,2**125))+A(-750*F('.022')).exp()
    assert probability<A('.00000007')
    recorded('exponent using rounded probabilities',rate)
    recorded('failure bound at 750',probability)
    assert 16*(9*6*253+40*4)+2*(9*5*3+3)==221428<224000


if __name__=='__main__':
    assert __debug__
    ctx.prec=int(sys.argv[1]) if len(sys.argv)>1 else 192
    print('precision',ctx.prec,'bits')
    switching()
    flows()
    low_region()
    gain()
    print('verified')
