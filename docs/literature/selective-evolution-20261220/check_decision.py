"""A binary decision example, not an experiment in KECRL. Uses only the standard library."""
from fractions import Fraction as F
from itertools import product

def compare(p0, p1, allow0, allow1, H, c):
    assert H > 0 and 0 <= c < H and sum(p0)==sum(p1)==1
    assert all(x>=0 for x in (*p0,*p1))
    choices = [[None]+([0] if a else [])+([1] if b else [])
               for a,b in zip(allow0,allow1)]
    def value(policy):
        return (H-c)*sum((x+y)/4 if m is None else (x if m==0 else y)/2
                          for x,y,m in zip(p0,p1,policy))
    actual = max(map(value,product(*choices)))
    tv = sum(abs(x-y) for x,y in zip(p0,p1))/2
    usable = sum(max(x-y,0)*a+max(y-x,0)*b for x,y,a,b
                 in zip(p0,p1,allow0,allow1))/2
    predicted = (H-c)*(1+usable)/2
    assert 0 <= usable <= tv <= 1 and predicted == actual
    assert (actual > F(H,2)) == (usable > F(c,H-c))
    return actual, usable

if __name__ == '__main__':
    count=0
    grids=[(F(i,4),F(j,4),F(4-i-j,4)) for i in range(5) for j in range(5-i)]
    for p0,p1,mask,c in product(grids,grids,product([0,1],repeat=6),[0,2,4,7]):
        compare(p0,p1,mask[:3],mask[3:],8,c)
        count+=1
    print('Exact policy enumeration checks:',count)
    for q in (F(1,4),F(4,5)):
        noise=F(1,10)
        a,b=q*(1-noise),q*noise
        for rights in ((1,1),(1,0)):
            u,g=compare([a,b,1-q],[b,a,1-q],[rights[0],0,0],[0,rights[1],0],8,2)
            print('reach',q,'rights',rights,'Gamma',g,'value',u,'gain',u-4)
