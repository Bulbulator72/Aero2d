"""Generate a closed, rounded-tip NACA 0012 shell for the prototype."""
from math import cos, pi, sqrt
from pathlib import Path
from collections import Counter

n = 100
x = [(1-cos(pi*i/n))/2 for i in range(n+1)]
def thickness(t):
    return .6*(.2969*sqrt(t)-.1260*t-.3516*t**2+.2843*t**3-.1036*t**4)
outline = [(t, thickness(t) if 0<t<1 else 0) for t in x]
outline += [(t,-thickness(t)) for t in x[-2:0:-1]]
center=.45
from math import sin
fractions=[i*pi/24 for i in range(12)]
sections=[[(x,y,-.5) for x,y in outline]]
sections += [[(center+(x-center)*cos(a), y*cos(a), 1.8+.2*sin(a))
              for x,y in outline] for a in fractions]
triangles=[]
for i in range(len(outline)):
    j=(i+1)%len(outline)
    triangles.append(((center,0,-.5),sections[0][i],sections[0][j]))
    for lower,upper in zip(sections,sections[1:]):
        a,b=lower[i],lower[j]
        c,d=upper[i],upper[j]
        triangles += [(a,c,b),(b,c,d)]
    triangles.append((sections[-1][i],(center,0,2.),sections[-1][j]))
edges=Counter(tuple(sorted((f[i],f[(i+1)%3]))) for f in triangles for i in range(3))
assert set(edges.values())=={2}
out=Path(__file__).parent/'case/constant/triSurface/wing.stl'
out.parent.mkdir(parents=True, exist_ok=True)
with out.open('w',encoding='ascii') as f:
    f.write('solid wing\n')
    for a,b,c in triangles:
        u=[b[i]-a[i] for i in range(3)]
        v=[c[i]-a[i] for i in range(3)]
        w=[u[(i+1)%3]*v[(i+2)%3]-u[(i+2)%3]*v[(i+1)%3] for i in range(3)]
        norm=sqrt(sum(e*e for e in w))
        f.write(' facet normal '+' '.join(str(q/norm) for q in w)+'\n  outer loop\n')
        for xyz in (a,b,c):
            f.write('   vertex '+' '.join(f'{t:.12g}' for t in xyz)+'\n')
        f.write('  endloop\n endfacet\n')
    f.write('endsolid wing\n')
