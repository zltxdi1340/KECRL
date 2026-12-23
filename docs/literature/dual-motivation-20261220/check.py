"""Two choices, one follow-up test. Exact arithmetic for an illustrative decision only."""
from fractions import Fraction as F
from itertools import product

def calculate(competence, q, information, weight=1):
    # Only a valid, discriminating test can resolve this binary question.
    return [weight*c + p*information for c, p in zip(competence, q, strict=True)]

def main():
    c = (F(3, 5), F(4, 5))
    low, high = F(1, 5), F(7, 10)
    rows = []
    for case, q, information, expected in [
        ("A helps", (high, low), 1, 0),
        ("B helps", (low, high), 1, 1),
        ("direct access", (1, 1), 1, 1),
        ("no question", (low, low), 0, 1),
    ]:
        v = calculate(c, q, information)
        assert v[expected] > v[1-expected]
        print(case, *map(str, v), "choice", "AB"[expected])
        rows.append(v)
    # Best fixed choice from identical marginals in the two mirrored cases.
    informed = sum(max(row) for row in rows[:2])/2
    blind = max(sum(col)/2 for col in zip(*rows[:2]))
    assert (informed, blind) == (F(7, 5), F(5, 4))
    print("informed", informed, "best fixed", blind, "gap", informed-blind)
    n = 0
    for a,b,p,r,i,w in product(range(4), repeat=6):
        va, vb = calculate((F(a,3), F(b,3)), (F(p,3), F(r,3)), F(i,3), F(w,3))
        assert (va>vb) == ((p-r)*i > (b-a)*w)
        assert (va==vb) == ((p-r)*i == (b-a)*w)
        n += 1
    print("identity checks", n)
if __name__ == "__main__":
    main()
