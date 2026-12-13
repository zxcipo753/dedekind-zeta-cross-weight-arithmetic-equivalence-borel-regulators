#!/usr/bin/env python3
"""Finite certificates for higher regulator determinants. Standard library only.

Run with no argument or --mode primary for character calculations.
--mode independent derives rational packets in the centre of the group algebra
and computes signed double-coset determinants. Standard output is canonical JSON.
No test here decides a period conjecture or certifies a numerical zeta value.
"""
import argparse
import ast
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path


def check(test, note):
    if not test:
        raise ArithmeticError(note)


def exact(x, y):
    q, r = divmod(x, y)
    check(r == 0, "inexact division")
    return q


def unit(n, i):
    return [int(i == j) for j in range(n)]


def primitive(v):
    d = 0
    for x in v:
        d = math.gcd(d, x)
    if not d:
        return list(v)
    if next(x for x in v if x) < 0:
        d = -d
    return [exact(x, d) for x in v]


def transpose(a):
    return list(map(list, zip(*a)))


def gaussian(rows, n):
    """RREF over the rationals, returned in primitive integral rows."""
    a = [list(map(Fraction, row)) for row in rows]
    k, piv = 0, []
    for j in range(n):
        p = next((i for i in range(k, len(a)) if a[i][j]), None)
        if p is None:
            continue
        a[k], a[p] = a[p], a[k]
        inv = Fraction(1, a[k][j])
        a[k] = [x * inv for x in a[k]]
        for i, row in enumerate(a):
            if i != k and row[j]:
                a[i] = [x - row[j] * y for x, y in zip(row, a[k])]
        piv.append(j)
        k += 1
    out = []
    for row in a[:k]:
        den = math.prod(x.denominator for x in row)
        out.append(primitive([int(x * den) for x in row]))
    return out, piv


def integral(rows, n):
    """Fraction-free Gauss-Jordan elimination with Bareiss exact divisions."""
    a = [list(row) for row in rows]
    k, piv, last = 0, [], 1
    for j in range(n):
        p = next((i for i in range(k, len(a)) if a[i][j]), None)
        if p is None:
            continue
        a[k], a[p] = a[p], a[k]
        t = a[k][j]
        for i, row in enumerate(a):
            if i != k:
                a[i] = [exact(t * x - row[j] * y, last) for x, y in zip(row, a[k])]
        last = t
        piv.append(j)
        k += 1
    return [primitive(v) for v in a[:k]], piv


def det(a):
    a = [row[:] for row in a]
    last = sign = 1
    for j in range(len(a)):
        p = next((i for i in range(j, len(a)) if a[i][j]), None)
        if p is None:
            return 0
        if p != j:
            a[p], a[j] = a[j], a[p]
            sign = -sign
        top = a[j]
        t = top[j]
        for row in a[j + 1:]:
            y = row[j]
            for k in range(j + 1, len(a)):
                row[k] = exact(row[k] * t - y * top[k], last)
        last = t
    return sign * last


def rank(a):
    return len(integral(a, len(a[0]) if a else 0)[1])


def kernel(rows, n):
    rr, piv = integral(rows, n)
    for j in range(n):
        if j in piv:
            continue
        d = math.prod(row[k] for k, row in zip(piv, rr))
        v = [0] * n
        v[j] = d
        for k, row in zip(piv, rr):
            v[k] = -row[j] * exact(d, row[k])
        yield primitive(v)


def unimodular(rows, n):
    """Row Hermite reduction. Operations preserve the integral row lattice."""
    a = [list(r) for r in rows]
    pos = 0
    for j in range(n):
        if pos == len(a):
            break
        for i in range(pos + 1, len(a)):
            while a[i][j]:
                q = a[pos][j] // a[i][j]
                a[pos], a[i] = a[i], [x - q*y for x, y in zip(a[pos], a[i])]
        if not a[pos][j]:
            continue
        if a[pos][j] < 0:
            a[pos] = [-x for x in a[pos]]
        for i in range(pos):
            q = a[i][j] // a[pos][j]
            a[i] = [x - q*y for x, y in zip(a[i], a[pos])]
        pos += 1
    return a, pos


def relations(rows, primary):
    """Canonical Z-kernel. First compare the rational annihilator independently."""
    n = len(rows)
    rr, piv = (gaussian if primary else integral)(transpose(rows), n)
    aug = [v + unit(n, j) for j, v in enumerate(rows)]
    m = len(rows[0])
    h, k = unimodular(aug, m)
    check(k == len(piv), "Hermite rank")
    rel, size = unimodular([v[m:] for v in h[k:]], n)
    check(size == n - k, "kernel dimension")
    for u in rel:
        check(all(sum(x*y for x, y in zip(u, v)) == 0 for v in rr), "kernel")
    return {"rank": k, "relations": rel}


def comp(a, b):
    return tuple(a[x] for x in b)


def sign(a):
    return (-1) ** sum(x > y for j, x in enumerate(a) for y in a[j+1:])


def make_group(name):
    if name in ("S3", "S4", "A4", "A5"):
        return [p for p in itertools.permutations(range(int(name[1])))
                if name[0] == "S" or sign(p) == 1], comp
    if name.startswith("C2"):
        return list(range(1 << int(name[-1]))), int.__xor__
    if name in ("D4", "Q8"):
        def product(x, y):
            i, a = divmod(x, 2)
            j, b = divmod(y, 2)
            shift = 2*a*b if name == "Q8" else 0
            return 2*((i + (-1)**a*j + shift) % 4) + (a ^ b)
        return list(range(8)), product
    if name == "GL3(2)":
        ps = []
        for x, y, z in itertools.permutations(range(1, 8), 3):
            if x ^ y != z:
                ps.append((0, x, y, x ^ y, z, x ^ z, y ^ z, x ^ y ^ z))
        return ps, comp
    check(name == "Aff8", "group name")
    return list(itertools.product((1, 3, 5, 7), range(8))), (
        lambda x, y: ((x[0]*y[0]) % 8, (x[0]*y[1]+x[1]) % 8))


class Group:
    def __init__(self, name):
        self.name = name
        self.el, mul = make_group(name)
        self.n = len(self.el)
        self.G = range(self.n)
        self.idx = {g: i for i, g in enumerate(self.el)}
        self.t = t = [[self.idx[mul(x, y)] for y in self.el] for x in self.el]
        check(t[0] == list(self.G) and all(sorted(row) == t[0] for row in t), "Latin")
        self.inv = [a.index(0) for a in t]
        check(all(t[y][x] == 0 for x, y in enumerate(self.inv)), "inverse")
        self.conj = [[t[row[g]][self.inv[i]] for g in self.G] for i, row in enumerate(t)]
        self.cycles = []
        for g in self.G:
            x, xs = g, {0}
            while x:
                xs.add(x)
                x = t[x][g]
            self.cycles.append(frozenset(xs))
        self.orders = list(map(len, self.cycles))
        self.classes = sorted(set(tuple(sorted({a[g] for a in self.conj})) for g in self.G))
        self.reps = [c[0] for c in self.classes]
        self.cid = {x: i for i, c in enumerate(self.classes) for x in c}
        self.cs = [x for x in self.reps if self.orders[x] <= 2]
        self.subgroups()

    def subgroups(self):
        # Every subgroup is obtained by adjoining a cyclic subgroup to a smaller one.
        t = self.t
        cyclic = {}
        for g, a in enumerate(self.cycles):
            cyclic.setdefault(a, g)
        queue = [frozenset([0])]
        gen = {queue[0]: ()}
        for h in queue:
            if len(h) == self.n:
                continue
            used = set(h)
            for x in cyclic.values():
                if x in used:
                    continue
                used.update(t[y][x] for y in h)
                a = set(h)
                q = list(h)
                s = gen[h] + (x,)
                for y in q:
                    for z in s:
                        u = t[y][z]
                        if u not in a:
                            a.add(u)
                            q.append(u)
                b = frozenset(a)
                if b not in gen:
                    gen[b] = s
                    queue.append(b)
        self.hs = []
        self.hid = {}
        for h in sorted(gen, key=lambda a: (-len(a), sorted(a))):
            if h not in self.hid:
                for row in self.conj:
                    self.hid[frozenset(row[x] for x in h)] = len(self.hs)
                self.hs.append(sorted(h))
        check(set(self.hid) == set(gen), "subgroup conjugacy")
        self.cyclic = [i for i, h in enumerate(self.hs) if frozenset(h) in cyclic]

    def cosets(self, h):
        seen = set()
        r = []
        for g in self.G:
            if g not in seen:
                r.append(g)
                seen.update(self.t[g][x] for x in h)
        return r

    def fixed(self, h):
        # Actual permutation on left cosets.
        h = set(h)
        return [sum(self.conj[self.inv[x]][g] in h for x in self.cosets(h))
                for g in self.reps]


# Primary mode uses Z[w] with w*w=w+k. Nonrational characters occur in pairs.
def mulq(x, y, k):
    a, b = x
    c, d = y
    return a*c + k*b*d, a*d + b*c + b*d


def bar(x):
    return x[0]+x[1], -x[1]


def qsum(xs):
    a = b = 0
    for x, y in xs:
        a += x
        b += y
    return a, b


def asq(a):
    return a if isinstance(a, tuple) else (a, 0)


def characters(g):
    name, el = g.name, g.el
    one = [1]*g.n
    k = {"A4": -1, "A5": 1, "GL3(2)": -2}.get(name, 0)
    rows = [one]
    if name.startswith("C2"):
        rows = [[(-1)**bin(x & y).count("1") for x in el] for y in el]
    elif name in ("D4", "Q8"):
        rows = [[(-1)**(a*(x//2)+b*(x%2)) for x in el]
                for a, b in itertools.product(range(2), repeat=2)]
        rows.append([2, 0, 0, 0, -2, 0, 0, 0])
    elif name == "Aff8":
        rows = []
        # Little groups of frequencies 0,4,2,1. Translation sums are Ramanujan sums.
        for f in (0, 4, 2, 1):
            st = [u for u in (1, 3, 5, 7) if (u*f-f) % 8 == 0]
            for mask in range(len(st)):
                row = []
                for u, v in el:
                    ram = {0: 1, 4: (-1)**v, 2: (2, 0, -2, 0)[v%4],
                           1: 4*(int(v == 0)-int(v == 4))}[f]
                    row.append(0 if u not in st else
                               ram * (-1)**bin(mask & st.index(u)).count("1"))
                rows.append(row)
    elif name in ("S3", "S4"):
        s = list(map(sign, el))
        std = [sum(i == x for i, x in enumerate(p))-1 for p in el]
        rows += [s, std]
        if name == "S4":
            rows += [[x*y for x, y in zip(std, s)],
                     [{1: 2, 2: 0, 3: -1, 4: 0}[o] if a < 0 or o != 2 else 2
                      for a, o in zip(s, g.orders)]]
    else:
        if name == "A4":
            m, special = 3, (1, 1)
            rows.append([{1: 3, 2: -1, 3: 0}[o] for o in g.orders])
        elif name == "A5":
            m, special = 5, (3, -1)
            rows += [[{1: 4, 2: 0, 3: 1, 5: -1}[o] for o in g.orders],
                     [{1: 5, 2: 1, 3: -1, 5: 0}[o] for o in g.orders]]
        else:
            m, special = 7, (3, -1)
            rows += [[d[o] for o in g.orders] for d in
                     ({1: 6, 2: 2, 3: 0, 4: 0, 7: -1},
                      {1: 7, 2: -1, 3: 1, 4: -1, 7: 0},
                      {1: 8, 2: 0, 3: -1, 4: 0, 7: 1})]
        left = g.cid[g.orders.index(m)]
        v = [(0 if m == 5 else -1, 1) if g.cid[x] == left else
             (1 if m == 5 else 0, -1) if o == m else
             {1: special[0], 2: special[1], 3: 0, 4: 1}[o]
             for x, o in enumerate(g.orders)]
        rows.extend([v, [bar(asq(x)) for x in v]])
    chars = [[asq(x) for x in r] for r in rows]
    check(len(chars) == len(g.classes), "table width")
    for a in chars:
        check(all(a[x] == a[g.classes[g.cid[x]][0]] for x in g.G), "class value")
        for b in chars:
            z = qsum(mulq(a[x], b[g.inv[x]], k) for x in g.G)
            check(z == (g.n * int(a is b), 0), "orthogonality")
    return chars, k


def packet(g, tr, size, degree):
    """A Galois orbit of complex characters, encoded by its integral trace."""
    mult = [exact(sum(tr[x] for x in h), size*len(h)) for h in g.hs]
    fs = exact(sum(tr[g.t[x][x]] for x in g.G), g.n*size)
    check(min(mult) >= 0 and fs in (-1, 0, 1), "multiplicity or indicator")
    return {"trace": [tr[x] for x in g.reps], "degree": degree, "orbit": size,
            "FS": fs, "m": mult}


def primary_packets(g):
    chars, k = characters(g)
    out, data = [], {}
    for a in chars:
        if next((b for x, b in a if b), 0) < 0:
            continue
        size = 2 if any(b for x, b in a) else 1
        tr = [2*x+y if size == 2 else x for x, y in a]
        p = packet(g, tr, size, a[0][0])
        for h, m in zip(g.hs, p["m"]):
            check(qsum(a[x] for x in h) == (m * len(h), 0), "fixed space")
        out.append(p)
        data[tuple(p["trace"])] = a, k
    return sorted(out, key=lambda a: a["trace"]), data


def centre(g):
    """Split rational power-class sums simultaneously, without a character table.

    On the power-fused centre all central eigenvalues are rational integers.
    On the full centre the rank of multiplication by a primitive rational
    central idempotent counts its complex simple summands.
    """
    fusion = sorted(set(tuple(sorted({row[y] for row in g.conj
                                      for y in g.cycles[x] if g.orders[y] == g.orders[x]}))
                        for x in g.reps))
    where = {x: j for j, a in enumerate(fusion) for x in a}
    n = len(fusion)
    check(n == len(g.cyclic), "power classes")
    blocks = [[]]
    for a in fusion[1:]:
        matrix = []
        for b in fusion:
            row = [0]*n
            for x in a:
                row[where[g.t[g.inv[x]][b[0]]]] += 1
            matrix.append(row)
        old, blocks = blocks, []
        for eq in old:
            if len(eq) == n-1:
                blocks.append(eq)
                continue
            for lam in range(-len(a), len(a)+1):
                added = [[v - lam*int(i == j) for j, v in enumerate(r)]
                         for i, r in enumerate(matrix)]
                basis = integral(eq + added, n)[0]
                if len(basis) < n:
                    blocks.append(basis)
        check(sum(n-len(b) for b in blocks) == n, "split centre")
        if len(blocks) == n:
            break
    check(len(blocks) == n, "primitive lines")
    out = []
    for eq in blocks:
        v, = kernel(eq, n)
        f = [v[where[x]] for x in g.G]
        mat = [[sum(f[g.t[y][g.inv[x]]] for x in cl) for cl in g.classes] for y in g.reps]
        size = rank(mat)
        square = exact(g.n*f[0]*f[0], size * sum(x*x for x in f))
        deg = math.isqrt(square)
        check(deg*deg == square and size > 0, "Artin-Wedderburn degree")
        out.append(packet(g, [exact(size*deg*x, f[0]) for x in f], size, deg))
    return sorted(out, key=lambda a: a["trace"])


def sparse_product(g, a, b):
    z = {}
    for x, u in a.items():
        for y, v in b.items():
            w = g.t[x][y]
            z[w] = z.get(w, 0) + u*v
    return {w: v for w, v in z.items() if v}


def sample(g, c, s):
    # Integral in the corner, with positive definite Hermitian part on its support.
    e = {0: 1}
    e[c] = e.get(c, 0)+s
    q = {0: 29}
    for i, a in enumerate((1, -2, 3, 4, -5, 6)):
        x = 1 + ((3*i*i + 11*i + 7) % (g.n-1))
        q[x] = q.get(x, 0)+a
    return sparse_product(g, sparse_product(g, e, q), e)


def char_det(g, a, k, d, op):
    """Newton identities for the d nonzero eigenvalues in a complex irrep."""
    powers = {0: 1}
    traces = []
    coeff = [(1, 0)]
    for j in range(1, d+1):
        powers = sparse_product(g, powers, op)
        traces.append(qsum((a[x][0]*v, a[x][1]*v) for x, v in powers.items()))
        m, n = qsum(mulq(coeff[-i], tr, k) for i, tr in enumerate(traces, 1))
        coeff.append((exact(-m, j), exact(-n, j)))
    u, v = [(-1)**d*x for x in coeff[-1]]
    return u, v


def signed(g, h, c, s):
    """Basis vectors are column coefficient lists on signed H-G-<c> orbits."""
    mark, reps = {}, []
    for x in g.G:
        if x in mark:
            continue
        plus = {g.t[y][x] for y in h}
        minus = {g.t[y][c] for y in plus}
        if s < 0 and plus & minus:
            for y in plus | minus:
                mark[y] = (0, 0)
            continue
        for y in plus:
            mark[y] = (len(reps), 1)
        for y in minus:
            mark[y] = (len(reps), s)
        reps.append(x)
    return reps, mark


def direct_det(g, h, c, s, op):
    reps, mark = signed(g, h, c, s)
    mat = []
    for z in reps:
        row = [0]*len(reps)
        for x, v in op.items():
            k, u = mark[g.t[z][g.inv[x]]]
            if u:
                row[k] += u*v
        mat.append(row)
    return det(mat)


def root(x, d):
    check(x >= 1 and d > 0, "positive integral power")
    if d == 1:
        return x
    a, b = 0, 1 << ((x.bit_length()+d-1)//d)
    while a + 1 < b:
        mid = (a+b)//2
        if mid**d <= x:
            a = mid
        else:
            b = mid
    check(a**d == x, "integer root of determinant")
    return a


def recover(m, y):
    """Recover orbit products from actual determinants by integer row operations."""
    n = len(m)
    b = len(m[0])
    rr, piv = integral([row + unit(n, i) for i, row in enumerate(m)], b)
    check(piv == list(range(b)), "cyclic columns span")
    out = []
    for j, row in enumerate(rr):
        numer = math.prod(v**a for a, v in zip(row[b:], y) if a > 0)
        denom = math.prod(v**(-a) for a, v in zip(row[b:], y) if a < 0)
        out.append(root(exact(numer, denom), row[j]))
    return out


def projection(g, c, s):
    reps, mark = signed(g, [0], c, s)
    a = []
    for x in reps:
        v = unit(len(reps), mark[x][0])
        j, u = mark[g.t[c][x]]
        v[j] += s*u
        a.append(v)
    # This is twice the projection. Each row has at most two entries.
    for row in a:
        b = [0]*len(a)
        for i, v in enumerate(row):
            if v:
                b = [x+v*y for x, y in zip(b, a[i])]
        check(b == [2*x for x in row], "idempotent")
    # Signed orbit count without dense elimination for the large regular case.
    b = sum(row[j] == 2 for j, row in enumerate(a))
    b += exact(sum(row[j] == 1 for j, row in enumerate(a)), 2)
    if len(a) <= 32:
        check(rank(a) == b, "projection rank")
    return b


def column_d(g, p, c, s):
    return exact(p["degree"] + s*exact(p["trace"][g.cid[c]], p["orbit"]), 2)


def fixed_restricted(g, perm, c, s):
    # Restriction to the right ideal generated by 1+s*c, evaluated on G.
    return [[v[g.cid[x]] + s*v[g.cid[g.t[c][x]]] for x in g.G] for v in perm]


def analyze(g, primary):
    if primary:
        ps, tables = primary_packets(g)
    else:
        ps = centre(g)
    check(sum(p["orbit"]*p["degree"]**2 for p in ps) == g.n, "regular dimension")
    check(sum(p["orbit"] for p in ps) == len(g.classes), "complex blocks")
    m = transpose([p["m"] for p in ps])
    perm = [[sum(a*p["trace"][j] for p, a in zip(ps, v)) for j in range(len(g.classes))]
            for v in m]
    if not primary:
        check(perm == [g.fixed(h) for h in g.hs], "permutation character")
    whole = relations(m if primary else perm, primary)
    check(whole["rank"] == len(g.cyclic), "cyclic Brauer rank")
    summary = {"order": g.n, "class_reps": g.reps, "class_sizes": list(map(len, g.classes)),
               "elements": g.el, "subgroups": len(g.hid), "representatives": g.hs,
               "cyclic": g.cyclic, "packets": ps, "permutation": perm, "full": whole,
               "cases": []}
    for c in g.cs:
        case = {"c": c}
        all_rows = [[] for h in g.hs]
        for s, label in [(-1, "even"), (1, "odd")]:
            d = [column_d(g, p, c, s) for p in ps]
            active = [j for j, v in enumerate(d) if v]
            rows = [[v[j] for j in active] for v in m]
            tests = rows if primary else fixed_restricted(g, perm, c, s)
            info = relations(tests, primary)
            for y, x in zip(all_rows, tests):
                y.extend(x)
            ds = [sum(a*b*p["orbit"] for a, b, p in zip(v, d, ps)) for v in m]
            sig = [exact(v[0]+s*v[g.cid[c]], 2) for v in perm]
            check(ds == sig, "archimedean rank")
            dim = sum(x*x*p["orbit"] for x, p in zip(d, ps))
            count = 0 if c == 0 and s == -1 else len(signed(g, [0, c], c, 1)[0])
            check(projection(g, c, s) == dim == count, "bi-projection")
            check(info["rank"] == len(active), "active cyclic rank")
            check(rank([rows[j] for j in g.cyclic]) == len(active), "cyclic rows")
            op = sample(g, c, s)
            if primary:
                blocks, norms = [], []
                for j in active:
                    p = ps[j]
                    a, k = tables[tuple(p["trace"])]
                    val = char_det(g, a, k, d[j], op)
                    blocks.append([val] if p["orbit"] == 1 else [val, bar(val)])
                    norm = val if p["orbit"] == 1 else mulq(val, bar(val), k)
                    check(norm[1] == 0, "norm rationality")
                    norms.append(norm[0])
                y = [math.prod(u**a for u, a in zip(norms, v)) for v in rows]
            else:
                check(ds == [len(signed(g, h, c, s)[0]) for h in g.hs], "signed orbits")
                y = [direct_det(g, h, c, s, op) for h in g.hs]
                norms = recover(rows, y)
                blocks = []
                for j, norm in zip(active, norms):
                    if ps[j]["orbit"] == 1:
                        blocks.append([(norm, 0)])
                    else:
                        blocks.append(split_pair(g, ps[j], d[j], op, norm))
            check(all(u > 0 and u == math.prod(b**a for b, a in zip(norms, v))
                      for u, v in zip(y, rows)), "block determinants")
            for rel in info["relations"]:
                check(math.prod(u**a for u, a in zip(y, rel) if a > 0) ==
                      math.prod(u**(-a) for u, a in zip(y, rel) if a < 0), "binomial")
            info.update({"d": d, "active": active, "bi": dim, "K": ds,
                         "block_norms": norms, "block_dets": blocks, "determinants": y})
            case[label] = info
        check(all(a + b == p["degree"] for a, b, p in
                  zip(case["even"]["d"], case["odd"]["d"], ps)), "parity split")
        check(relations(all_rows, primary) == whole, "two-weight character kernel")
        case["product_rank"] = whole["rank"]
        case["separate_rank"] = case["even"]["rank"] + case["odd"]["rank"]
        summary["cases"].append(case)
    return summary


def split_pair(g, p, d, op, norm):
    """In this test set every nonsingleton packet is the unique split pair.

    Character difference is supported on two classes interchanged by powering.
    Orthogonality determines its square. Recover individual determinants by
    exterior traces, separately checking the signed-coset norm.
    """
    check(p["orbit"] == 2 and 1 <= d <= 3, "pair size")
    out = [j for j, x in enumerate(g.reps) if
           any(g.cid[y] != j and g.orders[y] == g.orders[x] for y in g.cycles[x])]
    u, v = out
    check(len(g.classes[u]) == len(g.classes[v]), "paired classes")
    disc = exact(g.n, len(g.classes[u])) * (-1 if p["FS"] == 0 else 1)
    k = exact(disc-1, 4)
    def tr(a):
        total = sum(p["trace"][g.cid[x]]*t for x, t in a.items())
        diff = sum((int(g.cid[x] == u)-int(g.cid[x] == v))*t for x, t in a.items())
        return exact(total-diff, 2), diff
    t = z = tr(op)
    if d > 1:
        sq = sparse_product(g, op, op)
        t2 = tr(sq)
        a = mulq(t, t, k)
        if d == 2:
            z = tuple(exact(x-y, 2) for x, y in zip(a, t2))
        else:
            z = tuple(exact(x-3*y+2*b, 6) for x, y, b in
                      zip(mulq(a, t, k), mulq(t2, t, k), tr(sparse_product(g, sq, op))))
    check(mulq(z, bar(z), k) == (norm, 0), "split norm")
    return [z, bar(z)]



def rempoly(a, b, p):
    # Descending coefficients, with a monic divisor when p is zero.
    a = a[:]
    while a and not a[0]:
        a.pop(0)
    while len(a) >= len(b):
        q = a[0]*pow(b[0], p-2, p) if p else a[0]
        for j, u in enumerate(b):
            a[j] -= q*u
            if p:
                a[j] %= p
        while a and not a[0]:
            a.pop(0)
    return a


def septic(primary):
    """The line-sum resolvent of X^7-7X+3, in two different models."""
    f = [1, 0, 0, 0, 0, 0, -7, 3]
    z = [1, 0, 0, 14, 0, -42, -21, 9]
    factors = {2: [f], 13: [[1, -2], [1, 1, 2], [1, 1, 1, 5, -4]],
               17: [[1, -7], [1, 3, 8, 1], [1, 4, -5, 2]]}
    for p, fac in factors.items():
        check(len(set(tuple(a) for a in fac)) == len(fac) and
              sum(len(a)-1 for a in fac) == 7, "factor degrees")
        for b in fac:
            check(not rempoly(f, b, p), "factor division")
            for j in range(1, (len(b)-1)//2 + 1):
                check(all(rempoly(b, [1]+list(v), p)
                          for v in itertools.product(range(p), repeat=j)), "factor irreducible")
    power = [35]
    if primary:
        # Inclusion-exclusion on ordered triples of distinct roots.
        h = [7, 0, 0, 0, 0, 0, 42, -21]
        for n in range(8, 36):
            h.append(7*h[n-6]-3*h[n-7])
        for n in range(1, 36):
            full = sum(math.comb(n, j)*h[j]*sum(math.comb(n-j, k)*h[k]*h[n-j-k]
                       for k in range(n-j+1)) for j in range(n+1))
            repeated = sum(math.comb(n, j)*(2**j)*h[j]*h[n-j] for j in range(n+1))
            power.append(exact(full-3*repeated+2*3**n*h[n], 6))
    else:
        # Additive action of the companion operator on the third exterior power.
        wedge = list(itertools.combinations(range(7), 3))
        edges = []
        for i, triple in enumerate(wedge):
            for j, u in enumerate(triple):
                for v, a in ([(u+1, 1)] if u < 6 else [(0, -3), (1, 7)]):
                    if v not in triple:
                        b = triple[:j]+(v,)+triple[j+1:]
                        edges.append((wedge.index(tuple(sorted(b))), i, a*sign(b)))
        mat = [unit(35, j) for j in range(35)]
        for n in range(1, 36):
            nxt = [[0]*35 for j in range(35)]
            for i, j, t in edges:
                nxt[i] = [x+t*y for x, y in zip(nxt[i], mat[j])]
            power.append(sum(row[i] for i, row in enumerate(nxt)))
            mat = nxt
    r = [1]
    for n in range(1, 36):
        r.append(exact(-sum(r[n-j]*power[j] for j in range(1, n+1)), n))
    # Divide by the monic line polynomial, retaining zero coefficients.
    residual = r[:]
    quotient = []
    for i in range(len(r)-len(z)+1):
        q = residual[i]
        quotient.append(q)
        for j, coeff in enumerate(z):
            residual[i+j] -= q*coeff
    check(not any(residual), "septic resolvent divisor")
    printed = (1, 0, 0, -14, 0, 42, -63, 897, -1176, 588, -10668, 14700, -51345, 62538,
               -179421, 293706, -487452, 760116, -956137, 1472415, -1497363, 1674299,
               -1568784, 1154832, -876624, -7056, 110880, -4032, -3456)
    check(tuple(quotient) == printed, "septic quotient in descending order")
    a, b = [x % 5 for x in r], [((35-j)*x) % 5 for j, x in enumerate(r[:-1])]
    while b and b[0] == 0:
        b.pop(0)
    while b:
        a, b = b, rempoly(a, b, 5)
    check(len(a) == 1, "distinct triple sums")
    # Orbit hypergraphs under a 7-cycle. Either Fano or the doubled-pair graph is a cycle.
    edgesets = set()
    for u in itertools.combinations(range(7), 3):
        edgesets.add(tuple(sorted(tuple(sorted((x+j) % 7 for x in u)) for j in range(7))))
    fano = 0
    for edges in edgesets:
        counts = {u: sum(set(u) <= set(t) for t in edges)
                  for u in itertools.combinations(range(7), 2)}
        if set(counts.values()) == {1}:
            fano += 1
        else:
            double = [u for u in counts if counts[u] == 2]
            check(len(double) == 7 and len({min(y-x, 7+x-y) for x, y in double}) == 1,
                  "cycle obstruction")
    check((len(edgesets), fano) == (5, 2), "Fano alternatives")
    return {"point": f, "line": z, "triple_sums": r, "quotient": quotient,
            "modular_factors": {str(p): v for p, v in factors.items()},
            "cyclic_systems": len(edgesets), "fano": fano}



def perlis(g, info):
    if g.name == "GL3(2)":
        # Stabilize a point, respectively the plane spanned by 1 and 2.
        h = [j for j, x in enumerate(g.el) if x[1] == 1]
        k = [j for j, x in enumerate(g.el) if max(x[1:4]) < 4]
        degree = 7
    else:
        h = [j for j, (a, b) in enumerate(g.el) if not b]
        k = [j for j, (a, b) in enumerate(g.el) if b == 4*int(a in (3, 5))]
        degree = 8
        # On zeta_8 + zeta_8^(-1), the two frequencies +/-3 give the
        # negative of the sum at +/-1. Encode a minus sign as exponent 4.
        def sqrt_two_sign(a):
            return 0 if {a, (-a) % 8} == {1, 7} else 4
        check([j for j, (a, b) in enumerate(g.el)
               if (b+sqrt_two_sign(a)) % 8 == 0] == k, "octic radicand stabilizer")
        check(3*2**4 == 48 and all(any((b+t*(1-a)) % 8 == 0 for t in range(8))
                                   for a, b in (g.el[j] for j in k)), "octic translation")
    i, j = [g.hid[frozenset(u)] for u in (h, k)]
    check(i != j and g.n == len(h)*degree == len(k)*degree, "Gassmann indices")
    check(all({v[x] for x in h} != set(k) for v in g.conj), "nonconjugacy")
    for u in (h, k):
        check(set.intersection(*({v[x] for x in u} for v in g.conj)) == {0}, "core")
    counts = [[len(set(a) & set(u)) for a in g.classes] for u in (h, k)]
    perm = [g.fixed(u) for u in (h, k)]
    check(counts[0] == counts[1] and perm[0] == perm[1] and rank(perm) == 1, "Gassmann")
    for p in info["packets"]:
        check(p["m"][i] == p["m"][j], "Perlis exponents")
    for case in info["cases"]:
        for parity in ("even", "odd"):
            y = case[parity]["determinants"]
            check(y[i] == y[j], "Perlis determinants")
    return {"H": h, "K": k, "degree": degree, "indices": [i, j], "counts": counts,
            "permutation": perm, "rank": rank(perm)}


def allowed(r, kind, d, signature):
    if r < 3 or d < 1:
        return False
    if kind == "inner":
        return r % 2 == 1 and d == 1 and signature is None
    return kind == "quadratic" and signature == ((2, d-1) if r % 2 else (2*d-2, 1))


def volume_family(g, data, primary):
    # Splitting field of t^4-2. Elements are r^a s^b with s conjugation.
    # alpha>0, r(alpha)=i alpha, s(alpha)=alpha.
    c = 1
    case, = [w for w in data["cases"] if w["c"] == c]
    fields = {"Q": list(range(8)), "sqrt2": [0, 1, 4, 5], "i": [0, 2, 4, 6],
              "sqrt-2": [0, 3, 4, 7], "alpha": [0, 1], "i*alpha": [0, 5]}
    ids = {k: g.hid[frozenset(v)] for k, v in fields.items()}
    def signature(name):
        v = data["permutation"][ids[name]]
        a = v[g.cid[c]]
        return a, exact(v[0]-a, 2)
    out, total = [], []
    for r in (3, 4, 5):
        parity = "odd" if r % 2 else "even"
        sg = (-1)**(r-1)
        z = case[parity]
        pairs = ([("Q", None), ("Q", "sqrt2"), ("sqrt2", "alpha")] if r % 2 else
                 [("Q", "i"), ("Q", "sqrt-2"), ("sqrt2", "i*alpha")])
        rows, records = [], []
        for base, ext in pairs + pairs[-1:]:
            i = ids[base]
            j = ids[ext] if ext else i
            d, t = signature(base)
            sig = signature(ext) if ext else None
            check(t == 0 and allowed(r, "quadratic" if ext else "inner", d, sig), "form")
            if ext:
                check(set(fields[ext]) < set(fields[base]), "field inclusion")
            row = [p["m"][j]-int(bool(ext))*p["m"][i] for p in data["packets"]]
            char = [x-int(bool(ext))*y for x, y in zip(data["permutation"][j],
                                                       data["permutation"][i])]
            check(sum(a*a for a in row) == 1 and min(row) == 0, "one constituent")
            check(sum(x*x*len(cl) for x, cl in zip(char, g.classes)) == g.n, "simple")
            check(sum(a*b for a, b in zip(row, z["d"])) == 1, "distinguished line")
            v = [row[x] for x in z["active"]]
            if not primary:
                v = fixed_restricted(g, [char], c, sg)[0]
            euler = sum(2*u*d for u in range(1, r))
            arch = -r*r*d
            # Recover the special-value exponents from the two field
            # signatures before comparing with the predicted cancellation.
            def zeta_power(idx):
                return r*(data["permutation"][idx][0]-z["K"][idx])
            last = zeta_power(j) - int(bool(ext))*zeta_power(i)
            check(last == r*(d-1), "inner or outer special-value power")
            exponent = r+arch+euler+last
            check(exponent == 0 and z["K"][j]-int(bool(ext))*z["K"][i] == 1, "pi ledger")
            records.append({"base": base, "extension": ext, "signature": sig,
                            "pi_terms": [r, arch, euler, last], "m": row, "character": char})
            rows.append(v)
            total.append([a if u == r else 0 for u in (3, 4, 5) for a in v])
        rel = relations(rows, primary)
        check(rel == {"rank": 3, "relations": [[0, 0, 1, -1]]}, "family rank")
        out.append({"dimension": 2*r-1, "data": records, "kernel": rel})
    cross = relations(total, primary)
    check(cross["rank"] == 9, "cross dimension")
    return {"subgroups": fields, "families": out, "combined": cross}


# Fixed independently of the predicates so omissions and renamings fail.
EXPECTED_CONTROLS = (
    "A5 conjugate columns raise rational rank",
    "A5 real character implies rational",
    "Schur index divides regular exponent twice",
    "Tate translation alters even projection",
    "Tate translation alters odd projection",
    "accept every cyclic triple system",
    "add individual ranks for products",
    "all dihedral involutions conjugate",
    "all embeddings free",
    "allow 3D under higher volume formula",
    "allow compact real outer places for inner type",
    "allow even-rank inner group",
    "allow totally real quadratic for 7D over Q",
    "allow trialitarian D4",
    "alter a line-sum resolvent constant",
    "both parities disjoint",
    "comparison times inverse differs from identity",
    "conjugation central in S3",
    "count a degree twice after taking invariants",
    "count cubic triality as quadratic",
    "count two covers twice",
    "discard the trivial summand in odd weight",
    "distinguish Perlis octics by splitting",
    "distinguish Perlis septics by products",
    "drop a cubic copy in the Brauer identity",
    "drop nonreal A4 conjugate block",
    "dual parity swap preserves real even rank",
    "duplicate transitive rows are independent",
    "even detects real trivial constituent",
    "even separates all totally real fields",
    "fake sign induced from identity",
    "forget curvature conversion",
    "identify Fano point and plane stabilizers up to conjugacy",
    "incorrect Tate twist of inverse comparison",
    "incorrect even projection",
    "incorrect inverse comparison on the dual",
    "incorrect left translation of twisted entry",
    "incorrect odd projection",
    "incorrect real scalars in weights two through five",
    "inner Euler factor cancels",
    "integral basis from arbitrary independent multiples",
    "merge different weights into one variable",
    "merge equal characters across 5D and 9D",
    "multiplicity size is determinant exponent",
    "negative eigenvectors discarded by real conjugation",
    "nonidempotent sign projection",
    "octic complement has fixed point",
    "odd cubic has only its complex row",
    "odd distinguishes imaginary quadratic from Q",
    "odd loses a totally real column",
    "one entry per extension survives",
    "one-motive weight difference four",
    "opposite left character has same spherical dimension",
    "point roots are the line sums",
    "put pi power n times field degree on noncritical values",
    "quaternionic simple has real type",
    "rank two for odd proportional characters",
    "replace left by right averaging on the cyclic module",
    "right symmetry implies left symmetry",
    "same order implies Gassmann",
    "singleton odd equality is full Brauer",
    "square dimension of K is commutant",
    "swap odd signature at degree three",
    "symmetric quartic involutions interchangeable",
    "three-cycle admissible conjugation",
    "unhalved projection fixes its image",
    "unpaired Betti lifts give exact conjugation",
    "use field sum for outer factor",
    "use two odd weights for detection",
    "zero by zero determinant is zero",
)


def controls(groups, gs, pairs, volumes):
    """Each predicate states a wrong alternative on explicit input."""
    out = []
    def reject(name, wrong):
        check(not wrong and name not in out, name)
        out.append(name)
    g = gs["S3"]
    ex = groups["S3"]
    real, mix = ex["cases"]
    ev, odd = mix["even"], mix["odd"]
    c = mix["c"]
    m = transpose([p["m"] for p in ex["packets"]])
    def select(rows, cols):
        return [[v[j] for j in cols] for v in rows]
    ee, oo = [select(m, v["active"]) for v in (ev, odd)]
    reject("even separates all totally real fields", real["even"]["rank"] > 0)
    reject("fake sign induced from identity", len(real["even"]["active"]) > 0)
    reject("zero by zero determinant is zero", det([]) == 0)
    reject("odd loses a totally real column", real["odd"]["rank"] != ex["full"]["rank"])
    reject("odd distinguishes imaginary quadratic from Q", rank(oo[:2]) == 2)
    reject("even detects real trivial constituent", ee[0] != [0]*len(ee[0]))
    reject("odd cubic has only its complex row", odd["K"][2] == ev["K"][2])
    reject("dual parity swap preserves real even rank", real["odd"]["K"][3] == 0)
    reject("both parities disjoint", not set(ev["active"]) & set(odd["active"]))
    reject("use two odd weights for detection", rank([v+v for v in oo]) == rank(m))
    reject("merge different weights into one variable",
           rank([v+v for v in oo]) == rank([v+[0]*len(v) for v in oo]+[[0]*len(v)+v for v in oo]))
    reject("add individual ranks for products", mix["product_rank"] == mix["separate_rank"])
    reject("one entry per extension survives", ev["bi"] == ev["K"][-1])
    reject("square dimension of K is commutant", odd["bi"] == odd["K"][-1]**2)
    reject("multiplicity size is determinant exponent",
           ev["block_norms"][0]*ev["block_norms"][1] == ev["determinants"][-1])
    reject("count a degree twice after taking invariants",
           ev["block_norms"][1]**2 == ev["determinants"][2])
    reject("discard the trivial summand in odd weight", oo[0] == [0]*len(oo[0]))
    reject("drop a cubic copy in the Brauer identity",
           all(sum(x*y for x, y in zip([2, -1, -1, 1], v)) == 0 for v in transpose(m)))
    reject("singleton odd equality is full Brauer", m[0] == m[1])
    reject("duplicate transitive rows are independent", rank([m[2], m[2]]) == 2)
    reject("integral basis from arbitrary independent multiples",
           ex["full"]["relations"] == [[4, -2, -4, 2]])
    reject("rank two for odd proportional characters",
           rank([m[0], [2*x for x in m[0]]]) == 2)
    # Coordinates in Q[i], with T^n along the real axis for even n.
    def plus(a, b):
        return tuple(x+y for x, y in zip(a, b))
    def scale(q, a):
        return tuple(q*x for x in a)
    def conj(a):
        return a[0], -a[1]
    def project(a, s):
        return scale(Fraction(1, 2), plus(a, scale(s, conj(a))))
    a = (11, 17)
    p_even, p_odd = project(a, -1), project(a, 1)
    reject("incorrect even projection", p_even != (0, 17))
    reject("incorrect odd projection", p_odd != (11, 0))
    reject("nonidempotent sign projection",
           project(p_even, -1) != p_even or project(p_odd, 1) != p_odd)
    reject("Tate translation alters even projection", project((20, 17), -1) != p_even)
    reject("Tate translation alters odd projection", project((11, 22), 1) != p_odd)
    unpaired = plus(conj(a), (6, 0))
    reject("unpaired Betti lifts give exact conjugation",
           scale(Fraction(1, 2), plus(a, scale(-1, unpaired))) == p_even)
    reject("unhalved projection fixes its image",
           plus(p_odd, conj(p_odd)) == p_odd or plus(p_even, scale(-1, conj(p_even))) == p_even)
    # Multiply by i^(1-n) via n-1 exact quarter turns.
    scalars = []
    for n in range(2, 6):
        x, y = project(a, (-1)**(n-1))
        for _ in range(n-1):
            x, y = y, -x
        check(y == 0, "real projected scalar")
        scalars.append(x)
    reject("incorrect real scalars in weights two through five", scalars != [17, -11, -17, 11])

    def product(left, right):
        return [[sum(x*y for x, y in zip(row, col)) for col in zip(*right)] for row in left]
    alpha, t, u = 11, -9, 2
    identity = [[1, 0], [0, 1]]
    C = [[t, alpha], [0, 1]]
    P = [[Fraction(1, t), Fraction(-alpha, t)], [0, 1]]
    reject("comparison times inverse differs from identity", product(C, P) != identity)
    twisted = [[t*x for x in row] for row in P]
    reject("incorrect Tate twist of inverse comparison", twisted != [[1, -11], [0, -9]])
    dual = transpose(C)
    reject("incorrect inverse comparison on the dual",
           dual != [[-9, 0], [11, 1]] or product(transpose(P), dual) != identity)
    translated = product([[1, u], [0, 1]], twisted)
    reject("incorrect left translation of twisted entry",
           u == 0 or translated[0][1] != -alpha+t*u or translated[0][1] != -29)
    reject("one-motive weight difference four", -4 in {i-j for i in range(-2, 1)
                                                         for j in range(-2, 1)})
    x = g.orders.index(3)
    reject("three-cycle admissible conjugation", g.t[x][x] == 0)
    reject("conjugation central in S3", g.t[c][x] == g.t[x][c])
    reject("all embeddings free", ev["K"][-1] == g.n)
    reject("right symmetry implies left symmetry",
           all(g.t[c][u] in (u, g.t[u][c]) for u in g.G))
    rep, mark = signed(g, [0], c, -1)
    witness = [mark[z][1]*int(mark[z][0] == mark[x][0]) for z in g.G]
    reject("replace left by right averaging on the cyclic module",
           [witness[z]-witness[g.t[c][z]] for z in g.G] ==
           [witness[z]-witness[g.t[z][c]] for z in g.G])
    reject("opposite left character has same spherical dimension",
           sum(x*y for x, y in zip(ev["d"], odd["d"])) == ev["bi"])
    reject("negative eigenvectors discarded by real conjugation",
           projection(g, c, -1) == 0)
    reject("distinguish Perlis septics by products", pairs["GL3(2)"]["rank"] == 2)
    reject("identify Fano point and plane stabilizers up to conjugacy",
           len(set(pairs["GL3(2)"]["indices"])) == 1)
    reject("distinguish Perlis octics by splitting", rank(pairs["Aff8"]["permutation"]) == 2)
    reject("octic complement has fixed point", any(
        all((u*z+b) % 8 == z for u, b in (gs["Aff8"].el[j] for j in pairs["Aff8"]["K"]))
        for z in range(8)))
    d = groups["D4"]
    reject("same order implies Gassmann", rank(d["permutation"][1:3]) == 1)
    reject("all dihedral involutions conjugate", len(d["cases"]) == 2)
    reject("symmetric quartic involutions interchangeable",
           groups["S4"]["cases"][1]["odd"]["d"] == groups["S4"]["cases"][2]["odd"]["d"])
    reject("quaternionic simple has real type", groups["Q8"]["packets"][-1]["FS"] == 1)
    reject("Schur index divides regular exponent twice",
           groups["Q8"]["packets"][-1]["m"][-1] == 1)
    reject("drop nonreal A4 conjugate block", groups["A4"]["cases"][0]["odd"]["bi"] ==
           sum(p["degree"]**2 for p in groups["A4"]["packets"]))
    reject("A5 real character implies rational", all(p["orbit"] == 1 for p in groups["A5"]["packets"]))
    reject("A5 conjugate columns raise rational rank", groups["A5"]["full"]["rank"] == 5)
    reject("allow 3D under higher volume formula", allowed(2, "quadratic", 1, (0, 1)))
    reject("allow trialitarian D4", allowed(4, "triality", 2, (2, 1)))
    reject("allow even-rank inner group", allowed(4, "inner", 1, None))
    reject("allow compact real outer places for inner type", allowed(3, "inner", 2, None))
    reject("swap odd signature at degree three", allowed(5, "quadratic", 3, (4, 1)))
    reject("allow totally real quadratic for 7D over Q", allowed(4, "quadratic", 1, (2, 0)))
    reject("count cubic triality as quadratic", allowed(4, "quadratic", 1, (1, 1)))
    f, h, w = volumes["families"]
    reject("inner Euler factor cancels", not any(f["data"][0]["m"]))
    reject("forget curvature conversion", sum(h["data"][2]["pi_terms"][1:]) == 0)
    reject("put pi power n times field degree on noncritical values",
           sum(f["data"][1]["pi_terms"][:3])+3 == 0)
    reject("use field sum for outer factor", sum(h["data"][2]["m"]) == 3)
    reject("count two covers twice", w["kernel"]["rank"] == len(w["data"]))
    reject("merge equal characters across 5D and 9D",
           rank([rec["m"] for group in (f, h, w) for rec in group["data"]])
           == volumes["combined"]["rank"])
    septic_data = pairs["GL3(2)"]["fields"]
    broken = septic_data["line"][:]
    broken[-1] += 1
    reject("alter a line-sum resolvent constant", not rempoly(septic_data["triple_sums"], broken, 0))
    reject("point roots are the line sums", not rempoly(septic_data["triple_sums"],
                                                         septic_data["point"], 0))
    reject("accept every cyclic triple system", septic_data["cyclic_systems"] == septic_data["fano"])
    out.sort()
    check(tuple(out) == EXPECTED_CONTROLS, "control inventory")
    return out


def audit():
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    white = {"argparse", "ast", "hashlib", "itertools", "json", "math", "fractions", "pathlib"}
    bad = {"eval", "exec", "compile", "__import__", "float", "complex", "exit", "quit"}
    stats = dict.fromkeys(("float", "div", "assert", "try", "forbidden"), 0)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            stats["float"] += 1
        if isinstance(node, ast.Div):
            stats["div"] += 1
        if isinstance(node, ast.Assert):
            stats["assert"] += 1
        if isinstance(node, ast.Try):
            stats["try"] += 1
        if isinstance(node, ast.Import):
            stats["forbidden"] += sum(u.name not in white for u in node.names)
        if isinstance(node, ast.ImportFrom):
            stats["forbidden"] += int(node.module not in white or node.level != 0)
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            stats["forbidden"] += int(name in bad)
    check(not any(stats.values()), "source audit")
    return stats


def canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def run(primary):
    stats = audit()
    sizes = {"S3": (6, 6, 2), "C2^2": (4, 5, 4), "C2^3": (8, 16, 8),
             "D4": (8, 10, 4), "A4": (12, 10, 2), "Q8": (8, 6, 2), "S4": (24, 30, 3),
             "A5": (60, 59, 2), "GL3(2)": (168, 179, 2), "Aff8": (32, 58, 6)}
    gs = {name: Group(name) for name in sizes}
    groups = {}
    for name, g in gs.items():
        check((g.n, len(g.hid), len(g.cs)) == sizes[name], "enumeration")
        groups[name] = analyze(g, primary)
    check(groups["S3"]["full"]["relations"] == [[2, -1, -2, 1]], "Artin identity")
    pairs = {name: perlis(gs[name], groups[name]) for name in ("GL3(2)", "Aff8")}
    pairs["GL3(2)"]["fields"] = septic(primary)
    vols = volume_family(gs["D4"], groups["D4"], primary)
    neg = controls(groups, gs, pairs, vols)
    payload = {"ast": stats, "groups": groups, "perlis": pairs, "volumes": vols,
               "controls": neg, "control_count": len(neg),
               "involution_classes_including_identity": sum(len(g.cs) for g in gs.values()),
               "quadratic_w_squared_minus_w": {"A4": -1, "A5": 1, "GL3(2)": -2}}
    return {"status": "PASS", "payload": payload,
            "payload_sha256": hashlib.sha256(canonical(payload).encode("ascii")).hexdigest()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("primary", "independent"), default="primary")
    print(canonical(run(cli.parse_args().mode == "primary")))
