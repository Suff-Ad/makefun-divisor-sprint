import os
from math import gcd, isqrt, prod


def _sieve(limit):
    sv = bytearray(b"\x01") * (limit + 1)
    sv[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sv[i]:
            sv[i * i :: i] = b"\x00" * len(sv[i * i :: i])
    return [i for i in range(limit + 1) if sv[i]]


def _build_td(B, chunk_bits=8192, sub_bits=256):
    # Two-level trial division: chunk products (tested via prod % n, then
    # gcd), descending into sub-chunk products, then individual primes.
    chunks = []
    cur = []
    curbits = 0
    for p in _sieve(B):
        if curbits + p.bit_length() > chunk_bits:
            chunks.append(cur)
            cur = []
            curbits = 0
        cur.append(p)
        curbits += p.bit_length()
    if cur:
        chunks.append(cur)
    out = []
    for grp in chunks:
        subs = []
        s = []
        sb = 0
        for p in grp:
            if sb + p.bit_length() > sub_bits:
                subs.append((prod(s), s))
                s = []
                sb = 0
            s.append(p)
            sb += p.bit_length()
        if s:
            subs.append((prod(s), s))
        out.append((prod(grp), grp[0], subs))
    return out


def _jacobi(a, n):
    a %= n
    t = 1
    while a:
        while a & 1 == 0:
            a >>= 1
            r = n & 7
            if r == 3 or r == 5:
                t = -t
        a, n = n, a
        if (a & 3) == 3 and (n & 3) == 3:
            t = -t
        a %= n
    return t if n == 1 else 0


def _lucas_uv(Q, D, k, n):
    # (U_k, V_k, Q^k) mod n for Lucas sequences with P = 1.
    U = 1
    V = 1
    Qk = Q % n
    for bit in bin(k)[3:]:
        U = U * V % n
        V = (V * V - 2 * Qk) % n
        Qk = Qk * Qk % n
        if bit == "1":
            s = U + V
            if s >= n:
                s -= n
            if s & 1:
                s += n
            t = (D * U + V) % n
            if t & 1:
                t += n
            U = s >> 1
            V = t >> 1
            Qk = Qk * Q % n
    return U, V, Qk


def is_prime(n):
    # n is odd, not a perfect square, and has no prime factor <= TD bound.
    if n < 4759123141:
        d = n - 1
        s = (d & -d).bit_length() - 1
        d >>= s
        nm1 = n - 1
        for a in (2, 7, 61):
            x = pow(a, d, n)
            if x == 1 or x == nm1:
                continue
            for _ in range(s - 1):
                x = x * x % n
                if x == nm1:
                    break
            else:
                return False
        return True
    # Baillie-PSW: strong Miller-Rabin base 2, then strong Lucas test
    # with Selfridge parameters. No counterexample below 2^64.
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    x = pow(2, d, n)
    if x != 1 and x != n - 1:
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    D = 5
    while True:
        j = _jacobi(D, n)
        if j == -1:
            break
        if j == 0:
            return abs(D) == n
        D = -(D + 2) if D > 0 else -(D - 2)
    Q = (1 - D) // 4
    d = n + 1
    s = (d & -d).bit_length() - 1
    d >>= s
    U, V, Qk = _lucas_uv(Q, D, d, n)
    if U == 0 or V == 0:
        return True
    for _ in range(s - 1):
        V = (V * V - 2 * Qk) % n
        Qk = Qk * Qk % n
        if V == 0:
            return True
    return False


# Quadratic residues mod 256, for a cheap Fermat square filter.
_QR256 = frozenset((i * i) & 255 for i in range(256))


def _fermat(n, steps=128):
    # Limited Fermat search for a factor of odd composite n (not a square).
    a = isqrt(n) + 1
    qr = _QR256
    for _ in range(steps):
        b2 = a * a - n
        if (b2 & 255) in qr:
            b = isqrt(b2)
            if b * b == b2:
                return a - b
        a += 1
    return 0


def _rho_solo(n, c0=1):
    # Pollard-Brent, gcd batched every 128 steps; deterministic restarts
    # with the next polynomial constant on a closed cycle.
    _gcd = gcd
    c = c0
    while True:
        y = 2
        m = 128
        g = 1
        r = 1
        q = 1
        ys = 2
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = m if m < r - k else r - k
                i = 0
                while i + 4 <= lim:
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    i += 4
                while i < lim:
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    i += 1
                g = _gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = _gcd(x - ys, n)
        if g != n:
            return g
        c += 1


def _batch_rho(ns, max_bits=256, max_steps=300000):
    # Shared Pollard-Brent walk modulo N = prod(ns): the walk reduced
    # mod n_i is exactly n_i's solo walk, so one walk advances every
    # component; gcd(q, n_i) on a hit identifies the component.
    # Groups accumulate ns (largest first) up to max_bits total.
    # Returns {n: proper factor}; unresolved n are absent (solo fallback,
    # which starts at c=2 since the c=1 walk here already failed them).
    result = {}
    _gcd = gcd
    m = 128
    groups = []
    cur_g = []
    cur_bits = 0
    for n in ns:
        b = n.bit_length()
        if cur_g and cur_bits + b > max_bits:
            groups.append(cur_g)
            cur_g = []
            cur_bits = 0
        cur_g.append(n)
        cur_bits += b
    if cur_g:
        groups.append(cur_g)
    for alive0 in groups:
        alive = list(alive0)
        N = 1
        for n in alive:
            N *= n
        c = 1
        y = 2 % N
        r = 1
        steps = 0
        while alive and steps <= max_steps:
            x = y
            for _ in range(r):
                y = (y * y + c) % N
            steps += r
            k = 0
            while k < r and alive:
                ys = y
                lim = m if m < r - k else r - k
                q = 1
                for _ in range(lim):
                    y = (y * y + c) % N
                    q = q * (x - y) % N
                steps += lim
                if _gcd(q, N) > 1:
                    still = []
                    for n in alive:
                        g = _gcd(q, n)
                        if g == 1:
                            still.append(n)
                        elif g == n:
                            xi = x % n
                            ysi = ys % n
                            gg = 1
                            while gg == 1:
                                ysi = (ysi * ysi + c) % n
                                gg = _gcd(xi - ysi, n)
                            if gg != n:
                                result[n] = gg
                            # gg == n: closed cycle, leave for solo rho.
                        else:
                            result[n] = g
                    alive = still
                    if alive:
                        N = 1
                        for n in alive:
                            N *= n
                        y %= N
                        x %= N
                k += m
            r <<= 1
    return result


class Solver:
    def __init__(self, B):
        self.B = B
        self.td = _build_td(B)
        self.B2 = B * B

    def _td(self, x):
        fac = {}
        n = x
        for cprod, cmin, subs in self.td:
            if n == 1 or cmin * cmin > n:
                break
            if gcd(n, cprod % n) == 1:
                continue
            for sprod, sgrp in subs:
                if n == 1 or sgrp[0] * sgrp[0] > n:
                    break
                if gcd(n, sprod % n) == 1:
                    continue
                for p in sgrp:
                    if p * p > n:
                        break
                    if n % p == 0:
                        e = 0
                        while n % p == 0:
                            n //= p
                            e += 1
                        fac[p] = e
                        if n == 1:
                            break
        return n, fac

    def factor_all(self, xs):
        # Returns list of factor dicts, one per x.
        all_fac = []
        jobs = []  # (index, n, mult) needing rho
        pending = []  # (index, n, mult) to classify
        for i, x in enumerate(xs):
            n, fac = self._td(x)
            all_fac.append(fac)
            if n > 1:
                pending.append((i, n, 1))
        while pending or jobs:
            while pending:
                i, n, mult = pending.pop()
                self._classify(i, n, mult, all_fac, pending, jobs)
            if jobs:
                ns = sorted({n for _, n, _ in jobs}, reverse=True)
                found = _batch_rho(ns)
                rest = []
                for i, n, mult in jobs:
                    d = found.get(n)
                    if d is None:
                        d = _rho_solo(n, c0=2)
                    pending.append((i, d, mult))
                    pending.append((i, n // d, mult))
                jobs = rest
        return all_fac

    def _classify(self, i, n, mult, all_fac, pending, jobs):
        fac = all_fac[i]
        if n == 1:
            return
        if n < self.B2:
            # No prime factor <= B and n < B^2: n is prime.
            fac[n] = fac.get(n, 0) + mult
            return
        r = isqrt(n)
        if r * r == n:
            pending.append((i, r, mult * 2))
            return
        if is_prime(n):
            fac[n] = fac.get(n, 0) + mult
            return
        # Cube shortcut (p^3, p > B), then 5th power (p^5, B < p <= 2^12.4);
        # other prime powers reduce via the square/cube recursion or TD.
        r = round(n ** (1.0 / 3.0))
        while (r + 1) * (r + 1) * (r + 1) <= n:
            r += 1
        while r * r * r > n:
            r -= 1
        if r * r * r == n:
            pending.append((i, r, mult * 3))
            return
        r = round(n ** 0.2)
        while (r + 1) ** 5 <= n:
            r += 1
        while r**5 > n:
            r -= 1
        if r**5 == n:
            pending.append((i, r, mult * 5))
            return
        d = _fermat(n)
        if d:
            pending.append((i, d, mult))
            pending.append((i, n // d, mult))
            return
        jobs.append((i, n, mult))


def _sigma_from_fac(fac):
    s = 1
    for p, e in fac.items():
        s *= (pow(p, e + 1) - 1) // (p - 1)
    return s


def main():
    idir = "/input"
    odir = "/output"
    name = [f for f in os.listdir(idir) if f.endswith(".in")][0]
    with open(os.path.join(idir, name), "rb") as fh:
        vals = fh.read().split()
    count = int(vals[0])
    xs = list(map(int, vals[1 : 1 + count]))
    B = 10000 if count >= 16 else 1000
    solver = Solver(B)
    # Deduplicate: factor each distinct x once.
    uniq = list(dict.fromkeys(xs))
    facs = solver.factor_all(uniq)
    cache = {}
    for x, fac in zip(uniq, facs):
        cache[x] = _sigma_from_fac(fac)
    out = [str(cache[x]) for x in xs]
    os.makedirs(odir, exist_ok=True)
    with open(os.path.join(odir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
