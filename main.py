import os
from math import gcd, isqrt


def _sieve(limit):
    sv = bytearray(b"\x01") * (limit + 1)
    sv[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sv[i]:
            sv[i * i :: i] = b"\x00" * len(sv[i * i :: i])
    return [i for i in range(limit + 1) if sv[i]]


# Trial division by gcd against primorial chunks (each product < 2^62):
# one gcd per chunk replaces a modulo per prime when nothing divides n.
CHUNKS = []
_prod = 1
_grp = []
for _p in _sieve(1000):
    if _prod * _p >= (1 << 62):
        CHUNKS.append((_prod, _grp))
        _prod = 1
        _grp = []
    _prod *= _p
    _grp.append(_p)
if _grp:
    CHUNKS.append((_prod, _grp))


def _jacobi(a, n):
    a %= n
    t = 1
    while a:
        while a % 2 == 0:
            a //= 2
            r = n % 8
            if r == 3 or r == 5:
                t = -t
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            t = -t
        a %= n
    return t if n == 1 else 0


def _lucas_uv(P, Q, D, k, n):
    # (U_k, V_k, Q^k) mod n for Lucas sequences with parameters P, Q.
    U, V = 1, P % n
    Qk = Q % n
    for bit in bin(k)[3:]:
        U = U * V % n
        V = (V * V - 2 * Qk) % n
        Qk = Qk * Qk % n
        if bit == "1":
            U, V = (P * U + V) % n, (D * U + P * V) % n
            if U % 2:
                U += n
            if V % 2:
                V += n
            U //= 2
            V //= 2
            Qk = Qk * Q % n
    return U, V, Qk


def is_prime(n):
    # n is odd, not a perfect square, and has no prime factor < 1000.
    if n < 1018081:
        return True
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
    # Baillie-PSW: strong Miller-Rabin base 2, then strong Lucas test.
    # No counterexample exists below 2^64.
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
    U, V, Qk = _lucas_uv(1, Q, D, d, n)
    if U == 0 or V == 0:
        return True
    for _ in range(s - 1):
        V = (V * V - 2 * Qk) % n
        Qk = Qk * Qk % n
        if V == 0:
            return True
    return False


def rho(n):
    # Pollard-Brent, gcd batched every 128 steps; deterministic
    # restarts with the next polynomial constant on a closed cycle.
    _gcd = gcd
    c = 1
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
                for _ in range(lim):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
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


def sigma(x):
    fac = {}
    n = x
    for prod, grp in CHUNKS:
        if n == 1 or grp[0] * grp[0] > n:
            break
        if gcd(n, prod) > 1:
            for p in grp:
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
    if n > 1:
        stack = [(n, 1)]
        while stack:
            n, mult = stack.pop()
            if n == 1:
                continue
            if n < 1018081:
                fac[n] = fac.get(n, 0) + mult
                continue
            r = isqrt(n)
            if r * r == n:
                stack.append((r, mult * 2))
                continue
            if is_prime(n):
                fac[n] = fac.get(n, 0) + mult
                continue
            # Cube shortcut: p^3 with p > 1000 is the only odd prime
            # power above the trial-division bound that fits in 2^62.
            r = round(n ** (1.0 / 3.0))
            while (r + 1) * (r + 1) * (r + 1) <= n:
                r += 1
            while r * r * r > n:
                r -= 1
            if r * r * r == n:
                stack.append((r, mult * 3))
                continue
            d = rho(n)
            stack.append((d, mult))
            stack.append((n // d, mult))
    s = 1
    for p, e in fac.items():
        s *= (pow(p, e + 1) - 1) // (p - 1)
    return s


def main():
    idir = "/input"
    name = [f for f in os.listdir(idir) if f.endswith(".in")][0]
    with open(os.path.join(idir, name), "rb") as fh:
        vals = fh.read().split()
    count = int(vals[0])
    cache = {}
    out = []
    for tok in vals[1 : 1 + count]:
        x = int(tok)
        s = cache.get(x)
        if s is None:
            s = sigma(x)
            cache[x] = s
        out.append(str(s))
    os.makedirs("/output", exist_ok=True)
    with open(os.path.join("/output", name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
