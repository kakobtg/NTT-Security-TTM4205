import random

Q = 3329
N = 256
QINV = -3327          # q^-1 mod 2^16, signed
MONT = -1044          # 2^16 mod q, centered
BARRETT_V = ((1 << 26) + Q // 2) // Q   # 20159

INT16 = (-(1 << 15), (1 << 15) - 1)
INT32 = (-(1 << 31), (1 << 31) - 1)


class Overflow(Exception):
    pass


def chk(x, rng, what):
    if not rng[0] <= x <= rng[1]:
        raise Overflow(f"{what}: {x} does not fit")
    return x


def i16(x):
    return chk(x, INT16, "int16")


def to_int16_wrap(x):
    """Truncate to the low 16 bits, as (int16_t) does."""
    x &= 0xFFFF
    return x - (1 << 16) if x >= (1 << 15) else x


def montgomery_reduce(a):
    chk(a, INT32, "montgomery input")
    t = to_int16_wrap(a * QINV)
    return i16((a - t * Q) >> 16)


def barrett_reduce(a):
    i16(a)
    t = (BARRETT_V * a + (1 << 25)) >> 26
    return i16(a - t * Q)


def fqmul(a, b):
    return montgomery_reduce(i16(a) * i16(b))


def brv7(i):
    return int(f"{i:07b}"[::-1], 2)


def centered(x):
    x %= Q
    return x - Q if x > Q // 2 else x


# zetas[i] = MONT * 17^brv7(i) mod q, as generated in the reference code
ZETAS = [centered(MONT * pow(17, brv7(i), Q)) for i in range(128)]
assert ZETAS[:2] == [-1044, -758]


def ntt(r, layer_max=None):
    r = list(r)
    k = 1
    length = 128
    layer = 0
    while length >= 2:
        for start in range(0, N, 2 * length):
            zeta = ZETAS[k]
            k += 1
            for j in range(start, start + length):
                t = fqmul(zeta, r[j + length])
                r[j + length] = i16(r[j] - t)
                r[j] = i16(r[j] + t)
        if layer_max is not None:
            layer_max[layer] = max(layer_max[layer], max(abs(x) for x in r))
        layer += 1
        length >>= 1
    return r


def invntt_tomont(r, reduce_in_loop=True):
    r = list(r)
    f = 1441  # mont^2 / 128
    k = 127
    length = 2
    while length <= 128:
        for start in range(0, N, 2 * length):
            zeta = ZETAS[k]
            k -= 1
            for j in range(start, start + length):
                t = r[j]
                s = i16(t + r[j + length])
                r[j] = barrett_reduce(s) if reduce_in_loop else s
                r[j + length] = i16(r[j + length] - t)
                r[j + length] = fqmul(zeta, r[j + length])
        length <<= 1
    return [fqmul(x, f) for x in r]


def basemul(a, b, zeta):
    r0 = fqmul(fqmul(a[1], b[1]), zeta) + fqmul(a[0], b[0])
    r1 = fqmul(a[0], b[1]) + fqmul(a[1], b[0])
    return [i16(r0), i16(r1)]


def poly_basemul_montgomery(a, b):
    r = [0] * N
    for i in range(N // 4):
        z = ZETAS[64 + i]
        r[4 * i:4 * i + 2] = basemul(a[4 * i:4 * i + 2], b[4 * i:4 * i + 2], z)
        r[4 * i + 2:4 * i + 4] = basemul(a[4 * i + 2:4 * i + 4], b[4 * i + 2:4 * i + 4], -z)
    return r


def poly_ntt(a, layer_max=None):
    return [barrett_reduce(x) for x in ntt(a, layer_max)]


def schoolbook_negacyclic(a, b):
    c = [0] * N
    for i in range(N):
        for j in range(N):
            if i + j < N:
                c[i + j] += a[i] * b[j]
            else:
                c[i + j - N] -= a[i] * b[j]
    return [x % Q for x in c]


def ntt_mul(a, b, layer_max=None, reduce_in_loop=True):
    c = poly_basemul_montgomery(poly_ntt(a, layer_max), poly_ntt(b, layer_max))
    return [x % Q for x in invntt_tomont(c, reduce_in_loop)]


def rand_poly(bound):
    return [random.randint(-bound, bound) for _ in range(N)]



def main():
    random.seed(4205)

    print("1) Correctness: NTT multiplication vs schoolbook")
    for trial in range(20):
        a, b = rand_poly(Q - 1), rand_poly(Q - 1)
        assert ntt_mul(a, b) == schoolbook_negacyclic(a, b), trial
    print("   20 random products agree.\n")

    print("2) Lazy reduction: max |coefficient| after each forward-NTT layer")
    layer_max = [0] * 7
    inputs = [rand_poly(Q - 1) for _ in range(200)]
    inputs += [[Q - 1] * N, [-(Q - 1)] * N]
    for a in inputs:
        ntt(a, layer_max)
    print("   layer  observed  bound (l+1)q  in units of q")
    for l, m in enumerate(layer_max):
        print(f"   {l + 1:>5}  {m:>8}  {(l + 2) * Q:>12}  {m / Q:>6.2f}q")
    print(f"   int16 max = {INT16[1]} = {INT16[1] / Q:.2f}q. Worst case is far above"
          f" what random inputs reach.\n")

    print("3a) Remove the Barrett reduction inside the inverse NTT")
    hits = 0
    for _ in range(50):
        try:
            ntt_mul(rand_poly(Q - 1), rand_poly(Q - 1), reduce_in_loop=False)
        except Overflow:
            hits += 1
    print(f"   random inputs: {hits}/50 products overflow")
    try:
        invntt_tomont([Q - 1] * N, reduce_in_loop=False)
        print("   structured input: no overflow")
    except Overflow as e:
        print(f"   structured input [q-1]*256: overflow -> {e}")
    print("   => random tests catch this bug only some of the time; worst-case analysis is needed.\n")

    print("3b) How large may forward-NTT inputs be? Need B + 7q <= 2^15 - 1")
    b_max = INT16[1] - 7 * Q
    print(f"   B <= {b_max} = {b_max / Q:.2f}q: at most 2 reduced polynomials"
          f" may be added before the NTT without a reduction.\n")
    
    print("3c) Sharper bound: |t| <= |zeta*x|/2^16 + q/2")
    zmax = max(abs(z) for z in ZETAS)
    def safe(B):
        for _ in range(7):
            B += (zmax * B) // (1 << 16) + Q // 2 + 1
        return B <= INT16[1]
    b = max(b for b in range(INT16[1] + 1) if safe(b))
    print(f"   B <= {b} = {b / Q:.2f}q is provably safe\n")

    print("4) KyberSlash fix in poly_tomsg: (2t + q/2) / q  vs  ((2t + 1665) * 80635) >> 28")
    bad = [t for t in range(Q)
           if (((2 * t + Q // 2) // Q) & 1) != ((((2 * t + 1665) * 80635) >> 28) & 1)]
    print(f"   mismatches over all t in [0, q): {len(bad)}\n")

    print("5) Barrett reduction over every int16_t input")
    bad = [a for a in range(INT16[0], INT16[1] + 1)
           if not (barrett_reduce(a) % Q == a % Q and
                   -(Q - 1) // 2 <= barrett_reduce(a) <= (Q - 1) // 2)]
    print(f"   inputs without a centred result: {len(bad)} of {1 << 16}")


if __name__ == "__main__":
    main()
