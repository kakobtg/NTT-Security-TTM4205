import random

from ntt_bounds import Overflow, chk

Q = 8380417
N = 256
QINV = 58728449       # q^-1 mod 2^32
MONT = -4186625       # 2^32 mod q, centered

INT32 = (-(1 << 31), (1 << 31) - 1)
INT64 = (-(1 << 63), (1 << 63) - 1)


def i32(x):
    return chk(x, INT32, "int32")


def to_int32_wrap(x):
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x >= (1 << 31) else x


def montgomery_reduce(a):
    """Return a * 2^-32 mod q in (-q, q) for |a| <= 2^31 q (ref/reduce.c)."""
    chk(a, INT64, "montgomery input")
    t = to_int32_wrap(to_int32_wrap(a) * QINV)
    return i32((a - t * Q) >> 32)


def brv8(i):
    return int(f"{i:08b}"[::-1], 2)


def centered(x):
    x %= Q
    return x - Q if x > Q // 2 else x


ZETAS = [0] + [centered(MONT * pow(1753, brv8(i), Q)) for i in range(1, 256)]
assert ZETAS[1:3] == [25847, -2608894]


def ntt(a, layer_max=None):
    a = list(a)
    k = 0
    length = 128
    layer = 0
    while length > 0:
        for start in range(0, N, 2 * length):
            k += 1
            zeta = ZETAS[k]
            for j in range(start, start + length):
                t = montgomery_reduce(zeta * i32(a[j + length]))
                a[j + length] = i32(a[j] - t)
                a[j] = i32(a[j] + t)
        if layer_max is not None:
            layer_max[layer] = max(layer_max[layer], max(abs(x) for x in a))
        layer += 1
        length >>= 1
    return a


def invntt_tomont(a, layer_max=None):
    a = list(a)
    f = 41978  # mont^2 / 256
    k = 256
    length = 1
    layer = 0
    while length < N:
        for start in range(0, N, 2 * length):
            k -= 1
            zeta = -ZETAS[k]
            for j in range(start, start + length):
                t = a[j]
                a[j] = i32(t + a[j + length])
                a[j + length] = i32(t - a[j + length])
                a[j + length] = montgomery_reduce(zeta * a[j + length])
        if layer_max is not None:
            layer_max[layer] = max(layer_max[layer], max(abs(x) for x in a))
        layer += 1
        length <<= 1
    return [montgomery_reduce(f * x) for x in a]


def pointwise_montgomery(a, b):
    return [montgomery_reduce(x * y) for x, y in zip(a, b)]


def schoolbook_negacyclic(a, b):
    c = [0] * N
    for i in range(N):
        for j in range(N):
            if i + j < N:
                c[i + j] += a[i] * b[j]
            else:
                c[i + j - N] -= a[i] * b[j]
    return [x % Q for x in c]


def rand_poly(bound):
    return [random.randint(-bound, bound) for _ in range(N)]


def main():
    random.seed(4205)

    print("1) Correctness: NTT multiplication vs schoolbook (q = 8380417)")
    for trial in range(5):
        a, b = rand_poly(Q - 1), rand_poly(Q - 1)
        c = invntt_tomont(pointwise_montgomery(ntt(a), ntt(b)))
        assert [x % Q for x in c] == schoolbook_negacyclic(a, b), trial
    print("   5 random products agree.\n")

    print("2) Inverse NTT without reductions: max |coefficient| after each layer")
    rand_max = [0] * 8
    for _ in range(50):
        invntt_tomont(rand_poly(Q - 1), rand_max)
    struct_max = [0] * 8
    invntt_tomont([Q - 1] * N, struct_max)
    print("   layer   random (50)   structured [q-1]*256   bound 2^l q")
    for l in range(8):
        print(f"   {l + 1:>5}  {rand_max[l] / Q:>10.2f}q  {struct_max[l] / Q:>19.2f}q"
              f"  {1 << (l + 1):>10}q")
    margin = INT32[1] - N * (Q - 1)
    print(f"   worst case 256(q-1) = {N * (Q - 1)}, int32 max = {INT32[1]}")
    print(f"   margin = {margin} = {100 * margin / INT32[1]:.3f}% of the int32 range\n")

    print("3) Same inverse NTT with inputs in (-2q, 2q) instead of (-q, q)")
    hits = 0
    for _ in range(50):
        try:
            invntt_tomont(rand_poly(2 * Q - 1))
        except Overflow:
            hits += 1
    print(f"   random inputs: {hits}/50 overflow")
    try:
        invntt_tomont([2 * Q - 1] * N)
        print("   structured input [2q-1]*256: no overflow")
    except Overflow as e:
        print(f"   structured input [2q-1]*256: overflow -> {e}\n")

    print("4) How large may forward-NTT inputs be? Need B + 8q <= 2^31 - 1")
    b_max = INT32[1] - 8 * Q
    print(f"   B <= {b_max} = {b_max / Q:.1f}q")
    layer_max = [0] * 8
    for a in [rand_poly(Q - 1) for _ in range(50)] + [[Q - 1] * N]:
        ntt(a, layer_max)
    print(f"   observed after 8 layers for inputs in (-q, q): {layer_max[-1] / Q:.2f}q"
          f" (bound 9q)")


if __name__ == "__main__":
    main()
