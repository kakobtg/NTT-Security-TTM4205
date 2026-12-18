import csv
import math
import random
from collections import Counter

from ntt_bounds import N, Q, ZETAS, barrett_reduce, fqmul, invntt_tomont, ntt

LAYER_LENGTHS = [128, 64, 32, 16, 8, 4, 2]
BUTTERFLIES_PER_LAYER = N // 2


class Rng:
    def __init__(self):
        self.bits = 0

    def getbits(self, k):
        self.bits += k
        return random.getrandbits(k)

    def below(self, n):
        """Uniform integer in [0, n) by rejection sampling."""
        if n <= 1:
            return 0
        k = (n - 1).bit_length()
        while True:
            x = self.getbits(k)
            if x < n:
                return x


def layer_butterflies(length):
    return [(start // (2 * length), j)
            for start in range(0, N, 2 * length)
            for j in range(start, start + length)]



def order_fixed(rng):
    return list(range(BUTTERFLIES_PER_LAYER))


def order_full(rng):
    p = list(range(BUTTERFLIES_PER_LAYER))
    for i in range(len(p) - 1, 0, -1):  # Fisher-Yates
        j = rng.below(i + 1)
        p[i], p[j] = p[j], p[i]
    return p


def order_blocks(block):
    def order(rng):
        blocks = list(range(BUTTERFLIES_PER_LAYER // block))
        for i in range(len(blocks) - 1, 0, -1):
            j = rng.below(i + 1)
            blocks[i], blocks[j] = blocks[j], blocks[i]
        return [b * block + o for b in blocks for o in range(block)]
    return order


def order_random_start(rng):
    s = rng.below(BUTTERFLIES_PER_LAYER)
    return [(s + i) % BUTTERFLIES_PER_LAYER for i in range(BUTTERFLIES_PER_LAYER)]



ORDERS = {
    "fixed order": (order_fixed, 0.0, 0, 0),
    "full shuffle": (order_full, math.log2(math.factorial(128)), 128, 0),
    "16 blocks of 8": (order_blocks(8), math.log2(math.factorial(16)), 16, 0),
    "8 blocks of 16": (order_blocks(16), math.log2(math.factorial(8)), 8, 0),
    "random start": (order_random_start, math.log2(128), 0, 128),
}


def ntt_counted(a, cnt, order="fixed order", rng=None):
    order, _, loads, adds = ORDERS[order]
    r = list(a)
    k = 1
    for length in LAYER_LENGTHS:
        bfs = layer_butterflies(length)
        perm = order(rng)
        cnt["index loads"] += loads
        cnt["add/sub"] += adds
        for idx in perm:
            block, j = bfs[idx]
            zeta = ZETAS[k + block]
            cnt["table loads"] += 1
            t = fqmul(zeta, r[j + length])
            cnt["mults"] += 1
            r[j + length] = r[j] - t
            r[j] = r[j] + t
            cnt["add/sub"] += 2
        k += N // (2 * length)
    return r


def invntt_counted(a, cnt):
    r = list(a)
    k = 127
    length = 2
    while length <= 128:
        for start in range(0, N, 2 * length):
            zeta = ZETAS[k]
            k -= 1
            cnt["table loads"] += 1
            for j in range(start, start + length):
                t = r[j]
                r[j] = barrett_reduce(t + r[j + length])
                r[j + length] = fqmul(zeta, r[j + length] - t)
                cnt["add/sub"] += 2
                cnt["reductions"] += 1
                cnt["mults"] += 1
        length <<= 1
    cnt["mults"] += N  # final multiplication by f = mont^2/128
    return [fqmul(x, 1441) for x in r]


def rand_poly():
    return [random.randint(-2, 2) for _ in range(N)]


def sample_mod_q(rng, q=Q):
    return [rng.below(q) for _ in range(N)]


def masked_ntt(a, order_d, cnt, rng):
    shares = [sample_mod_q(rng) for _ in range(order_d)]
    last = [(x - sum(s[i] for s in shares)) % Q for i, x in enumerate(a)]
    cnt["add/sub"] += N * order_d
    shares.append([x - Q if x > Q // 2 else x for x in last])
    shares = [[x - Q if x > Q // 2 else x for x in s] for s in shares]
    return [ntt_counted(s, cnt) for s in shares]


def main():
    random.seed(4205)
    rows = []

    def record(name, cnt, bits, entropy=""):
        rows.append({"operation": name, "mults": cnt["mults"],
                     "add/sub": cnt["add/sub"], "reductions": cnt["reductions"],
                     "table loads": cnt["table loads"],
                     "index loads": cnt["index loads"],
                     "random bits": bits, "entropy bits": entropy})

    a = rand_poly()
    cnt = Counter()
    assert ntt_counted(a, cnt) == ntt(a)
    record("forward NTT", cnt, 0)
    base = cnt["mults"]
    cnt = Counter()
    ahat = [x % Q - Q // 2 for x in ntt(a)]
    assert invntt_counted(ahat, cnt) == invntt_tomont(ahat)
    record("inverse NTT", cnt, 0)

    for d in (1, 2):
        cnt, rng = Counter(), Rng()
        shares = masked_ntt(a, d, cnt, rng)
        combined = [sum(s[i] for s in shares) % Q for i in range(N)]
        assert combined == [x % Q for x in ntt(a)]
        record(f"masked NTT, order {d}", cnt, rng.bits)

    print("Shuffled forward NTT: 7 layers of 128 independent butterflies")
    print(f"  {'granularity':<16} {'orders/layer (bits)':>20} {'measured bits/NTT':>18}"
          f" {'extra loads':>12}")
    for name, (_, entropy, _, _) in ORDERS.items():
        bits = []
        for _ in range(50):
            cnt, rng = Counter(), Rng()
            assert ntt_counted(a, cnt, name, rng) == ntt(a)
            bits.append(rng.bits)
        avg = sum(bits) / len(bits)
        record(f"shuffled NTT, {name}", cnt, round(avg), round(7 * entropy, 1))
        print(f"  {name:<16} {entropy:>20.1f} {avg:>18.0f} {cnt['index loads']:>12}")
    print(f"  ML-DSA (8 layers): full shuffle needs >= {8 * ORDERS['full shuffle'][1]:.0f}"
          " bits per NTT\n")

    # Randomness for one masked polynomial, both schemes
    for name, q in (("ML-KEM", Q), ("ML-DSA", 8380417)):
        rng = Rng()
        for _ in range(20):
            sample_mod_q(rng, q)
        print(f"{name}: one random share of 256 coefficients mod {q}:"
              f" {rng.bits / 20:.0f} bits (entropy {N * math.log2(q):.0f})")
    print()

    checks = [
        ("check: output sum", Counter({"add/sub": N})),
        ("check: leaf 0 (Horner)", Counter({"mults": 2 * 127, "add/sub": 2 * 127})),
        ("check: twiddle load-sum", Counter({"add/sub": 127})),
        ("check: on-the-fly last power", Counter({"mults": 1})),
        ("on-the-fly twiddles (generation)", Counter({"mults": 126})),
    ]
    for name, cnt in checks:
        record(name, cnt, 0)
    cnt = Counter()
    invntt_counted(ahat, cnt)
    cnt["add/sub"] += N  # comparison with the input
    record("check: round trip", cnt, 0)
    cnt = Counter()
    ntt_counted(a, cnt)
    cnt["add/sub"] += N
    record("check: duplication", cnt, 0)

    print(f"{'operation':<34} {'mults':>6} {'add/sub':>8} {'red.':>5} {'rand. bits':>11}"
          f" {'mults vs NTT':>13}")
    for r in rows:
        print(f"{r['operation']:<34} {r['mults']:>6} {r['add/sub']:>8} {r['reductions']:>5}"
              f" {r['random bits']:>11} {100 * r['mults'] / base:>12.1f}%")

    with open("countermeasure_costs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
