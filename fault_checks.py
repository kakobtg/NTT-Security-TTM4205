import random

import ntt_bounds
from ntt_bounds import N, Q, ZETAS, MONT, brv7, centered, fqmul, invntt_tomont, ntt

ZETA_SUM = sum(ZETAS[1:])
BUTTERFLIES = [(layer, start, j)
               for layer, length in enumerate([128, 64, 32, 16, 8, 4, 2])
               for start in range(0, N, 2 * length)
               for j in range(start, start + length)]
assert len(BUTTERFLIES) == 896


def ntt_faulty(a, zetas=ZETAS, fault=None):
    r = list(a)
    k = 1
    length = 128
    layer = 0
    loaded = 0
    while length >= 2:
        for start in range(0, N, 2 * length):
            zeta = zetas[k]
            loaded += zeta
            k += 1
            for j in range(start, start + length):
                kind = fault[0] if fault and fault[1] == (layer, j) else None
                if kind == "skip":
                    continue
                t = fqmul(zeta, r[j + length])
                if kind == "t=0":
                    t = 0
                elif kind == "t=rand":
                    t = random.randint(-(Q // 2), Q // 2)
                r[j + length] = r[j] - t
                r[j] = r[j] + t
        length >>= 1
        layer += 1
    return [x % Q for x in r], loaded


def sum_check(a, ahat):
    return (sum(ahat[0::2]) % Q == 128 * a[0] % Q and
            sum(ahat[1::2]) % Q == 128 * a[1] % Q)


def leaf0_check(a, ahat):
    gamma = 17 
    c0 = c1 = 0
    for k in reversed(range(N // 2)):
        c0 = (c0 * gamma + a[2 * k]) % Q
        c1 = (c1 * gamma + a[2 * k + 1]) % Q
    return ahat[0] == c0 and ahat[1] == c1


def load_sum_check(loaded):
    return loaded == ZETA_SUM


def roundtrip_check(zetas, a, ahat):
    saved = ntt_bounds.ZETAS
    ntt_bounds.ZETAS = zetas
    try:
        back = [fqmul(x, 1) % Q for x in invntt_tomont(
            [((x + Q // 2) % Q) - Q // 2 for x in ahat])]
    except ntt_bounds.Overflow:
        return False  # overflow counts as detected
    finally:
        ntt_bounds.ZETAS = saved
    return back == [x % Q for x in a]


def onthefly_table(fault_at=None, value=0):
    w = [1] * 128
    for i in range(1, 128):
        w[i] = w[i - 1] * 17 % Q
        if i == fault_at:
            w[i] = value % Q
    table = [centered(MONT * w[brv7(k)]) for k in range(128)]
    return table, w[127] * 17 % Q == Q - 1


def rand_poly():
    return [random.randint(-2, 2) for _ in range(N)]  # small secret, eta = 2


CHECKS = ("sum", "leaf0", "load-sum", "roundtrip")


def run(trials, zetas=ZETAS, fault=None, inverse_zetas=None):
    det = dict.fromkeys(CHECKS + ("faulty",), 0)
    for _ in range(trials):
        a = rand_poly()
        ahat, loaded = ntt_faulty(a, zetas, fault)
        if ahat == ntt_faulty(a)[0]:
            continue
        det["faulty"] += 1
        det["sum"] += not sum_check(a, ahat)
        det["leaf0"] += not leaf0_check(a, ahat)
        det["load-sum"] += not load_sum_check(loaded)
        det["roundtrip"] += not roundtrip_check(
            zetas if inverse_zetas is None else inverse_zetas, a, ahat)
    return det


def add(tot, d):
    for key in d:
        tot[key] = tot.get(key, 0) + d[key]


def report(label, d, extra=""):
    f = d["faulty"]
    cells = "  ".join(f"{c}: {100 * d[c] / f:5.1f}%" for c in CHECKS)
    print(f"  {label:<22} faulty {f:>5}   {cells}{extra}")


def main():
    random.seed(4205)

    a = rand_poly()
    good, loaded = ntt_faulty(a)
    assert good == [x % Q for x in ntt(a)]
    assert sum_check(a, good) and leaf0_check(a, good)
    assert load_sum_check(loaded) and roundtrip_check(ZETAS, a, good)
    assert onthefly_table()[0][1:] == ZETAS[1:] and onthefly_table()[1]
    print("Correct NTT passes all checks; on-the-fly table equals ZETAS.\n")

    zero = [0] * 128
    assert ntt_faulty(a, zero)[0] == [a[i % 2] % Q for i in range(N)]
    print("All twiddles zero: output is (a_0, a_1) repeated 128 times.\n")

    print("A) Table faults (the inverse NTT uses the same faulty table)")
    report("all twiddles zero", run(200, zero))
    for label, value in (("one twiddle zeroed", lambda: 0),
                         ("one twiddle random",
                          lambda: random.randint(-(Q // 2), Q // 2))):
        tot = {}
        for k in range(1, 128):
            z = list(ZETAS)
            z[k] = value()
            add(tot, run(20, z))
        report(label, tot)

    print("\nB) Arithmetic faults in one butterfly (each of the 896, 5 inputs each)")
    for kind in ("skip", "t=0", "t=rand"):
        tot = {}
        for layer, _, j in BUTTERFLIES:
            add(tot, run(5, fault=(kind, (layer, j)), inverse_zetas=ZETAS))
        report(f"butterfly {kind}", tot)

    print("\nC) On-the-fly twiddles: one generated power faulted (each i = 1..127,"
          " 20 inputs each)")
    for label, value in (("w_i zeroed", lambda: 0),
                         ("w_i random", lambda: random.randint(1, Q - 1))):
        tot, caught, wrong_entries = {}, 0, 0
        for i in range(1, 128):
            table, ok = onthefly_table(i, value())
            caught += not ok
            wrong_entries += sum(x != y for x, y in zip(table[1:], ZETAS[1:]))
            add(tot, run(20, table))
        report(label, tot, f"  last-power: {100 * caught / 127:.1f}%")
        print(f"  {'':<22} on average {wrong_entries / 127:.1f} of 127 twiddles wrong")


if __name__ == "__main__":
    main()
