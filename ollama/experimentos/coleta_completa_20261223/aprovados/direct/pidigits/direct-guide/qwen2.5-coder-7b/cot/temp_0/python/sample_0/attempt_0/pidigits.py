import sys
from decimal import Decimal, getcontext

def next_step(q, r, t, k):
    k += 1
    r = r + 2 * q
    r *= 2 * k + 1
    t *= 2 * k + 1
    q *= k
    return q, r, t, k

def extract(q, r, t, x):
    return (q * x + r) // t

def produce(q, r, t, d):
    q *= 10
    r = (r - t * d) * 10
    return q, r

def pidigits(N):
    getcontext().prec = N + 10  # Extra precision for calculations
    q, r, t, k = 1, 0, 1, 0
    digits = []
    total_digits = 0

    while total_digits < N:
        q, r, t, k = next_step(q, r, t, k)
        d = extract(q, r, t, 3)
        if extract(q, r, t, 4) == d:
            digits.append(str(d))
            total_digits += 1
            if total_digits % 10 == 0:
                print(''.join(digits).ljust(10) + '\t:' + str(total_digits))
                digits = []
            q, r = produce(q, r, t, d)

    if digits:
        print(''.join(digits).ljust(10) + '\t:' + str(total_digits))

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python pidigits.py <N>")
        sys.exit(1)
    N = int(sys.argv[1])
    pidigits(N)
