/* The Computer Language Benchmarks Game
 * https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
 *
 * Baseline reference implementation of pidigits (Gibbons unbounded spigot).
 * Uses GMP (<gmpxx.h>) when available in the environment (CLBG standard),
 * with a portable C++17 arbitrary-precision fallback for environments without GMP.
 */

#include <cstdio>
#include <cstdlib>

#if defined(__has_include) && __has_include(<gmpxx.h>)
#include <gmpxx.h>

int main(int argc, char *argv[]) {
    const int n = (argc >= 2 ? std::atoi(argv[1]) : 30);
    mpz_class q = 1, r = 0, t = 1, u = 0;
    unsigned long k = 0;
    int i = 0;
    char line[11];
    int pos = 0;

    while (i < n) {
        ++k;
        unsigned long k2 = 2 * k + 1;
        r = (r + (q << 1)) * k2;
        t *= k2;
        q *= k;
        if (q > r) {
            continue;
        }
        mpz_class d3 = (q * 3 + r) / t;
        mpz_class d4 = (q * 4 + r) / t;
        if (d3 != d4) {
            continue;
        }
        unsigned long d = d3.get_ui();
        line[pos++] = static_cast<char>('0' + d);
        ++i;
        if (pos == 10) {
            line[10] = '\0';
            std::printf("%s\t:%d\n", line, i);
            pos = 0;
        }
        q *= 10;
        r = (r - t * d) * 10;
    }
    if (pos > 0) {
        line[pos] = '\0';
        std::printf("%-10s\t:%d\n", line, i);
    }
    return 0;
}

#else

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

constexpr uint32_t BASE = 1000000000U;

struct BigInt {
    bool neg = false;
    std::vector<uint32_t> d;  // little-endian limbs in base 10^9

    BigInt(int64_t v = 0) {
        if (v < 0) {
            neg = true;
            uint64_t uv = static_cast<uint64_t>(-(v + 1)) + 1;
            while (uv > 0) {
                d.push_back(static_cast<uint32_t>(uv % BASE));
                uv /= BASE;
            }
        } else {
            uint64_t uv = static_cast<uint64_t>(v);
            while (uv > 0) {
                d.push_back(static_cast<uint32_t>(uv % BASE));
                uv /= BASE;
            }
        }
    }

    void trim() {
        while (!d.empty() && d.back() == 0) {
            d.pop_back();
        }
        if (d.empty()) {
            neg = false;
        }
    }

    static int cmp_abs(const BigInt &a, const BigInt &b) {
        if (a.d.size() != b.d.size()) {
            return a.d.size() < b.d.size() ? -1 : 1;
        }
        for (std::size_t i = a.d.size(); i-- > 0;) {
            if (a.d[i] != b.d[i]) {
                return a.d[i] < b.d[i] ? -1 : 1;
            }
        }
        return 0;
    }

    static BigInt add_abs(const BigInt &a, const BigInt &b) {
        BigInt res;
        std::size_t n = std::max(a.d.size(), b.d.size());
        res.d.resize(n, 0);
        uint64_t carry = 0;
        for (std::size_t i = 0; i < n; ++i) {
            uint64_t s = carry;
            if (i < a.d.size()) s += a.d[i];
            if (i < b.d.size()) s += b.d[i];
            res.d[i] = static_cast<uint32_t>(s % BASE);
            carry = s / BASE;
        }
        if (carry > 0) {
            res.d.push_back(static_cast<uint32_t>(carry));
        }
        return res;
    }

    // Assumes |a| >= |b|
    static BigInt sub_abs(const BigInt &a, const BigInt &b) {
        BigInt res;
        res.d.resize(a.d.size(), 0);
        int64_t borrow = 0;
        for (std::size_t i = 0; i < a.d.size(); ++i) {
            int64_t diff = static_cast<int64_t>(a.d[i]) - borrow - (i < b.d.size() ? b.d[i] : 0);
            if (diff < 0) {
                diff += BASE;
                borrow = 1;
            } else {
                borrow = 0;
            }
            res.d[i] = static_cast<uint32_t>(diff);
        }
        res.trim();
        return res;
    }

    bool operator>(const BigInt &o) const {
        if (neg != o.neg) return !neg;
        int c = cmp_abs(*this, o);
        return neg ? (c < 0) : (c > 0);
    }

    bool operator>=(const BigInt &o) const {
        if (neg != o.neg) return !neg;
        int c = cmp_abs(*this, o);
        return neg ? (c <= 0) : (c >= 0);
    }

    BigInt operator+(const BigInt &o) const {
        if (neg == o.neg) {
            BigInt res = add_abs(*this, o);
            res.neg = neg;
            res.trim();
            return res;
        }
        int c = cmp_abs(*this, o);
        if (c == 0) return BigInt(0);
        if (c > 0) {
            BigInt res = sub_abs(*this, o);
            res.neg = neg;
            res.trim();
            return res;
        }
        BigInt res = sub_abs(o, *this);
        res.neg = o.neg;
        res.trim();
        return res;
    }

    BigInt operator-(const BigInt &o) const {
        BigInt neg_o = o;
        if (!neg_o.d.empty()) neg_o.neg = !neg_o.neg;
        return *this + neg_o;
    }

    void mul_u64(uint64_t m) {
        if (m == 0 || d.empty()) {
            d.clear();
            neg = false;
            return;
        }
        uint64_t carry = 0;
        for (uint32_t &limb : d) {
            uint64_t v = static_cast<uint64_t>(limb) * m + carry;
            limb = static_cast<uint32_t>(v % BASE);
            carry = v / BASE;
        }
        while (carry > 0) {
            d.push_back(static_cast<uint32_t>(carry % BASE));
            carry /= BASE;
        }
    }

    BigInt scaled(uint64_t m) const {
        BigInt copy = *this;
        copy.mul_u64(m);
        return copy;
    }
};

// Computes floor(num / den) when num >= 0 and den > 0 and quotient is small (spigot digit 0..9+).
static uint64_t small_div(const BigInt &num, const BigInt &den) {
    uint64_t lo = 0;
    uint64_t hi = 1;
    while (num >= den.scaled(hi)) {
        lo = hi;
        hi *= 2;
    }
    while (lo + 1 < hi) {
        uint64_t mid = lo + (hi - lo) / 2;
        if (num >= den.scaled(mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

}  // namespace

int main(int argc, char *argv[]) {
    const int n = (argc >= 2 ? std::atoi(argv[1]) : 30);
    BigInt q(1), r(0), t(1);
    uint64_t k = 0;
    int i = 0;
    char line[11];
    int pos = 0;

    while (i < n) {
        ++k;
        uint64_t k2 = 2 * k + 1;
        r = (r + q.scaled(2)).scaled(k2);
        t.mul_u64(k2);
        q.mul_u64(k);
        if (q > r) {
            continue;
        }
        uint64_t d3 = small_div(q.scaled(3) + r, t);
        uint64_t d4 = small_div(q.scaled(4) + r, t);
        if (d3 != d4) {
            continue;
        }
        line[pos++] = static_cast<char>('0' + d3);
        ++i;
        if (pos == 10) {
            line[10] = '\0';
            std::printf("%s\t:%d\n", line, i);
            pos = 0;
        }
        q.mul_u64(10);
        r = (r - t.scaled(d3)).scaled(10);
    }
    if (pos > 0) {
        line[pos] = '\0';
        std::printf("%-10s\t:%d\n", line, i);
    }
    return 0;
}

#endif
