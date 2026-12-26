import sys
import math

def eval_A(i, j):
    return 1.0 / ((i + j) * (i + j + 1) // 2 + i + 1)

def A_times_u(u):
    N = len(u)
    result = [0.0] * N
    for i in range(N):
        for j in range(N):
            result[i] += eval_A(i, j) * u[j]
    return result

def A_transpose_times_u(u):
    N = len(u)
    result = [0.0] * N
    for i in range(N):
        for j in range(N):
            result[j] += eval_A(i, j) * u[i]
    return result

def A_transpose_times_A_times_u(u):
    return A_transpose_times_u(A_times_u(u))

def spectral_norm(N):
    u = [1.0] * N
    v = [0.0] * N

    for _ in range(10):
        v = A_transpose_times_A_times_u(u)
        u = A_transpose_times_A_times_u(v)

    vBv = sum(u[i] * v[i] for i in range(N))
    vv = sum(v[i] * v[i] for i in range(N))

    result = math.sqrt(vBv / vv)
    return result

if __name__ == "__main__":
    N = int(sys.argv[1])
    result = spectral_norm(N)
    print(f"{result:.9f}")
