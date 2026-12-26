import sys
import math

def eval_A(i, j):
    return 1.0 / ((i + j) * (i + j + 1) // 2 + i + 1)

def matrix_vector_product(A, u):
    N = len(u)
    v = [0.0] * N
    for i in range(N):
        for j in range(N):
            v[i] += eval_A(i, j) * u[j]
    return v

def matrix_transpose_vector_product(A, u):
    N = len(u)
    v = [0.0] * N
    for i in range(N):
        for j in range(N):
            v[i] += eval_A(j, i) * u[j]
    return v

def spectral_norm(N):
    u = [1.0] * N
    for _ in range(10):
        v = matrix_transpose_vector_product(A, matrix_vector_product(A, u))
        u = matrix_transpose_vector_product(A, matrix_vector_product(A, v))

    vBv = sum(u[i] * v[i] for i in range(N))
    vv = sum(v[i] * v[i] for i in range(N))
    result = math.sqrt(vBv / vv)
    print("%.9f" % result)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python spectral_norm.py <N>")
        sys.exit(1)

    N = int(sys.argv[1])
    A = [[eval_A(i, j) for j in range(N)] for i in range(N)]
    spectral_norm(N)
