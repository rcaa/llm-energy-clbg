import sys
import math

def eval_A(i, j):
    return 1.0 / ((i + j) * (i + j + 1) // 2 + i + 1)

def vector_dot(v1, v2):
    return sum(x * y for x, y in zip(v1, v2))

def vector_scale(v, scalar):
    return [scalar * x for x in v]

def vector_add(v1, v2):
    return [x + y for x, y in zip(v1, v2)]

def matrix_vector_multiply_A(u):
    N = len(u)
    v = [0.0] * N
    for i in range(N):
        for j in range(N):
            v[i] += eval_A(i, j) * u[j]
    return v

def matrix_vector_multiply_AT(u):
    N = len(u)
    v = [0.0] * N
    for i in range(N):
        for j in range(N):
            v[i] += eval_A(j, i) * u[j]
    return v

def spectral_norm(N):
    u = [1.0] * N
    v = [0.0] * N
    for _ in range(10):
        v = matrix_vector_multiply_AT(matrix_vector_multiply_A(u))
        u = matrix_vector_multiply_AT(matrix_vector_multiply_A(v))
    vBv = vector_dot(u, v)
    vv = vector_dot(v, v)
    result = math.sqrt(vBv / vv)
    print(f"{result:.9f}")

if __name__ == '__main__':
    N = int(sys.argv[1])
    spectral_norm(N)
