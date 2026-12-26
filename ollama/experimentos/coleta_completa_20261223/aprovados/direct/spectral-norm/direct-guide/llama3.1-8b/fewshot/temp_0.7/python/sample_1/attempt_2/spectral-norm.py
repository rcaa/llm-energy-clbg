import sys

def eval_A(i, j, N):
    return 1.0 / ((i + j) * (i + j + 1) // 2 + i + 1)

def matrix_multiply_transpose(A, u, N):
    v = [0.0] * N
    for i in range(N):
        for j in range(N):
            v[i] += A[j][i] * u[j]
    return v

def matrix_multiply(A, u, N):
    v = [0.0] * N
    for i in range(N):
        for j in range(N):
            v[i] += A[i][j] * u[j]
    return v

def power_method(N):
    u = [1.0] * N
    A = [[eval_A(i, j, N) for j in range(N)] for i in range(N)]
    v = [0.0] * N
    for _ in range(10):
        v = matrix_multiply_transpose(A, matrix_multiply(A, u, N), N)
        u = matrix_multiply_transpose(A, matrix_multiply(A, v, N), N)
    vBv = sum(i * j for i, j in zip(u, v))
    vv = sum(i * i for i in v)
    result = (vBv / vv) ** 0.5
    return result

if __name__ == '__main__':
    N = int(sys.argv[1])
    result = power_method(N)
    print("%.9f" % result)
