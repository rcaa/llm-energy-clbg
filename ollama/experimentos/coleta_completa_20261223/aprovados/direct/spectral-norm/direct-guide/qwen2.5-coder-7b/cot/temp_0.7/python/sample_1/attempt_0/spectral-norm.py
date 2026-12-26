import sys
import math

def eval_A(i, j):
    return 1.0 / ((i + j) * (i + j + 1) // 2 + i + 1)

def eval_A_times_u(u):
    N = len(u)
    result = [0.0] * N
    for i in range(N):
        for j in range(N):
            result[i] += eval_A(i, j) * u[j]
    return result

def eval_At_times_u(u):
    N = len(u)
    result = [0.0] * N
    for j in range(N):
        for i in range(N):
            result[j] += eval_A(i, j) * u[i]
    return result

def eval_AtA_times_u(u):
    tmp = eval_At_times_u(u)
    return eval_A_times_u(tmp)

def main():
    N = int(sys.argv[1])
    u = [1.0] * N
    v = [0.0] * N

    for _ in range(10):
        v = eval_AtA_times_u(u)
        u = eval_AtA_times_u(v)

    vBv = sum(u[i] * v[i] for i in range(N))
    vv = sum(v[i] * v[i] for i in range(N))
    result = math.sqrt(vBv / vv)

    print(f"{result:.9f}")

if __name__ == "__main__":
    main()
