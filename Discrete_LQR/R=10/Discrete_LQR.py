import numpy as np
import matplotlib.pyplot as plt

A = np.array([[1, 1], [0, 1]])
B = np.array([[0.5], [1]])
x_0 = np.array([[1], [0]])
N = 30
Q = np.diag([1, 0.1])
S = Q
R = 10

P = S
K = np.empty((N,  len(B[0]), len(A)))
for i in range(N-1, -1, -1):
    c = B.T @ P @ A
    F = R + B.T @ P @ B
    K[i] = np.linalg.solve(F, c)
    P = Q + A.T @ P @ A - A.T @ P @ B @ K[i]
    if i == 0:
        P_0 = P

x = np.empty((N+1,  len(x_0), len(x_0[0])))
MV = np.empty(N)
x[0] = x_0
for i in range(N):
    MV[i] = - K[i] @ x[i]
    x[i+1] = A @ x[i] + B * MV[i]

J_1 = x[N].T @ S @ x[N]
for i in range(N):
    J_1 += x[i].T @ Q @ x[i] + MV[i] * R * MV[i]
J_2 = x_0.T @ P_0 @ x_0
print("J по определению (условию задачи):", J_1.item())
print("J через x_0 и P_0:", J_2.item())
print("Совпадение J при подсчёте двумя способами (по определению и через P_0 и x_0):", np.allclose(J_1, J_2))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

ax1.plot(x[:, 0, 0], label="Первый элемент x[0]", lw=2)
ax1.plot(x[:, 1, 0], label="Второй элемент x[1]", lw=2, linestyle="--")
ax1.set_ylabel("Состояние x_n")
ax1.set_title("Дискретный LQR с конечным горизонтом")
ax1.legend()
ax1.grid(True, alpha=0.3)

n = np.linspace(0, N-1, N)
ax2.step(n, MV, where="post", color="tab:red", lw=2, label="Управление u_n")
ax2.set_ylabel("Управление u_n")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()




