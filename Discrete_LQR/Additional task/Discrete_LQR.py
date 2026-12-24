import numpy as np
import matplotlib.pyplot as plt

A = np.array([[1, 1], [0, 1]])
B = np.array([[0.5], [1]])
x_0 = np.array([[1], [0]])
N = 30
Q = np.diag([1, 0.1])
S = Q
R = 1
d = 0.1

P = S
K = np.empty((N, len(B[0]), len(A)))
for i in range(N-1, -1, -1):
    c = B.T @ P @ A
    F = R + B.T @ P @ B
    K[i] = np.linalg.solve(F, c)
    P = Q + A.T @ P @ A - A.T @ P @ B @ K[i]
    if i == 0:
        P_0 = P


x = np.empty((N+1, len(x_0), len(x_0[0])))
MV = np.empty(N)
x[0] = x_0
delta_MV = np.empty(N)
for i in range(N):
    MV[i] = - K[i] @ x[i]
    if i == 0:
        delta_MV[i] = MV[i]
    else:
        delta_MV[i] = MV[i] - MV[i-1]
    x[i+1] = A @ x[i] + B * MV[i]
delta_MV_max = abs(delta_MV).max()

J_1 = x[N].T @ S @ x[N]
for i in range(N):
    J_1 += x[i].T @ Q @ x[i] + MV[i] * R * MV[i]
J_2 = x_0.T @ P_0 @ x_0
print("Обычный LQR")
print("J по определению (условию задачи):", J_1.item())
print("J через x_0 и P_0:", J_2.item())
print("Совпадение J при подсчёте двумя способами (по определению и через P_0 и x_0):", np.allclose(J_1, J_2))
print("Max |ΔMV| за весь опыт (max по n):", delta_MV_max)

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(8, 6), sharex=True)

ax1.plot(x[:, 0, 0], label="Обычный LQR", lw=2, color="red")
ax1.set_ylabel("Состояние x_n[0]")
ax1.set_title("x_1")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(x[:, 1, 0], label="Обычный LQR", lw=2, color="red")
ax2.set_ylabel("Состояние x_n[1]")
ax2.set_title("x_2")
ax2.legend()
ax2.grid(True, alpha=0.3)

n = np.linspace(0, N-1, N)
ax3.step(n, MV, where="post", color="tab:red", lw=2, label="Обычный LQR")
ax3.set_ylabel("Управление MV_n")
ax3.set_title("MV_n")
ax3.legend()
ax3.grid(True, alpha=0.3)

n = np.linspace(0, N-1, N)
ax4.step(n, delta_MV, where="post", color="tab:red", lw=2, label="Обычный LQR")
ax4.set_ylabel("ΔMV_n")
ax4.set_title("ΔMV_n")
ax4.legend()
ax4.grid(True, alpha=0.3)


P = S
K = np.empty((N, len(B[0]), len(A)))
for i in range(N-1, -1, -1):
    c = B.T @ P @ A
    F = R + B.T @ P @ B
    K[i] = np.linalg.solve(F, c)
    P = Q + A.T @ P @ A - A.T @ P @ B @ K[i]
    if i == 0:
        P_0 = P

x = np.empty((N+1, len(x_0), len(x_0[0])))
MV = np.empty(N)
x[0] = x_0
delta_MV = np.empty(N)
for i in range(N):
    MV[i] = - K[i] @ x[i]
    if i == 0 and MV[i] > d:
        MV[i] = d
    if i == 0 and MV[i] < -d:
        MV[i] = -d
    if i != 0 and (MV[i] - MV[i-1]) > d:
        MV[i] = MV[i-1] + d
    if i != 0 and (MV[i] - MV[i-1]) < -d:
        MV[i] = MV[i-1] - d
    if i == 0:
        delta_MV[i] = MV[i]
    if i != 0:
        delta_MV[i] = MV[i] - MV[i-1]
    x[i+1] = A @ x[i] + B * MV[i]
delta_MV_max = abs(delta_MV).max()

J_1 = x[N].T @ S @ x[N]
for i in range(N):
    J_1 += x[i].T @ Q @ x[i] + MV[i] * R * MV[i]
print("\nLQR c ограничением на выходе")
print("J по определению (условию задачи):", J_1.item())
print("Max |ΔMV| за весь опыт (max по n):", delta_MV_max)

ax1.plot(x[:, 0, 0], label="LQR с ограничением на выходе", lw=2, color="green")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(x[:, 1, 0], label="LQR с ограничением на выходе", lw=2, color="green")
ax2.legend()
ax2.grid(True, alpha=0.3)

n = np.linspace(0, N-1, N)
ax3.step(n, MV, where="post", color="tab:green", lw=2, label="LQR с ограничением на выходе")
ax3.legend()
ax3.grid(True, alpha=0.3)

n = np.linspace(0, N-1, N)
ax4.step(n, delta_MV, where="post", color="tab:green", lw=2, label="LQR с ограничением на выходе")
ax4.legend()
ax4.grid(True, alpha=0.3)

A_new = np.block([[A, B], [np.zeros((len(B[0]), len(A))), 1]])
B_new = np.block([[B], [1]])
x_0_new = np.block([[x_0], [0]])
Q_new = np.block([[Q, np.zeros((len(Q), 1))], [np.zeros((1, len(Q))), R]])
M_new = np.block([[np.zeros((len(x_0_new) - 1, 1))], [R]])
S_new = np.block([[S, np.zeros((len(x_0), len(x_0[0])))], [np.zeros((len(x_0[0]), len(x_0))), 0]])
W = 40.0
R_new = R + W

P = S_new
K = np.empty((N, len(B[0]), len(A_new)))
for i in range(N-1, -1, -1):
    c = B_new.T @ P @ A_new + M_new.T
    F = R_new + B_new.T @ P @ B_new
    K[i] = np.linalg.solve(F, c)
    P = Q_new + A_new.T @ P @ A_new - (A_new.T @ P @ B_new + M_new) @ K[i]
    if i == 0:
        P_0 = P

x = np.empty((N+1, len(x_0), len(x_0[0])))
x_new = np.empty((N+1, len(x_0_new), len(x_0_new[0])))
MV = np.zeros(N)
x[0] = x_0
x_new[0] = x_0_new
delta_MV = np.empty(N)
for i in range(N):
    delta_MV[i] = (- K[i] @ x_new[i]).item()
    if i == 0:
        MV[i] = delta_MV[i]
    else:
        MV[i] = MV[i-1] + delta_MV[i]
    x[i+1] = A @ x[i] + B * MV[i]
    x_new[i+1] = A_new @ x_new[i] + B_new * delta_MV[i]
delta_MV_max = abs(delta_MV).max()

J_w = x_new[N].T @ S_new @ x_new[N]
for i in range(N):
    J_w += x_new[i].T @ Q_new @ x_new[i] + delta_MV[i] * R_new * delta_MV[i] + 2 * x_new[i].T @ M_new * delta_MV[i]
J = J_w - W * sum((delta_MV ** 2))
print("\nLQR cо штрафом на изменение управления")
print("J по определению (условию задачи):", J.item())
print("Max |ΔMV| за весь опыт (max по n):", delta_MV_max)
print("W = ", W)
print("J_w = ", J_w.item())

ax1.plot(x[:, 0, 0], label="LQR cо штрафом на изменение управления", lw=2, color="blue")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(x[:, 1, 0], label="LQR cо штрафом на изменение управления", lw=2, color="blue")
ax2.legend()
ax2.grid(True, alpha=0.3)

n = np.linspace(0, N-1, N)
ax3.step(n, MV, where="post", color="tab:blue", lw=2, label="LQR cо штрафом на изменение управления")
ax3.legend()
ax3.grid(True, alpha=0.3)

n = np.linspace(0, N-1, N)
ax4.step(n, delta_MV, where="post", color="tab:blue", lw=2, label="LQR cо штрафом на изменение управления")
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()




