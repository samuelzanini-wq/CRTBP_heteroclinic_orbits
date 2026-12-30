import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Função que retorna as derivadas de um vetor de estado usando as equações diferenciais do PR3CC
def f(t, estado, mu):
    x, y, vx, vy = estado

    r1_3 = ((x + mu)**2 + y**2)**1.5
    r2_3 = ((x + (mu - 1))**2 + y**2)**1.5

    dvxdt = 2*vy + x - ((1 - mu)*(x + mu) / r1_3) - (mu*(x + mu - 1) / r2_3)
    dvydt = -2*vx + y - (y*(1 - mu) / r1_3) - (mu*y / r2_3)

    return np.array([vx, vy, dvxdt, dvydt])


# Anel de codições iniciais
def ci_WuL4(theta, mu, r):
    lambda2 = 1.5 * (1 - np.sqrt(1 - 3*mu*(1 - mu)))
    abs_lambda = (27 * mu * (1 - mu))**0.25 / np.sqrt(2)

    alpha = np.sqrt(np.sqrt(27 * mu * (1 - mu)) - 1) / 2
    beta = np.sqrt(np.sqrt(27 * mu * (1 - mu)) + 1) / 2

    alpha_linha = alpha * (abs_lambda**2 - lambda2) / (2 * abs_lambda**2)
    beta_linha = beta * (abs_lambda**2 + lambda2) / (2 * abs_lambda**2)

    a1 = r * np.cos(theta)
    a2 = (r * np.sin(theta) - r * alpha_linha * np.cos(theta)) / beta_linha

    x0 = a1
    y0 = a1 * alpha_linha + a2 * beta_linha
    vx0 = a1 * alpha + a2 * beta
    vy0 = a1 * (alpha_linha * alpha - beta * beta_linha) + a2 * (alpha * beta_linha + alpha_linha * beta)

    condicao_local = np.array([x0, y0, vx0, vy0])

    alpha_rot = 0.5 * np.arctan(np.sqrt(3) * (1 - 2*mu))
    cos_a = np.cos(alpha_rot)
    sen_a = np.sin(alpha_rot)

    M = np.array([
        [cos_a, -sen_a],
        [sen_a,  cos_a]
    ])

    pos_baricentro = M @ condicao_local[0:2]
    vel_baricentro = M @ condicao_local[2:4]

    pos_L4 = np.array([0.5 - mu, np.sqrt(3) / 2])
    pos_baricentro += pos_L4

    return np.concatenate((pos_baricentro, vel_baricentro))


# Retorna o estado [x, y, vx, vy] no corte y = 0.
def custo(theta, mu, r=1e-4):
    theta = float(theta) % (2 * np.pi)
    condicao_inicial = ci_WuL4(theta, mu, r)

    def evento_y0(t, estado, mu_param):
        if t < 0.1:
            return 1.0
        return estado[1]

    evento_y0.terminal = True
    evento_y0.direction = 0

    sol = solve_ivp(
        fun=f,
        t_span=[0, 50],
        y0=condicao_inicial,
        method='DOP853',
        events=evento_y0,
        args=(mu,),
        rtol=1e-12,
        atol=1e-12
    )

    if len(sol.y_events[0]) > 0:
        return sol.y_events[0][0]
    return np.array([np.nan, np.nan, np.nan, np.nan])


# Integra e plota todas as órbitas 1-heteroclínicas a partir dos ângulos theta encontrados, utilizando a simetria R1.
def plotar_orbitas(thetas, mu, r=1e-4, t_max=80, cores=None, rotulo_prefixo=""):
    if len(thetas) == 0:
        print(f"Nenhuma órbita heteroclínica para plotar (mu = {mu}).")
        return

    if cores is None:
        cores = ['blue', 'crimson', 'darkgreen', 'purple', 'orange', 'brown', 'teal', 'magenta']

    plotadas = 0
    for i, theta in enumerate(thetas):
        condicao_inicial = ci_WuL4(theta, mu, r)

        def evento_y0(t, estado, mu_param):
            if t < 0.1:
                return 1.0
            return estado[1]

        evento_y0.terminal = True
        evento_y0.direction = 0

        sol = solve_ivp(
            fun=f,
            t_span=[0, t_max],
            y0=condicao_inicial,
            method='DOP853',
            events=evento_y0,
            args=(mu,),
            rtol=1e-12,
            atol=1e-12
        )

        if len(sol.y_events[0]) > 0:
            x1, y1 = sol.y[0], sol.y[1]

            # Simetria R1
            x2 = x1[::-1]
            y2 = -y1[::-1]

            x_completo = np.concatenate((x1, x2))
            y_completo = np.concatenate((y1, y2))
            cor = cores[i % len(cores)]

            label_orbita = f"{rotulo_prefixo} #{i+1} (θ={theta:.3f} rad)" if rotulo_prefixo else f"Órbita #{i+1} (θ={theta:.3f} rad)"

            if mu < 0.5:
                plt.plot(-x_completo, y_completo, color=cor, linewidth=1.5, label=label_orbita)
            else:
                plt.plot(x_completo, y_completo, color=cor, linewidth=1.5, label=label_orbita)
            plotadas += 1
        else:
            print(f"Aviso: theta = {theta:.6f} rad (mu={mu}) não atingiu y=0 em t_max={t_max}.")

    print(f"Total plotado para mu={mu}: {plotadas} de {len(thetas)} órbita(s).")