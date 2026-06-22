import numpy as np
from qutip import basis, qeye, expect
from joblib import Parallel, delayed
import matplotlib.pyplot as plt

class MCWFSimulation:
    TRANSITIONS = {
        "e->g": 0,
        "e->a": 1,
        "a->g": 2
    }

    def __init__(
        self,
        Omega,
        Delta,
        g,
        gd,
        ga,
        initial_state="g"
    ):
        # ===== Estados base =====
        self.NF = 3
        self.Ke = basis(self.NF, 0)
        self.Ka = basis(self.NF, 1)
        self.Kg = basis(self.NF, 2)

        # ===== Proyectores =====
        self.Pe = self.Ke * self.Ke.dag()
        self.Pa = self.Ka * self.Ka.dag()
        self.Pg = self.Kg * self.Kg.dag()
        self.projs = (self.Pe, self.Pa, self.Pg)

        # ===== Parámetros físicos =====
        self.Omega = Omega
        self.Delta = Delta
        self.g = g
        self.gd = gd
        self.ga = ga

        # ===== Estado inicial =====
        state_map = {
            "e": self.Ke,
            "a": self.Ka,
            "g": self.Kg
        }
        self.initial_state = state_map[initial_state].unit()

        # ===== Operadores de colapso =====
        self.C_eg = np.sqrt(g)  * (self.Kg * self.Ke.dag())
        self.C_ea = np.sqrt(gd) * (self.Ka * self.Ke.dag())
        self.C_ag = np.sqrt(ga) * (self.Kg * self.Ka.dag())

        self.c_ops = [self.C_eg, self.C_ea, self.C_ag]

        # ===== Hamiltoniano =====
        self.H = 0.5 * Omega * (self.Ke * self.Kg.dag() + self.Kg * self.Ke.dag()) + Delta * self.Pe

        # ===== Precomputo =====
        self.I = qeye(self.NF)
        self.CdC = sum([c.dag() * c for c in self.c_ops])
        self.Heff = self.H - 0.5j * self.CdC

    # =========================================================
    # Trayectoria individual
    # =========================================================
    def _simulate_one(self, target_transition, tmax, dt0, pmax, seed):

        rng = np.random.default_rng(seed)
        target_idx = self.TRANSITIONS[target_transition]

        psi = self.initial_state
        t = 0.0

        R = -np.log(rng.uniform())
        hazard_int = 0.0

        while t < tmax:
            rates = np.array([expect(c.dag() * c, psi) for c in self.c_ops])
            rate_tot = rates.sum()

            if rate_tot > 0:
                dt = min(dt0, pmax / rate_tot)
                need = R - hazard_int

                if rate_tot * dt >= need:
                    dt = need / rate_tot
                    hit = True
                else:
                    hit = False
            else:
                dt = dt0
                hit = False

            psi = ((self.I - 1j * self.Heff * dt) * psi).unit()
            t += dt

            if rate_tot > 0:
                hazard_int += rate_tot * dt

            if hit:
                probs = rates / rate_tot
                k = rng.choice(len(self.c_ops), p=probs)

                psi = (self.c_ops[k] * psi) / np.sqrt(max(rates[k], 1e-16))

                if k == target_idx:
                    return t

                R = -np.log(rng.uniform())
                hazard_int = 0.0

        return np.nan

    # =========================================================
    # Serial
    # =========================================================
    def run(self, target_transition, n_realizations=1000, tmax=2000.0, dt0=0.02, pmax=0.1, seed=None):

        rng = np.random.default_rng(seed)
        times = []

        for _ in range(n_realizations):
            t = self._simulate_one(
                target_transition,
                tmax,
                dt0,
                pmax,
                rng.integers(1e9)
            )

            if not np.isnan(t):
                times.append(t)

        return MCWFResult(times, self._params_dict(n_realizations, target_transition, tmax, dt0, pmax, seed))

    # =========================================================
    # Paralelo (🔥)
    # =========================================================
    def run_parallel(self, target_transition, n_realizations=1000, n_jobs=-1, tmax=2000.0, dt0=0.02, pmax=0.1, seed=None):

        rng = np.random.default_rng(seed)
        seeds = rng.integers(1e9, size=n_realizations)

        results = Parallel(n_jobs=n_jobs)(
            delayed(self._simulate_one)(
                target_transition,
                tmax,
                dt0,
                pmax,
                int(s)
            )
            for s in seeds
        )

        times = [t for t in results if not np.isnan(t)]

        return MCWFResult(times, self._params_dict(n_realizations, target_transition, tmax, dt0, pmax, seed))
    
   

    # =========================================================
    # Parámetros guardados
    # =========================================================
    def _params_dict(self, n_realizations, target_transition, tmax, dt0, pmax, seed):
        return {
            "Omega": self.Omega,
            "Delta": self.Delta,
            "g": self.g,
            "gd": self.gd,
            "ga": self.ga,
            "initial_state": str(self.initial_state),
            "target_transition": target_transition,
            "n_realizations": n_realizations,
            "tmax": tmax,
            "dt0": dt0,
            "pmax": pmax,
            "seed": seed
        }
    
    


# =========================================================
# Resultado
# =========================================================
import numpy as np

class MCWFResult:
    def __init__(self, times, params):
        self.times = np.array(times)
        self.params = params

        # ===== estadísticas =====
        self.mean_tau = np.mean(self.times) if len(self.times) > 0 else np.nan
        self.std_tau = np.std(self.times) if len(self.times) > 0 else np.nan
        self.n = len(self.times)

        # ===== teoría =====
        self._compute_theory()

    # =========================================================
    # Teoría del sistema
    # =========================================================
    def _compute_theory(self):
        Omega = self.params.get("Omega", 0)
        Delta = self.params.get("Delta", 0)
        g = self.params.get("g", 1)
        gd = self.params.get("gd", 0)
        ga = self.params.get("ga", 0)

        # Tiempos característicos
        self.TO = 1 / ga if ga != 0 else np.inf
        self.TB = (2 * Omega**2 + g**2 + 4 * Delta**2) / (gd * Omega**2) if Omega != 0 else np.inf
        self.TOB = self.TO + self.TB

    # =========================================================
    # Distribución teórica
    # =========================================================
    def P_OB(self, t):
        TO, TB = self.TO, self.TB

        t = np.array(t)

        if np.isclose(TO, TB):
            return (t / TO**2) * np.exp(-t / TO)
        else:
            return (1 / (TB - TO)) * (np.exp(-t / TB) - np.exp(-t / TO))

    # =========================================================
    # Helper para curvas
    # =========================================================
    def theoretical_curve(self, num_points=500):
        if len(self.times) == 0:
            return None, None

        t_max = np.max(self.times)
        t = np.linspace(0, t_max, num_points)
        return t, self.P_OB(t)
    
        # =========================================================
    # Distribución tiempos oscuros
    # =========================================================
    def P_dark(self, t):
        t = np.array(t)
        TO = self.TO
        return (1 / TO) * np.exp(-t / TO)

    # =========================================================
    # Distribución tiempos brillantes
    # =========================================================
    def P_bright(self, t):
        t = np.array(t)
        TB = self.TB
        return (1 / TB) * np.exp(-t / TB)

    # =========================================================
    # Curva tiempos oscuros
    # =========================================================
    def dark_curve(self, num_points=500):
        if len(self.times) == 0:
            return None, None

        t_max = np.max(self.times)
        t = np.linspace(0, t_max, num_points)
        return t, self.P_dark(t)

    # =========================================================
    # Curva tiempos brillantes
    # =========================================================
    def bright_curve(self, num_points=500):
        if len(self.times) == 0:
            return None, None

        t_max = np.max(self.times)
        t = np.linspace(0, t_max, num_points)
        return t, self.P_bright(t)
    
    def P_waiting(self,t, g, gd, ga):
        t = np.array(t)

        S = g + gd + ga
        D = np.sqrt(S**2 - 4*g*ga)

        lam1 = 0.5 * (S + D)
        lam2 = 0.5 * (S - D)

        # coeficientes (normalización)
        A = (lam1 - ga) / (lam1 - lam2)
        B = 1 - A

        return A * lam1 * np.exp(-lam1 * t) + B * lam2 * np.exp(-lam2 * t)
    
    

   

    # =========================================================
    # Resumen completo
    # =========================================================
    def summary(self):
        return {
            "mean_tau": self.mean_tau,
            "std_tau": self.std_tau,
            "n": self.n,
            "TO": self.TO,
            "TB": self.TB,
            "TOB_theoretical": self.TOB,
            "TOB_measured": self.mean_tau,
            "relative_error_%": abs(self.TOB - self.mean_tau) / self.TOB * 100 if self.TOB != 0 else np.nan,
            **self.params
        }
    


def load_times(filename):
    return np.loadtxt(filename)

def plot_result(times, theory_func, t_params, title):

    t_range = np.linspace(0, np.max(times), 500)

    plt.hist(times, bins=50, density=True,
             alpha=0.7, edgecolor='black')

    plt.plot(t_range, theory_func(t_range, *t_params),
             color='black', linewidth=2)

    plt.title(title)
    plt.xlabel(r'$\tau$')
    plt.ylabel('PDF')
    plt.grid(True, alpha=0.3)

    plt.show()