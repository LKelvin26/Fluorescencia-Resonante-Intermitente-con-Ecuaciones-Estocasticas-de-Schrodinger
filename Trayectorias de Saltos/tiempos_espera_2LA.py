import numpy as np
from qutip import basis, qeye, expect
from joblib import Parallel, delayed

class MCWFSimulation2L:

    TRANSITIONS = {
        "e->g": 0
    }

    def __init__(self, Omega, Delta, gamma, initial_state="g"):

        # ===== Estados =====
        self.NF = 2
        self.Ke = basis(self.NF, 0)
        self.Kg = basis(self.NF, 1)

        # ===== Proyectores =====
        self.Pe = self.Ke * self.Ke.dag()
        self.Pg = self.Kg * self.Kg.dag()

        # ===== Parámetros =====
        self.Omega = Omega
        self.Delta = Delta
        self.gamma = gamma

        # ===== Estado inicial =====
        state_map = {
            "e": self.Ke,
            "g": self.Kg
        }
        self.initial_state = state_map[initial_state].unit()

        # ===== Operador de colapso =====
        self.C_eg = np.sqrt(gamma) * (self.Kg * self.Ke.dag())
        self.c_ops = [self.C_eg]

        # ===== Hamiltoniano =====
        self.H = 0.5 * Omega * (self.Ke * self.Kg.dag() + self.Kg * self.Ke.dag()) + Delta * self.Pe

        # ===== Precomputo =====
        self.I = qeye(self.NF)
        self.CdC = self.C_eg.dag() * self.C_eg
        self.Heff = self.H - 0.5j * self.CdC

    # =========================================================
    # Trayectoria individual
    # =========================================================
    def _simulate_one(self, tmax, dt0, pmax, seed):

        rng = np.random.default_rng(seed)

        psi = self.initial_state
        t = 0.0

        R = -np.log(rng.uniform())
        hazard_int = 0.0

        while t < tmax:

            rate = expect(self.C_eg.dag() * self.C_eg, psi)

            if rate > 0:
                dt = min(dt0, pmax / rate)
                need = R - hazard_int

                if rate * dt >= need:
                    dt = need / rate
                    hit = True
                else:
                    hit = False
            else:
                dt = dt0
                hit = False

            psi = ((self.I - 1j * self.Heff * dt) * psi).unit()
            t += dt

            if rate > 0:
                hazard_int += rate * dt

            if hit:
                return t

        return np.nan

    # =========================================================
    # Paralelo
    # =========================================================
    def run_parallel(self, n_realizations=10000, n_jobs=-1,
                     tmax=2000.0, dt0=0.02, pmax=0.1, seed=None):

        rng = np.random.default_rng(seed)
        seeds = rng.integers(1e9, size=n_realizations)

        results = Parallel(n_jobs=n_jobs)(
            delayed(self._simulate_one)(
                tmax,
                dt0,
                pmax,
                int(s)
            )
            for s in seeds
        )

        times = [t for t in results if not np.isnan(t)]

        return MCWFResult2L(times, self._params_dict(n_realizations, tmax, dt0, pmax, seed))

    def _params_dict(self, n_realizations, tmax, dt0, pmax, seed):
        return {
            "Omega": self.Omega,
            "Delta": self.Delta,
            "gamma": self.gamma,
            "n_realizations": n_realizations,
            "tmax": tmax,
            "dt0": dt0,
            "pmax": pmax,
            "seed": seed
        }
    
class MCWFResult2L:

    def __init__(self, times, params):
        self.times = np.array(times)
        self.params = params

        self.mean_tau = np.mean(self.times)
        self.std_tau = np.std(self.times)
        self.n = len(self.times)

        self._compute_theory()

    def _compute_theory(self):
        gamma = self.params["gamma"]
        self.T = 1 / gamma   # tiempo medio

    # =========================================================
    # Distribución teórica (🔥 clave)
    # =========================================================
    def P_waiting(self, t):
        gamma = self.params["gamma"]
        t = np.array(t)
        return gamma * np.exp(-gamma * t)

    # =========================================================
    # Curva
    # =========================================================
    def theoretical_curve(self, num_points=500):
        t_max = np.max(self.times)
        t = np.linspace(0, t_max, num_points)
        return t, self.P_waiting(t)