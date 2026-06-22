import numpy as np
import qutip as qt
from scipy.signal import windows, correlate, welch
from scipy.fft import fft, fftshift, fftfreq
from qutip import ssesolve
import matplotlib.pyplot as plt
class HeterodyneTrajectories:
    def __init__(self, H, psi0, times, C_meas, C_unobs=None,
                 Aee=None, Aaa=None, Agg=None,
                 eta=1.0, seed=None,method="hybrid"):
        
        self.H = H
        self.psi0 = psi0
        self.times = times
        self.dt = float(times[1] - times[0])
        self.steps = len(times)

        self.c = C_meas
        self.unobs = C_unobs if C_unobs is not None else []
        self.c_ops = [self.c] + self.unobs
        self.eta = eta
        self.rng = np.random.default_rng(seed)
        self.method = method.lower()
        self.Aee, self.Aaa, self.Agg = Aee, Aaa, Agg
        self.CdagC_sum = sum([op.dag() * op for op in self.c_ops])

    @classmethod
    def from_three_level_system(cls, Omega, Delta, g, gd, ga, times,
                                initial_state="g", eta=1.0, seed=None,method="hybrid"):
        Ke, Ka, Kg = qt.basis(3, 0), qt.basis(3, 1), qt.basis(3, 2)
        Aee, Aaa, Agg = Ke*Ke.dag(), Ka*Ka.dag(), Kg*Kg.dag()
        
        state_map = {"e": Ke, "a": Ka, "g": Kg}
        psi0 = state_map[initial_state].unit()

        C_eg = np.sqrt(g)  * (Kg * Ke.dag()) 
        C_ea = np.sqrt(gd) * (Ka * Ke.dag()) 
        C_ag = np.sqrt(ga) * (Kg * Ka.dag()) 

        H = 0.5 * Omega * (Ke * Kg.dag() + Kg * Ke.dag()) + Delta * Aee

        return cls(H=H, psi0=psi0, times=times, C_meas=C_eg, 
                   C_unobs=[C_ea, C_ag], Aee=Aee, Aaa=Aaa, Agg=Agg,
                   eta=eta, seed=seed, method=method)

 
    def _difusive_step(self, psi):

        # =========================
        # 1. Hamiltoniano efectivo
        # =========================

        H_eff = self.H - 0.5j * self.CdagC_sum

        dpsi = (-1j * H_eff * psi) * self.dt

        # ==================================================
        # 2. Canal medido heterodinamente (ruido complejo)
        # ==================================================

        dW1 = self.rng.normal(0, np.sqrt(self.dt))
        dW2 = self.rng.normal(0, np.sqrt(self.dt))

        dZ = (dW1 + 1j * dW2) / np.sqrt(2.0)

        c_exp = qt.expect(self.c, psi)

        # Fotocorriente heterodina
        current = np.sqrt(self.eta) * c_exp + dZ 

        # Término difusivo
        dpsi += (
            np.sqrt(self.eta)
            * (self.c - c_exp)
            * psi
            * dZ
        )

        # Drift de Itō
        dpsi += (
            self.eta
            * (
                c_exp.conjugate() * self.c
                - 0.5 * abs(c_exp)**2
            )
            * psi
            * self.dt
        )

        # ===================================================
        # 3. Canales NO medidos -> difusión Wiener continua
        # ===================================================

        for c_un in self.unobs:

            dW = self.rng.normal(0, np.sqrt(self.dt))

            c_un_exp = qt.expect(c_un, psi)

            # Término estocástico
            dpsi += (
                (c_un - c_un_exp)
                * psi
                * dW
            )

            # Drift de Itō asociado
            dpsi += (
                (
                    c_un_exp.conjugate() * c_un
                    - 0.5 * abs(c_un_exp)**2
                )
                * psi
                * self.dt
            )

        # ======================
        # 4. Renormalización
        # ======================

        psi = (psi + dpsi).unit()

        return psi, current
    
    def _hybrid_step(self, psi):

        jump_info = {
            "jumped": False,
            "channel": None
        }

        # ==========================================
        # 1. Saltos discretos no observados
        # ==========================================

        jump_probs = [
            max(
                0,
                qt.expect(c_un.dag() * c_un, psi).real * self.dt
            )
            for c_un in self.unobs
        ]

        total_p_jump = sum(jump_probs)

        rand = self.rng.random()

        if rand < total_p_jump:

            cum_p = 0

            for i, p in enumerate(jump_probs):

                cum_p += p

                if rand < cum_p:

                    psi = (self.unobs[i] * psi).unit()

                    jump_info["jumped"] = True
                    jump_info["channel"] = i

                    return psi, None, jump_info

        # ==========================================
        # 2. Evolución heterodina difusiva
        # ==========================================

        H_eff = self.H - 0.5j * self.CdagC_sum

        dpsi_det = (-1j * H_eff * psi) * self.dt

        dW1 = self.rng.normal(0, np.sqrt(self.dt))
        dW2 = self.rng.normal(0, np.sqrt(self.dt))

        dZ = (dW1 + 1j * dW2) / np.sqrt(2.0)

        c_exp = qt.expect(self.c, psi)

        current = (
            np.sqrt(self.eta) * c_exp
            + dZ #/ self.dt
        )

        dpsi_diff = (
            np.sqrt(self.eta)
            * (self.c - c_exp)
            * psi
            * dZ
        )

        dpsi_drift = (
            self.eta
            * (
                np.conjugate(c_exp) * self.c
                - 0.5 * np.abs(c_exp)**2
            )
            * psi
            * self.dt
        )

        psi = (
            psi
            + dpsi_det
            + dpsi_diff
            + dpsi_drift
        ).unit()

        return psi, current, jump_info
    
    def _step(self, psi):

        if self.method == "hybrid":
            return self._hybrid_step(psi)

        elif self.method == "diffusive":
            return self._difusive_step(psi)

        elif self.method == "qutip_like":
            return self._qutip_like_step(psi)

        else:
            raise ValueError(
                f"Método '{self.method}' no reconocido. "
                "Usa: 'hybrid', 'diffusive', o 'qutip_like'"
            )
    def simulate_single_trajectory(self):

        psi = self.psi0

        Pe = np.zeros(self.steps)
        Pa = np.zeros(self.steps)
        Pg = np.zeros(self.steps)

        J = np.zeros(self.steps, dtype=complex)

        jump_times = []
        jump_channels = []

        for i in range(self.steps):

            Pe[i] = qt.expect(self.Aee, psi)
            Pa[i] = qt.expect(self.Aaa, psi)
            Pg[i] = qt.expect(self.Agg, psi)

            if self.method == "hybrid":
                

                psi, current, jump_info = self._hybrid_step(psi)

                if jump_info["jumped"]:

                    jump_times.append(self.times[i])
                    jump_channels.append(jump_info["channel"])

            else:

                psi, current = self._step(psi)

            if current is not None:
                J[i] = current

        return {
            "Pe": Pe,
            "Pa": Pa,
            "Pg": Pg,
            "J": J,
            "jump_times": jump_times,
            "jump_channels": jump_channels
        }

    def run_multiple_trajectories(self, n_traj=100):

        all_Pe = np.zeros((n_traj, self.steps))
        all_Pa = np.zeros((n_traj, self.steps))
        all_Pg = np.zeros((n_traj, self.steps))

        all_J = np.zeros(
            (n_traj, self.steps),
            dtype=complex
        )

        # ==========================================
        # NUEVO:
        # guardar jumps de cada trayectoria
        # ==========================================

        all_jump_times = []
        all_jump_channels = []

        for k in range(n_traj):

            traj = self.simulate_single_trajectory()

            all_Pe[k] = traj["Pe"]
            all_Pa[k] = traj["Pa"]
            all_Pg[k] = traj["Pg"]

            all_J[k] = traj["J"]

            all_jump_times.append(
                traj["jump_times"]
            )

            all_jump_channels.append(
                traj["jump_channels"]
            )

            if (k + 1) % 10 == 0:
                print(f"Trayectoria {k+1}/{n_traj}")

        return {

            # ======================================
            # Promedios ensemble
            # ======================================

            "e": all_Pe.mean(axis=0),
            "a": all_Pa.mean(axis=0),
            "g": all_Pg.mean(axis=0),

            # ======================================
            # Trayectorias completas
            # ======================================

            "Pe_all": all_Pe,
            "Pa_all": all_Pa,
            "Pg_all": all_Pg,

            "J_all": all_J,

            # ======================================
            # Información de jumps
            # ======================================

            "jump_times": all_jump_times,
            "jump_channels": all_jump_channels
        }

    @staticmethod
    def compute_power_spectrum(trajectories_J, dt, method="welch", return_complex=False):
        num_traj, steps = trajectories_J.shape
        J_detrended = trajectories_J - np.mean(trajectories_J, axis=1, keepdims=True)

        if method == "welch":
            fs = 1.0 / dt
            nperseg = max(256, steps // 8)
            S_total = None
            for k in range(num_traj):
                f, Pxx = welch(J_detrended[k], fs=fs, window='hann', nperseg=nperseg,
                               noverlap=nperseg//2, detrend=False, scaling='density', 
                               return_onesided=False)
                if S_total is None: S_total = Pxx
                else: S_total += Pxx
            S_avg = S_total / num_traj
            freqs = 2 * np.pi * fftshift(f)
            S_avg = fftshift(S_avg)
        else:
            n_fft = 2 ** int(np.ceil(np.log2(2 * steps)))
            S_total = np.zeros(n_fft, dtype=np.complex128)
            for k in range(num_traj):
                J = J_detrended[k] * windows.get_window("hann", steps)
                autocorr = correlate(J, np.conjugate(J), mode='full')
                autocorr_pos = autocorr[steps - 1 : 2 * steps - 1]
                S_total += fft(autocorr_pos, n=n_fft)
            S_avg = S_total / num_traj
            freqs = fftshift(fftfreq(n_fft, dt) * 2 * np.pi)
            S_avg = fftshift(S_avg)

        S_power = np.abs(S_avg)
        return (freqs, S_power, S_avg) if return_complex else (freqs, S_power)
    def simulate_with_qutip_sme(self, ntraj=1):

        result = qt.smesolve(
            H=self.H,
            rho0=qt.ket2dm(self.psi0),
            tlist=self.times,

            # canales NO monitoreados
            c_ops=self.unobs,

            # canal monitoreado
            sc_ops=[np.sqrt(self.eta) * self.c],

            e_ops=[self.Aee, self.Aaa, self.Agg],

            heterodyne=True,
            ntraj=ntraj,

            options={
                "store_measurement": True,
            }
        )

        return result
    def plot_photocurrent_with_jumps(self, traj_data,xlim):

        

        J = traj_data["J"]

        jump_times = traj_data["jump_times"]

        plt.figure(figsize=(14,5))

        # ==========================================
        # Fotocorriente
        # ==========================================

        plt.plot(
            self.times,
            np.real(J),
            lw=1,
            label="Re[J(t)]"
        )

        # ==========================================
        # Marcar jumps
        # ==========================================

        for jt in jump_times:

            plt.axvline(
                jt,
                color='red',
                linestyle='--',
                alpha=0.7
                
            )

        plt.xlabel("t")
        plt.xlim(xlim)
        plt.ylabel("Photocurrent")

        plt.title("Heterodyne photocurrent with shelving jumps")

        plt.grid()
        plt.legend()

        plt.show()


class HeterodyneSME:

    def __init__(
        self,
        H,
        rho0,
        times,
        c_meas,
        c_ops=None,
        eta=1.0,
        seed=None
    ):

        # ==========================================
        # Sistema
        # ==========================================

        self.H = H

        self.rho0 = rho0

        self.times = times
        self.dt = float(times[1] - times[0])
        self.steps = len(times)

        # ==========================================
        # Operadores
        # ==========================================

        # canal monitoreado heterodinamente

        self.c = c_meas

        # canales NO monitoreados

        self.c_ops = c_ops if c_ops is not None else []

        # eficiencia detector

        self.eta = eta

        # RNG

        self.rng = np.random.default_rng(seed)

    # ======================================================
    # Dissipador de Lindblad
    # ======================================================

    def D(self, c, rho):

        return (
            c * rho * c.dag()
            - 0.5 * c.dag() * c * rho
            - 0.5 * rho * c.dag() * c
        )

    # ======================================================
    # Paso SME heterodino
    # ======================================================

    def step(self, rho):

        dt = self.dt

        # ==================================================
        # Wiener complejo heterodino
        # ==================================================

        dW1 = self.rng.normal(0, np.sqrt(dt))
        dW2 = self.rng.normal(0, np.sqrt(dt))

        dZ = (dW1 + 1j * dW2) / np.sqrt(2)

        # ==================================================
        # Valor esperado canal monitoreado
        # ==================================================

        c_exp = qt.expect(self.c, rho)

        # ==================================================
        # Parte determinista
        # ==================================================

        drho = -1j * (self.H * rho - rho * self.H) * dt

        # canal monitoreado

        drho += self.D(self.c, rho) * dt

        # canales NO monitoreados

        for c_un in self.c_ops:
            drho += self.D(c_un, rho) * dt

        # ==================================================
        # Innovación heterodina
        # ==================================================

        innovation = (

            (self.c * rho - c_exp * rho)
            * np.conjugate(dZ)

            +

            (rho * self.c.dag() - np.conjugate(c_exp) * rho)
            * dZ
        )

        drho += np.sqrt(self.eta) * innovation

        # ==================================================
        # Actualizar estado
        # ==================================================

        rho_next = rho + drho

        # Hermiticidad explícita

        rho_next = 0.5 * (rho_next + rho_next.dag())

        # ==================================================
        # Protección numérica
        # ==================================================

        tr = np.real(rho_next.tr())

        if tr <= 1e-14:

            rho_next = rho

        else:

            rho_next = rho_next / tr

        # ==================================================
        # Corriente heterodina
        # ==================================================

        current = (
            np.sqrt(self.eta) * c_exp
            + dZ / dt
        )

        return rho_next, current

    # ======================================================
    # UNA trayectoria SME
    # ======================================================

    def run(
        self,
        Aee=None,
        Aaa=None,
        Agg=None,
        store_rho=False
    ):

        rho = self.rho0.copy()

        # ==========================================
        # Observables
        # ==========================================

        Pe = np.zeros(self.steps)
        Pa = np.zeros(self.steps)
        Pg = np.zeros(self.steps)

        J = np.zeros(self.steps, dtype=complex)

        # ==========================================
        # Trayectoria completa rho(t)
        # ==========================================

        rho_traj = [] if store_rho else None

        # ==========================================
        # Evolución temporal
        # ==========================================

        for i in range(self.steps):

            # ======================================
            # Guardar trayectoria
            # ======================================

            if store_rho:
                rho_traj.append(rho.copy())

            # ======================================
            # Observables
            # ======================================

            if Aee is not None:
                Pe[i] = qt.expect(Aee, rho)

            if Aaa is not None:
                Pa[i] = qt.expect(Aaa, rho)

            if Agg is not None:
                Pg[i] = qt.expect(Agg, rho)

            # ======================================
            # Paso SME
            # ======================================

            rho, current = self.step(rho)

            J[i] = current

        return {

            "Pe": Pe,
            "Pa": Pa,
            "Pg": Pg,

            "J": J,

            "rho_traj": rho_traj
        }

    # ======================================================
    # MUCHAS trayectorias SME
    # ======================================================

    def run_multiple_trajectories(
        self,
        n_traj=100,
        Aee=None,
        Aaa=None,
        Agg=None,
        store_rho=False
    ):

        all_Pe = np.zeros((n_traj, self.steps))
        all_Pa = np.zeros((n_traj, self.steps))
        all_Pg = np.zeros((n_traj, self.steps))

        all_J = np.zeros(
            (n_traj, self.steps),
            dtype=complex
        )

        all_rho = [] if store_rho else None

        # ==========================================
        # Ensemble de trayectorias
        # ==========================================

        for k in range(n_traj):

            result = self.run(
                Aee=Aee,
                Aaa=Aaa,
                Agg=Agg,
                store_rho=store_rho
            )

            all_Pe[k] = result["Pe"]
            all_Pa[k] = result["Pa"]
            all_Pg[k] = result["Pg"]

            all_J[k] = result["J"]

            if store_rho:
                all_rho.append(result["rho_traj"])

            if (k + 1) % 10 == 0:
                print(f"Trajectory {k+1}/{n_traj}")

        return {

            # ======================================
            # Promedios ensemble
            # ======================================

            "e_avg": all_Pe.mean(axis=0),
            "a_avg": all_Pa.mean(axis=0),
            "g_avg": all_Pg.mean(axis=0),

            # ======================================
            # Trayectorias individuales
            # ======================================

            "Pe_all": all_Pe,
            "Pa_all": all_Pa,
            "Pg_all": all_Pg,

            # ======================================
            # Corrientes
            # ======================================

            "J_all": all_J,

            # ======================================
            # Trayectorias rho(t)
            # ======================================

            "rho_all": all_rho
        }

    # ======================================================
    # PSD
    # ======================================================

    @staticmethod
    def compute_power_spectrum(
        trajectories_J,
        dt,
        method="welch",
        return_complex=False
    ):

        num_traj, steps = trajectories_J.shape

        # ==========================================
        # remover DC
        # ==========================================

        J_detrended = (
            trajectories_J
            - np.mean(
                trajectories_J,
                axis=1,
                keepdims=True
            )
        )

        # ==========================================
        # Welch PSD
        # ==========================================

        if method == "welch":

            fs = 1.0 / dt

            nperseg = max(256, steps // 8)

            S_total = None

            for k in range(num_traj):

                f, Pxx = welch(
                    J_detrended[k],
                    fs=fs,
                    window='hann',
                    nperseg=nperseg,
                    noverlap=nperseg // 2,
                    detrend=False,
                    scaling='density',
                    return_onesided=False
                )

                if S_total is None:
                    S_total = Pxx
                else:
                    S_total += Pxx

            S_avg = S_total / num_traj

            freqs = 2 * np.pi * fftshift(f)

            S_avg = fftshift(S_avg)

        # ==========================================
        # Wiener-Khinchin directo
        # ==========================================

        else:

            n_fft = 2 ** int(np.ceil(np.log2(2 * steps)))

            S_total = np.zeros(
                n_fft,
                dtype=np.complex128
            )

            for k in range(num_traj):

                J = (
                    J_detrended[k]
                    * windows.get_window("hann", steps)
                )

                autocorr = correlate(
                    J,
                    np.conjugate(J),
                    mode='full'
                )

                autocorr_pos = autocorr[
                    steps - 1 : 2 * steps - 1
                ]

                S_total += fft(
                    autocorr_pos,
                    n=n_fft
                )

            S_avg = S_total / num_traj

            freqs = fftshift(
                fftfreq(n_fft, dt) * 2 * np.pi
            )

            S_avg = fftshift(S_avg)

        S_power = np.abs(S_avg)

        if return_complex:
            return freqs, S_power, S_avg
        else:
            return freqs, S_power