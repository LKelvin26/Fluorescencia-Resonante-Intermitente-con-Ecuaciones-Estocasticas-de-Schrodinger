import numpy as np
import qutip as qt
from scipy.signal import windows, correlate, welch
from scipy.fft import fft, fftshift, fftfreq
from qutip import ssesolve
import matplotlib.pyplot as plt

class HeterodyneTrajectories:
    def __init__(self, H, psi0, times, C_meas, C_unobs=None,
                 Aee=None, Aaa=None, Agg=None,
                 eta=1.0, seed=None, method="hybrid", n_levels=3):
        
        self.H = H
        self.psi0 = psi0
        self.times = times
        self.dt = float(times[1] - times[0])
        self.steps = len(times)
        self.n_levels = n_levels

        self.c = C_meas
        self.unobs = C_unobs if C_unobs is not None else []
        self.c_ops = [self.c] + self.unobs
        self.eta = eta
        self.rng = np.random.default_rng(seed)
        self.method = method.lower()
        self.Aee, self.Aaa, self.Agg = Aee, Aaa, Agg
        self.CdagC_sum = sum([op.dag() * op for op in self.c_ops])

    @classmethod
    def from_two_level_system(cls, Omega, Gamma, times,
                              initial_state="g", eta=1.0, seed=None, 
                              method="hybrid"):
        """Create a two-level system (ground |g> and excited |e>)"""
        
        # Define states
        Ke = qt.basis(2, 0)  # excited state
        Kg = qt.basis(2, 1)  # ground state
        
        # Projectors
        Aee = Ke * Ke.dag()
        Agg = Kg * Kg.dag()
        
        # Initial state
        state_map = {"e": Ke, "g": Kg}
        psi0 = state_map[initial_state].unit()
        
        # Measurement operator (spontaneous emission from excited to ground)
        C_meas = np.sqrt(Gamma) * (Kg * Ke.dag())
        
        # Hamiltonian (Rabi driving)
        H = 0.5 * Omega * (Ke * Kg.dag() + Kg * Ke.dag())
        
        # No unobserved channels for simple two-level system
        C_unobs = []
        
        return cls(H=H, psi0=psi0, times=times, C_meas=C_meas, 
                   C_unobs=C_unobs, Aee=Aee, Aaa=None, Agg=Agg,
                   eta=eta, seed=seed, method=method, n_levels=2)

    @classmethod
    def from_three_level_system(cls, Omega, Delta, g, gd, ga, times,
                                initial_state="g", eta=1.0, seed=None,
                                method="hybrid"):
        """Create a three-level system with ground |g>, excited |e>, and shelving |a>"""
        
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
                   eta=eta, seed=seed, method=method, n_levels=3)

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
            + dZ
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

        # Initialize arrays based on number of levels
        Pe = np.zeros(self.steps) if self.Aee is not None else None
        Pa = np.zeros(self.steps) if self.Aaa is not None else None
        Pg = np.zeros(self.steps) if self.Agg is not None else None

        J = np.zeros(self.steps, dtype=complex)

        jump_times = []
        jump_channels = []

        for i in range(self.steps):

            # Store populations
            if Pe is not None:
                Pe[i] = qt.expect(self.Aee, psi)
            if Pa is not None:
                Pa[i] = qt.expect(self.Aaa, psi)
            if Pg is not None:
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

        result = {"J": J, "jump_times": jump_times, "jump_channels": jump_channels}
        
        if Pe is not None:
            result["Pe"] = Pe
        if Pa is not None:
            result["Pa"] = Pa
        if Pg is not None:
            result["Pg"] = Pg
            
        return result

    def run_multiple_trajectories(self, n_traj=100):

        all_Pe = []
        all_Pa = []
        all_Pg = []
        all_J = np.zeros((n_traj, self.steps), dtype=complex)
        all_jump_times = []
        all_jump_channels = []

        for k in range(n_traj):
            traj = self.simulate_single_trajectory()

            if "Pe" in traj:
                all_Pe.append(traj["Pe"])
            if "Pa" in traj:
                all_Pa.append(traj["Pa"])
            if "Pg" in traj:
                all_Pg.append(traj["Pg"])

            all_J[k] = traj["J"]
            all_jump_times.append(traj["jump_times"])
            all_jump_channels.append(traj["jump_channels"])

            if (k + 1) % 10 == 0:
                print(f"Trayectoria {k+1}/{n_traj}")

        result = {
            "J_all": all_J,
            "jump_times": all_jump_times,
            "jump_channels": all_jump_channels
        }

        # Add averages if available
        if all_Pe:
            all_Pe = np.array(all_Pe)
            result["e"] = all_Pe.mean(axis=0)
            result["Pe_all"] = all_Pe
            
        if all_Pa:
            all_Pa = np.array(all_Pa)
            result["a"] = all_Pa.mean(axis=0)
            result["Pa_all"] = all_Pa
            
        if all_Pg:
            all_Pg = np.array(all_Pg)
            result["g"] = all_Pg.mean(axis=0)
            result["Pg_all"] = all_Pg

        return result

    @staticmethod
    def compute_power_spectrum(trajectories_J, dt, method="welch", return_complex=False, return_autocorr=False):
        """
        Calcula el espectro de potencia y opcionalmente la autocorrelación de las trayectorias.

        Parameters:
        -----------
        trajectories_J : ndarray
            Array de forma (num_traj, steps) con las fotocorrientes
        dt : float
            Paso temporal
        method : str
            "welch" para método de Welch, "fft" para FFT directa
        return_complex : bool
            Si es True, retorna también el espectro complejo
        return_autocorr : bool
            Si es True, retorna también la autocorrelación promediada

        Returns:
        --------
        freqs : ndarray
            Frecuencias angulares (rad/s)
        S_power : ndarray
            Espectro de potencia
        S_avg : ndarray (opcional)
            Espectro complejo (solo si return_complex=True)
        autocorr_avg : ndarray (opcional)
            Autocorrelación promediada (solo si return_autocorr=True)
        autocorr_times : ndarray (opcional)
            Tiempos para la autocorrelación (solo si return_autocorr=True)
        """
        num_traj, steps = trajectories_J.shape
        J_detrended = trajectories_J - np.mean(trajectories_J, axis=1, keepdims=True)

        # Calcular autocorrelación si se solicita
        if return_autocorr:
            autocorr_total = np.zeros(2 * steps - 1, dtype=np.complex128)
            for k in range(num_traj):
                autocorr = correlate(J_detrended[k], np.conjugate(J_detrended[k]), mode='full')
                autocorr_total += autocorr
            autocorr_avg = autocorr_total / num_traj
            # Tiempos para la autocorrelación
            autocorr_times = np.arange(-steps + 1, steps) * dt

    # Calcular espectro de potencia
        if method == "welch":
            fs = 1.0 / dt
            nperseg = max(256, steps // 8)
            S_total = None
            for k in range(num_traj):
                f, Pxx = welch(J_detrended[k], fs=fs, window='hann', nperseg=nperseg,
                               noverlap=nperseg//2, detrend=False, scaling='density', 
                               return_onesided=False)
                if S_total is None: 
                    S_total = Pxx
                else: 
                    S_total += Pxx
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

        # Construir el retorno según lo solicitado
        if return_complex and return_autocorr:
            return freqs, S_power, S_avg, autocorr_avg, autocorr_times
        elif return_complex:
            return freqs, S_power, S_avg
        elif return_autocorr:
            return freqs, S_power, autocorr_avg, autocorr_times
        else:
            return freqs, S_power

    
    def simulate_with_qutip_sme(self, ntraj=1):

        result = qt.smesolve(
            H=self.H,
            rho0=qt.ket2dm(self.psi0),
            tlist=self.times,
            c_ops=self.unobs,
            sc_ops=[np.sqrt(self.eta) * self.c],
            e_ops=[op for op in [self.Aee, self.Aaa, self.Agg] if op is not None],
            heterodyne=True,
            ntraj=ntraj,
            options={"store_measurement": True}
        )

        return result
    
    def plot_photocurrent_with_jumps(self, traj_data, xlim):
        J = traj_data["J"]
        jump_times = traj_data["jump_times"]

        plt.figure(figsize=(14,5))
        plt.plot(self.times, np.real(J), lw=1, label="Re[J(t)]")

        for jt in jump_times:
            plt.axvline(jt, color='red', linestyle='--', alpha=0.7)

        plt.xlabel("t")
        plt.xlim(xlim)
        plt.ylabel("Photocurrent")
        plt.title("Heterodyne photocurrent with shelving jumps")
        plt.grid()
        plt.legend()
        plt.show()


# Ejemplo de uso con sistema de 2 niveles:
if __name__ == "__main__":
    # Parámetros
    times = np.linspace(0, 20, 2000)
    
    # Sistema de 2 niveles
    print("Simulando sistema de 2 niveles...")
    Omega = 1.0  # Frecuencia de Rabi
    Gamma = 0.5  # Tasa de decaimiento
    
    two_level = HeterodyneTrajectories.from_two_level_system(
        Omega=Omega, Gamma=Gamma, times=times,
        initial_state="e", eta=0.8, seed=42, method="hybrid"
    )
    
    # Simular una trayectoria
    traj_2level = two_level.simulate_single_trajectory()
    
    # Graficar resultados
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 1, 1)
    plt.plot(times, traj_2level["Pe"], label="P(e)")
    plt.plot(times, traj_2level["Pg"], label="P(g)")
    plt.xlabel("Time")
    plt.ylabel("Population")
    plt.legend()
    plt.title("Two-level system dynamics")
    plt.grid()
    
    plt.subplot(2, 1, 2)
    plt.plot(times, np.real(traj_2level["J"]))
    plt.xlabel("Time")
    plt.ylabel("Photocurrent")
    plt.title("Heterodyne photocurrent")
    plt.grid()
    plt.tight_layout()
    plt.show()
    
    # Sistema de 3 niveles (tu código original)
    print("\nSimulando sistema de 3 niveles...")
    three_level = HeterodyneTrajectories.from_three_level_system(
        Omega=1.0, Delta=0.0, g=1.0, gd=0.1, ga=0.05, times=times,
        initial_state="e", eta=0.8, seed=42, method="hybrid"
    )
    
    traj_3level = three_level.simulate_single_trajectory()
    
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 1, 1)
    plt.plot(times, traj_3level["Pe"], label="P(e)")
    plt.plot(times, traj_3level["Pa"], label="P(a)")
    plt.plot(times, traj_3level["Pg"], label="P(g)")
    plt.xlabel("Time")
    plt.ylabel("Population")
    plt.legend()
    plt.title("Three-level system dynamics")
    plt.grid()
    
    plt.subplot(2, 1, 2)
    plt.plot(times, np.real(traj_3level["J"]))
    plt.xlabel("Time")
    plt.ylabel("Photocurrent")
    plt.title("Heterodyne photocurrent")
    plt.grid()
    plt.tight_layout()
    plt.show()