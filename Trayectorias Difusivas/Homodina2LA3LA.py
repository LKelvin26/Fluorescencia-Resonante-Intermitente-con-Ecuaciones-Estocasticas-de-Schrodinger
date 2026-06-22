import numpy as np
import qutip as qt
from scipy.signal import windows, correlate, welch
from scipy.fft import fft, fftshift, fftfreq
from qutip import ssesolve
import matplotlib.pyplot as plt

class HomodyneTrajectories:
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
        
        # Pre-calculate for efficiency
        self.CdagC_sum = sum([op.dag() * op for op in self.c_ops])
        
        # Pre-calculate unobserved jump rates for hybrid method
        self.unobs_rates = [op.dag() * op for op in self.unobs]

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

        C_eg = np.sqrt(g)  * (Kg * Ke.dag())   # Measured channel (e→g)
        C_ea = np.sqrt(gd) * (Ka * Ke.dag())   # Unobserved (e→a)
        C_ag = np.sqrt(ga) * (Kg * Ka.dag())   # Unobserved (a→g)

        H = 0.5 * Omega * (Ke * Kg.dag() + Kg * Ke.dag()) + Delta * Aee

        return cls(H=H, psi0=psi0, times=times, C_meas=C_eg, 
                   C_unobs=[C_ea, C_ag], Aee=Aee, Aaa=Aaa, Agg=Agg,
                   eta=eta, seed=seed, method=method, n_levels=3)

    def _difusive_step(self, psi, theta=0):
        """
        Homodyne detection with local oscillator phase theta.
        theta = 0: measures X quadrature (c + c†)
        theta = π/2: measures P quadrature (-i(c - c†))
        
        Uses the correct stochastic Schrödinger equation:
        d|ψ⟩ = [-iH_eff + η(e^{-iθ}c + e^{iθ}c†)⟨e^{-iθ}c + e^{iθ}c†⟩_t/2]|ψ⟩dt 
                + √η(e^{-iθ}c + e^{iθ}c† - ⟨e^{-iθ}c + e^{iθ}c†⟩_t)|ψ⟩dW
        """
        
        # Non-Hermitian Hamiltonian
        H_eff = self.H - 0.5j * self.CdagC_sum

        # Rotated measurement operator
        c_theta = np.exp(-1j * theta) * self.c
        c_theta_dag = c_theta.dag()
        meas_op = c_theta + c_theta_dag
        
        # Expectation value
        meas_exp = qt.expect(meas_op, psi).real
        
        # Wiener increment
        dW = self.rng.normal(0, np.sqrt(self.dt))
        
        # Homodyne current (real)
        current = np.sqrt(self.eta) * meas_exp + dW / np.sqrt(self.dt)
        
        # Deterministic drift
        dpsi_det = (-1j * H_eff + 0.5 * self.eta * meas_exp * meas_op) * psi * self.dt
        
        # Stochastic term
        dpsi_stoch = np.sqrt(self.eta) * (meas_op - meas_exp) * psi * dW
        
        # Update state
        psi = psi + dpsi_det + dpsi_stoch
        psi = psi.unit()
        
        # Add unobserved channels (diffusive approximation)
        for c_un in self.unobs:
            dW_un = self.rng.normal(0, np.sqrt(self.dt))
            c_un_exp = qt.expect(c_un, psi)
            
            # Stochastic term for unobserved channel
            psi += (c_un - c_un_exp) * psi * dW_un
            
            # Deterministic contribution
            psi += (c_un_exp.conjugate() * c_un - 0.5 * abs(c_un_exp)**2) * psi * self.dt
            
            psi = psi.unit()

        return psi, current
    
    def _hybrid_step(self, psi, theta=0):
        """
        Hybrid method (jumps + diffusion) for homodyne detection.
        Basado en tu implementación correcta.
        """

        jump_info = {
            "jumped": False,
            "channel": None
        }

        # ==========================================
        # 1. Check for jumps in unobserved channels
        # ==========================================

        jump_probs = []
        for rate_op in self.unobs_rates:
            prob = qt.expect(rate_op, psi).real * self.dt
            jump_probs.append(max(0, prob))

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
        # 2. No jump: diffusive evolution (como tu homodyne_step)
        # ==========================================

        # Ruido de Wiener
        dW = self.rng.normal(0.0, np.sqrt(self.dt))

        # Operador de medida rotado (como en tu código)
        c_theta = self.c * np.exp(-1j * theta)

        # Hamiltoniano efectivo
        H_eff = self.H - 0.5j * self.CdagC_sum

        # Evolución determinista + estocástica (como en tu código)
        dpsi = (-1j * H_eff * psi) * self.dt
        dpsi += np.sqrt(self.eta) * (c_theta * psi) * dW

        # Normalizar
        psi_new = (psi + dpsi).unit()

        # Calcular corriente (como en tu código)
        expectation_c = qt.expect(self.c, psi)
        expectation_X = 2 * np.real(expectation_c * np.exp(-1j * theta))
        current = np.sqrt(self.eta) * expectation_X + dW  # NOTA: dW no se divide por sqrt(dt)

        return psi_new, current, jump_info
    
    def _step(self, psi, theta=0):
        """Single step wrapper"""
        if self.method == "hybrid":
            return self._hybrid_step(psi, theta)
        elif self.method == "diffusive":
            return self._difusive_step(psi, theta)
        else:
            raise ValueError(
                f"Método '{self.method}' no reconocido. "
                "Usa: 'hybrid' o 'diffusive'"
            )
    
    def simulate_single_trajectory(self, theta=0):
        """
        Simulate a single trajectory with homodyne detection.
        
        Parameters:
        -----------
        theta : float
            Local oscillator phase (default: 0)
            theta=0: measures X quadrature (c + c†)
            theta=π/2: measures P quadrature (-i(c - c†))
        """
        
        psi = self.psi0.copy()

        # Initialize arrays based on number of levels
        Pe = np.zeros(self.steps) if self.Aee is not None else None
        Pa = np.zeros(self.steps) if self.Aaa is not None else None
        Pg = np.zeros(self.steps) if self.Agg is not None else None

        J = np.zeros(self.steps)  # Homodyne current (REAL)
        current_trace = np.zeros(self.steps)  # For storing the continuous current

        jump_times = []
        jump_channels = []

        for i in range(self.steps):

            # Store populations
            if Pe is not None:
                Pe[i] = qt.expect(self.Aee, psi).real
            if Pa is not None:
                Pa[i] = qt.expect(self.Aaa, psi).real
            if Pg is not None:
                Pg[i] = qt.expect(self.Agg, psi).real

            if self.method == "hybrid":
                psi, current, jump_info = self._hybrid_step(psi, theta)

                if jump_info["jumped"]:
                    jump_times.append(self.times[i])
                    jump_channels.append(jump_info["channel"])
            else:  # diffusive
                psi, current = self._difusive_step(psi, theta)

            if current is not None:
                J[i] = current
                current_trace[i] = current

        result = {
            "J": J, 
            "current": current_trace,
            "jump_times": jump_times, 
            "jump_channels": jump_channels
        }
        
        if Pe is not None:
            result["Pe"] = Pe
        if Pa is not None:
            result["Pa"] = Pa
        if Pg is not None:
            result["Pg"] = Pg
            
        return result

    def run_multiple_trajectories(self, n_traj=100, theta=0):
        """
        Run multiple trajectories with homodyne detection.
        
        Parameters:
        -----------
        n_traj : int
            Number of trajectories
        theta : float
            Local oscillator phase (default: 0)
        """

        all_Pe = []
        all_Pa = []
        all_Pg = []
        all_J = np.zeros((n_traj, self.steps))
        all_jump_times = []
        all_jump_channels = []

        for k in range(n_traj):
            # Reset random seed for each trajectory? No, let the RNG handle it
            traj = self.simulate_single_trajectory(theta=theta)

            if "Pe" in traj:
                all_Pe.append(traj["Pe"])
            if "Pa" in traj:
                all_Pa.append(traj["Pa"])
            if "Pg" in traj:
                all_Pg.append(traj["Pg"])

            all_J[k] = traj["J"]
            all_jump_times.append(traj["jump_times"])
            all_jump_channels.append(traj["jump_channels"])

            if (k + 1) % max(1, n_traj // 10) == 0:
                print(f"Trayectoria {k+1}/{n_traj}")

        result = {
            "J_all": all_J,
            "jump_times": all_jump_times,
            "jump_channels": all_jump_channels
        }

        # Add averages if available
        if all_Pe:
            all_Pe = np.array(all_Pe)
            result["Pe_avg"] = all_Pe.mean(axis=0)
            result["Pe_std"] = all_Pe.std(axis=0)
            result["Pe_all"] = all_Pe
            
        if all_Pa:
            all_Pa = np.array(all_Pa)
            result["Pa_avg"] = all_Pa.mean(axis=0)
            result["Pa_std"] = all_Pa.std(axis=0)
            result["Pa_all"] = all_Pa
            
        if all_Pg:
            all_Pg = np.array(all_Pg)
            result["Pg_avg"] = all_Pg.mean(axis=0)
            result["Pg_std"] = all_Pg.std(axis=0)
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
    
    
    def simulate_with_qutip_sme(self, ntraj=1, theta=0):
        """
        Simulate using QuTiP's smesolve for homodyne detection.
        """
        # For homodyne, we need to specify the measurement operator
        # as sc_ops = [√(η/2) * (e^{-iθ}c + e^{iθ}c†)]
        # The factor of 1/√2 ensures proper normalization for QuTiP
        
        c_theta = np.exp(-1j * theta) * self.c
        meas_op = np.sqrt(self.eta / 2) * (c_theta + c_theta.dag())
        
        result = qt.smesolve(
            H=self.H,
            rho0=qt.ket2dm(self.psi0),
            tlist=self.times,
            c_ops=self.unobs,
            sc_ops=[meas_op],
            e_ops=[op for op in [self.Aee, self.Aaa, self.Agg] if op is not None],
            ntraj=ntraj,
            options={"store_measurement": True}
        )

        return result
    
    def plot_photocurrent_with_jumps(self, traj_data, xlim=None, theta=0):
        """
        Plot homodyne photocurrent with jumps.
        """
        J = traj_data["J"]
        jump_times = traj_data.get("jump_times", [])
        
        plt.figure(figsize=(14, 5))
        plt.plot(self.times, J, 'k-', lw=1, label=f'Homodyne current (θ={theta/np.pi:.2f}π)')

        for jt in jump_times:
            plt.axvline(jt, color='red', linestyle='--', alpha=0.5, linewidth=0.8)

        plt.xlabel("Time", fontsize=14)
        if xlim is not None:
            plt.xlim(xlim)
        plt.ylabel("Current I(t)", fontsize=14)
        plt.title(f"Homodyne Photocurrent (θ={theta/np.pi:.2f}π)", fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.show()


# ============================================
# EJEMPLOS DE USO
# ============================================
if __name__ == "__main__":
    
    # Parámetros
    times = np.linspace(0, 20, 2000)
    
    print("="*60)
    print("HOMODYNE DETECTION EXAMPLES")
    print("="*60)
    
    # ============================================
    # SISTEMA DE 2 NIVELES con diferentes fases
    # ============================================
    print("\n▶ Simulando sistema de 2 niveles con homodina...")
    Omega = 1.0
    Gamma = 0.5
    
    two_level = HomodyneTrajectories.from_two_level_system(
        Omega=Omega, Gamma=Gamma, times=times,
        initial_state="e", eta=0.8, seed=42, method="diffusive"
    )
    
    # Simular con diferentes fases del oscilador local
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    thetas = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    
    for idx, theta in enumerate(thetas):
        row = idx // 2
        col = idx % 2
        
        traj = two_level.simulate_single_trajectory(theta=theta)
        
        axes[row, col].plot(times, traj["J"], 'b-', linewidth=0.8)
        axes[row, col].set_xlabel('Time', fontsize=12)
        axes[row, col].set_ylabel('Current I(t)', fontsize=12)
        axes[row, col].set_title(f'θ = {theta/np.pi:.2f}π', fontsize=14)
        axes[row, col].grid(True, alpha=0.3)
        axes[row, col].set_xlim([0, 10])
    
    plt.suptitle(f'2-Level System - Homodyne Detection (Ω={Omega}, Γ={Gamma})', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    # ============================================
    # SISTEMA DE 3 NIVELES (Hybrid method)
    # ============================================
    print("\n▶ Simulando sistema de 3 niveles con homodina (método híbrido)...")
    three_level = HomodyneTrajectories.from_three_level_system(
        Omega=1.0, Delta=0.0, g=1.0, gd=0.1, ga=0.05, times=times,
        initial_state="e", eta=0.8, seed=42, method="hybrid"
    )
    
    # Comparar diferentes fases
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
    
    for idx, theta in enumerate(thetas):
        row = idx // 2
        col = idx % 2
        
        traj = three_level.simulate_single_trajectory(theta=theta)
        
        axes2[row, col].plot(times, traj["J"], 'k-', linewidth=0.8, alpha=0.7)
        axes2[row, col].set_xlabel('Time', fontsize=12)
        axes2[row, col].set_ylabel('Current I(t)', fontsize=12)
        axes2[row, col].set_title(f'θ = {theta/np.pi:.2f}π', fontsize=14)
        axes2[row, col].grid(True, alpha=0.3)
        axes2[row, col].set_xlim([0, 15])
        
        # Marcar población excitada en segundo eje
        ax2_twin = axes2[row, col].twinx()
        ax2_twin.plot(times, traj["Pe"], 'r-', alpha=0.5, linewidth=1)
        ax2_twin.set_ylabel('P(e)', fontsize=10, color='red')
        ax2_twin.tick_params(axis='y', labelcolor='red')
        ax2_twin.set_ylim([-0.05, 1.05])
        
        # Marcar saltos cuánticos
        for jt in traj["jump_times"]:
            axes2[row, col].axvline(jt, color='red', linestyle='--', alpha=0.3, linewidth=0.5)
    
    plt.suptitle(f'3-Level System - Homodyne Detection (Ω={Omega})', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    print("\n✓ Simulaciones completadas")
    print("\nNOTA: La fase θ del oscilador local permite medir diferentes cuadraturas:")
    print("  • θ = 0    : Mide X = (c + c†)")
    print("  • θ = π/2  : Mide P = -i(c - c†)")