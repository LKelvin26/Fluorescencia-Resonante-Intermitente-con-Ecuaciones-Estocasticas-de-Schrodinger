import numpy as np
import qutip as qt
import numpy as np
import qutip as qt


# ============================================================
# SISTEMA ATÓMICO
# ============================================================

class AtomicSystem:

    def __init__(self, level_scheme="2LA"):

        self.level_scheme = level_scheme

        # =====================================================
        # 2 NIVELES
        # =====================================================

        if level_scheme == "2LA":

            self.N = 2

            # Base
            self.e = qt.basis(self.N, 0)
            self.g = qt.basis(self.N, 1)

            # Proyectores
            self.Aee = self.e * self.e.dag()
            self.Agg = self.g * self.g.dag()

            # Operadores de transición
            self.Aeg = self.e * self.g.dag()
            self.Age = self.g * self.e.dag()

            # Observables
            self.pop_ops = {
                "e": self.Aee,
                "g": self.Agg
            }

        # =====================================================
        # 3 NIVELES
        # =====================================================

        elif level_scheme == "3LA":

            self.N = 3

            # Base
            self.e = qt.basis(self.N, 0)
            self.a = qt.basis(self.N, 1)
            self.g = qt.basis(self.N, 2)

            # Proyectores
            self.Aee = self.e * self.e.dag()
            self.Aaa = self.a * self.a.dag()
            self.Agg = self.g * self.g.dag()

            # Operadores de transición
            self.Aeg = self.e * self.g.dag()
            self.Age = self.g * self.e.dag()

            self.Aea = self.e * self.a.dag()
            self.Aae = self.a * self.e.dag()

            self.Aga = self.g * self.a.dag()
            self.Aag = self.a * self.g.dag()

            # Observables
            self.pop_ops = {
                "e": self.Aee,
                "a": self.Aaa,
                "g": self.Agg
            }

        else:
            raise ValueError(
                "level_scheme debe ser '2LA' o '3LA'"
            )


# ============================================================
# HETERODYNE TRAJECTORIES
# ============================================================

class HeterodyneTrajectories:

    """
    Trayectorias cuánticas heterodinas
    para sistemas de 2 y 3 niveles.
    """

    # ========================================================
    # CONSTRUCTOR GENERAL
    # ========================================================

    def __init__(
        self,
        atom,
        H,
        psi0,
        times,
        C_meas,
        C_unobs=None,
        eta=1.0,
        use_hybrid_jumps=True,
        seed=None
    ):

        self.atom = atom

        self.level_scheme = atom.level_scheme
        self.pop_ops = atom.pop_ops

        self.H = H
        self.psi0 = psi0

        self.times = times
        self.dt = float(times[1] - times[0])
        self.steps = len(times)

        self.c = C_meas

        self.unobs = (
            C_unobs if C_unobs is not None else []
        )

        self.eta = eta

        self.use_hybrid = (
            use_hybrid_jumps
            and self.level_scheme == "3LA"
        )

        self.rng = np.random.default_rng(seed)

        # H_eff
        self.CdagC_sum = self.c.dag() * self.c

        for Cu in self.unobs:
            self.CdagC_sum += Cu.dag() * Cu

    # ========================================================
    # FACTORY: 2 NIVELES
    # ========================================================

    @classmethod
    def from_two_level_system(
        cls,
        Omega,
        Delta,
        g,
        times,
        initial_state="g",
        eta=1.0,
        seed=None
    ):

        atom = AtomicSystem("2LA")

        H = (
            -Delta * atom.Aee
            + 0.5 * Omega * (
                atom.Aeg + atom.Age
            )
        )

        # Estado inicial
        if initial_state == "g":
            psi0 = atom.g

        elif initial_state == "e":
            psi0 = atom.e

        else:
            raise ValueError(
                "Estado inicial inválido"
            )

        return cls(
            atom=atom,
            H=H,
            psi0=psi0,
            times=times,
            C_meas=np.sqrt(g) * atom.Age,
            C_unobs=[],
            eta=eta,
            use_hybrid_jumps=False,
            seed=seed
        )

    # ========================================================
    # FACTORY: 3 NIVELES
    # ========================================================

    @classmethod
    def from_three_level_system(
        cls,
        Omega,
        Delta,
        g,
        gd,
        ga,
        times,
        initial_state="g",
        eta=1.0,
        use_hybrid_jumps=True,
        seed=None
    ):

        atom = AtomicSystem("3LA")

        H = (
            -Delta * atom.Aee
            + 0.5 * Omega * (
                atom.Aeg + atom.Age
            )
        )

        # Estado inicial
        if initial_state == "g":
            psi0 = atom.g

        elif initial_state == "e":
            psi0 = atom.e

        elif initial_state == "a":
            psi0 = atom.a

        else:
            raise ValueError(
                "Estado inicial inválido"
            )

        C_meas = np.sqrt(g) * atom.Age

        C_unobs = [
            np.sqrt(gd) * atom.Aae,
            np.sqrt(ga) * atom.Aag
        ]

        return cls(
            atom=atom,
            H=H,
            psi0=psi0,
            times=times,
            C_meas=C_meas,
            C_unobs=C_unobs,
            eta=eta,
            use_hybrid_jumps=use_hybrid_jumps,
            seed=seed
        )

    # ========================================================
    # PASO DIFUSIVO
    # ========================================================

    def _diffusive_step(self, psi):

        dW1 = self.rng.normal(
            0.0,
            np.sqrt(self.dt)
        )

        dW2 = self.rng.normal(
            0.0,
            np.sqrt(self.dt)
        )

        dZ = (
            dW1 + 1j * dW2
        ) / np.sqrt(2.0)

        H_eff = (
            self.H
            - 0.5j * self.CdagC_sum
        )

        dpsi = (
            -1j * H_eff * psi
        ) * self.dt

        dpsi += (
            np.sqrt(self.eta)
            * (self.c * psi)
            * dZ
        )

        psi_new = (psi + dpsi).unit()

        return psi_new, dZ

    # ========================================================
    # SALTOS POISSON
    # ========================================================

    def _poisson_jumps_unobserved(self, psi):

        for Cu in self.unobs:

            rate = float(
                (
                    psi.dag()
                    * Cu.dag()
                    * Cu
                    * psi
                ).real
            )

            dp = max(
                0.0,
                rate * self.dt
            )

            if self.rng.random() < dp:

                psi = (
                    Cu * psi
                ).unit()

        return psi

    # ========================================================
    # UNA TRAYECTORIA
    # ========================================================

    def simulate_single_trajectory(self):

        psi = self.psi0

        # ----------------------------------------------------
        # Observables
        # ----------------------------------------------------

        populations = {}

        for key in self.pop_ops.keys():

            populations[key] = np.zeros(
                self.steps
            )

        photocurrent_real = np.zeros(
            self.steps
        )

        photocurrent_imag = np.zeros(
            self.steps
        )

        expectation_c = np.zeros(
            self.steps,
            dtype=complex
        )

        dZ_history = np.zeros(
            self.steps,
            dtype=complex
        )

        # ----------------------------------------------------
        # Evolución
        # ----------------------------------------------------

        for i in range(self.steps):

            # Heterodina
            psi, dZ = self._diffusive_step(psi)

            dZ_history[i] = dZ

            # Saltos híbridos
            if self.use_hybrid:

                psi = (
                    self._poisson_jumps_unobserved(
                        psi
                    )
                )

            # -----------------------------------------------
            # Poblaciones
            # -----------------------------------------------

            for key, op in self.pop_ops.items():

                populations[key][i] = qt.expect(
                    op,
                    psi
                )

            # -----------------------------------------------
            # Señal heterodina
            # -----------------------------------------------

            expectation_c[i] = qt.expect(
                self.c,
                psi
            )

            signal_factor = 1.0

            # Shelving
            if self.level_scheme == "3LA":

                signal_factor = (
                    1.0
                    - populations["a"][i]
                )

            photocurrent_real[i] = (
                signal_factor
                * np.sqrt(self.eta)
                * expectation_c[i].real
                + dZ.real
            )

            photocurrent_imag[i] = (
                signal_factor
                * np.sqrt(self.eta)
                * expectation_c[i].imag
                + dZ.imag
            )

        # ----------------------------------------------------
        # Output
        # ----------------------------------------------------

        results = {

            "photocurrent_real":
                photocurrent_real,

            "photocurrent_imag":
                photocurrent_imag,

            "expectation_c":
                expectation_c,

            "dZ_history":
                dZ_history
        }

        # Agregar poblaciones
        for key in populations:

            results[f"P{key}"] = (
                populations[key]
            )

        return results

    # ========================================================
    # MUCHAS TRAYECTORIAS
    # ========================================================

    def run_multiple_trajectories(
        self,
        n_traj=50
    ):

        # ----------------------------------------------------
        # Inicialización
        # ----------------------------------------------------

        all_populations = {}

        for key in self.pop_ops.keys():

            all_populations[key] = np.zeros(
                (n_traj, self.steps)
            )

        all_photocurrent_real = np.zeros(
            (n_traj, self.steps)
        )

        all_photocurrent_imag = np.zeros(
            (n_traj, self.steps)
        )

        all_expectation_c = np.zeros(
            (n_traj, self.steps),
            dtype=complex
        )

        all_dZ_history = np.zeros(
            (n_traj, self.steps),
            dtype=complex
        )

        # ----------------------------------------------------
        # Simulación
        # ----------------------------------------------------

        for k in range(n_traj):

            tr = self.simulate_single_trajectory()

            for key in self.pop_ops.keys():

                all_populations[key][k] = (
                    tr[f"P{key}"]
                )

            all_photocurrent_real[k] = (
                tr["photocurrent_real"]
            )

            all_photocurrent_imag[k] = (
                tr["photocurrent_imag"]
            )

            all_expectation_c[k] = (
                tr["expectation_c"]
            )

            all_dZ_history[k] = (
                tr["dZ_history"]
            )

            print(
                f"Trayectoria {k+1}/{n_traj}",
                end="\r"
            )

        # ----------------------------------------------------
        # Estadística
        # ----------------------------------------------------

        stats = {

            "time":
                self.times,

            "avg_photocurrent_real":
                all_photocurrent_real.mean(axis=0),

            "avg_photocurrent_imag":
                all_photocurrent_imag.mean(axis=0),

            "avg_expectation_c":
                all_expectation_c.mean(axis=0),

            "traj_photocurrent_real":
                all_photocurrent_real,

            "traj_photocurrent_imag":
                all_photocurrent_imag,

            "traj_dZ_history":
                all_dZ_history,
        }

        # Poblaciones
        for key in self.pop_ops.keys():

            stats[f"avg_P{key}"] = (
                all_populations[key].mean(axis=0)
            )

            stats[f"traj_P{key}"] = (
                all_populations[key]
            )

            stats[f"std_P{key}"] = (
                all_populations[key].std(axis=0)
            )

        return stats
    # ===================== TRAYECTORIAS HOMODINAS =====================
class HomodyneTrajectories:
    """
    Unravelling difusivo (homodina) para el canal medido c = sqrt(g)*A_ge,
    con opción de saltos Poisson en los canales no observados (híbrido).
    - El canal medido tiene ruido difusivo REAL (dW)
    - Los canales no observados: drift + saltos opcionales
    """
    def __init__(self, H, psi0, times, C_meas, C_unobs=None, eta=1.0, theta=0.0, 
                 use_hybrid_jumps=True, seed=None):
        self.H = H
        self.psi0 = psi0
        self.times = times
        self.dt = float(times[1] - times[0])
        self.steps = len(times)
        self.c = C_meas
        self.unobs = C_unobs if C_unobs is not None else []
        self.eta = eta
        self.theta = theta  # Fase del oscilador local
        self.use_hybrid = use_hybrid_jumps
        self.rng = np.random.default_rng(seed)

        # H_eff incluye TODOS los canales
        self.CdagC_sum = self.c.dag() * self.c
        for Cu in self.unobs:
            self.CdagC_sum = self.CdagC_sum + Cu.dag() * Cu

    def _homodyne_step(self, psi):
        """
        Paso Euler-Maruyama para homodina:
            d|psi> = [ -i H_eff dt + sqrt(eta) * (c e^{-iθ} dW) ] |psi>
        Donde dW ~ N(0, dt)
        """
        dW = self.rng.normal(0.0, np.sqrt(self.dt))
        
        # Operador de medida para la cuadratura específica
        c_theta = self.c * np.exp(-1j * self.theta)
        
        H_eff = self.H - 0.5j * self.CdagC_sum
        dpsi = (-1j * H_eff * psi) * self.dt
        dpsi += np.sqrt(self.eta) * (c_theta * psi) * dW

        psi_new = (psi + dpsi).unit()
        return psi_new, dW

    def _poisson_jumps_unobserved(self, psi):
        """
        Salto MCWF para cada canal NO observado.
        """
        for Cu in self.unobs:
            rate = float((psi.dag() * Cu.dag() * Cu * psi).real)
            dp = max(0.0, rate * self.dt)
            if self.rng.random() < dp:
                psi = (Cu * psi).unit()
        return psi

    def simulate_single_trajectory(self):
        psi = self.psi0
        Pe = np.zeros(self.steps)
        Pa = np.zeros(self.steps)
        Pg = np.zeros(self.steps)
        photocurrent = np.zeros(self.steps)  # Solo una fotocorriente real
        expectation_X = np.zeros(self.steps) # Valor esperado de la cuadratura X_theta
        dW_history = np.zeros(self.steps)    # Historial de ruido real

        for i in range(self.steps):
            # Medido: paso difusivo homodino
            psi, dW = self._homodyne_step(psi)
            dW_history[i] = dW

            # No observados: saltos opcionales
            if self.use_hybrid:
                psi = self._poisson_jumps_unobserved(psi)

            # Observables
            Pe[i] = qt.expect(Aee, psi)
            Pa[i] = qt.expect(Aaa, psi)
            Pg[i] = qt.expect(Agg, psi)
            
            # Valor esperado de la cuadratura X_theta = c e^{-iθ} + c^† e^{iθ}
            expectation_c = qt.expect(self.c, psi)
            expectation_X[i] = 2 * np.real(expectation_c * np.exp(-1j * self.theta))
            
            # Fotocorriente homodina: I(t) = sqrt(eta) * <X_theta> + dW/dt
            photocurrent[i] = np.sqrt(self.eta) * expectation_X[i] + dW/ np.sqrt(self.dt)

        return {
            "Pe": Pe, 
            "Pa": Pa, 
            "Pg": Pg,
            "photocurrent": photocurrent,
            "expectation_X": expectation_X,
            "dW_history": dW_history
        }

    def run_multiple_trajectories(self, n_traj=50):
        all_Pe = np.zeros((n_traj, self.steps))
        all_Pa = np.zeros((n_traj, self.steps))
        all_Pg = np.zeros((n_traj, self.steps))
        all_photocurrent = np.zeros((n_traj, self.steps))
        all_expectation_X = np.zeros((n_traj, self.steps))
        all_dW_history = np.zeros((n_traj, self.steps))

        for k in range(n_traj):
            tr = self.simulate_single_trajectory()
            all_Pe[k] = tr["Pe"]
            all_Pa[k] = tr["Pa"]
            all_Pg[k] = tr["Pg"]
            all_photocurrent[k] = tr["photocurrent"]
            all_expectation_X[k] = tr["expectation_X"]
            all_dW_history[k] = tr["dW_history"]
            print(f"Trayectoria {k+1}/{n_traj}", end="\r")

        stats = {
            "time": self.times,
            "avg_Pe": all_Pe.mean(axis=0),
            "avg_Pa": all_Pa.mean(axis=0),
            "avg_Pg": all_Pg.mean(axis=0),
            "avg_photocurrent": all_photocurrent.mean(axis=0),
            "avg_expectation_X": all_expectation_X.mean(axis=0),
            "traj_Pe": all_Pe,
            "traj_Pa": all_Pa,
            "traj_Pg": all_Pg,
            "traj_photocurrent": all_photocurrent,
            "traj_dW_history": all_dW_history,
            "std_Pe": all_Pe.std(axis=0),
            "std_Pa": all_Pa.std(axis=0),
            "std_Pg": all_Pg.std(axis=0),
            "std_photocurrent": all_photocurrent.std(axis=0),
        }
        return stats
    

import numpy as np
from scipy.signal import windows, correlate, welch
from scipy.fft import fft, fftshift, fftfreq

def compute_power_spectrum_complex(trajectories_J, dt, method="welch", return_complex=False):
    """
    Calcula el espectro de potencia de la corriente heterodina COMPLEJA.
    trajectories_J : array (n_traj, N) de corrientes complejas J(t)
    dt : paso temporal
    method : 'fft' (autocorrelación) o 'welch'
    return_complex : si True devuelve S_avg (complejo) además de la magnitud
    Retorna: freqs (rad/s), S_power (no normalizado), (opcional) S_avg (complejo)
    """
    num_traj, steps = trajectories_J.shape

    # Remover DC (valor medio) en cada trayectoria
    J_detrended = trajectories_J - np.mean(trajectories_J, axis=1, keepdims=True)

    if method == "welch":
        fs = 1.0 / dt
        nperseg = max(256, steps // 8)
        S_total = None
        for k in range(num_traj):
            f, Pxx = welch(J_detrended[k],
                           fs=fs,
                           window='hann',
                           nperseg=nperseg,
                           noverlap=nperseg//2,
                           detrend=False,
                           scaling='density',    # PSD en unidades físicas (p.ej. V^2/Hz)
                           return_onesided=False)
            if S_total is None:
                S_total = Pxx
            else:
                S_total += Pxx
        S_avg = S_total / num_traj
        freqs = 2 * np.pi * fftshift(f)  # pasa a rad/s
        S_avg = fftshift(S_avg)
    else:
        # Método autocorrelación directo
        n_fft = 2 ** int(np.ceil(np.log2(2 * steps)))
        S_total = np.zeros(n_fft, dtype=np.complex128)
        for k in range(num_traj):
            J = J_detrended[k]
            win = windows.get_window("hann", steps)
            J = J * win
            autocorr = correlate(J, np.conjugate(J), mode='full')
            positive_lags = np.arange(steps - 1, 2 * steps - 1)
            autocorr_pos = autocorr[positive_lags]
            S_w = fft(autocorr_pos, n=n_fft)
            S_total += S_w
        S_avg = S_total / num_traj
        freqs = fftfreq(n_fft, dt) * 2 * np.pi
        S_avg = fftshift(S_avg)
        freqs = fftshift(freqs)

    # Espectro de potencia total (magnitud al cuadrado) SIN normalizar
    S_power = np.abs(S_avg)
    #S_power /= np.max(S_power)

    if return_complex:
        return freqs, S_power, S_avg
    else:
        return freqs, S_power
    
import numpy as np
from scipy.signal import windows, correlate, welch
from scipy.fft import fft, fftshift, fftfreq

def compute_power_spectrum_complex(trajectories_J, dt, method="welch", return_complex=False):
    """
    Calcula el espectro de potencia de la corriente heterodina COMPLEJA.
    trajectories_J : array (n_traj, N) de corrientes complejas J(t)
    dt : paso temporal
    method : 'fft' (autocorrelación) o 'welch'
    return_complex : si True devuelve S_avg (complejo) además de la magnitud
    Retorna: freqs (rad/s), S_power (no normalizado), (opcional) S_avg (complejo)
    """
    num_traj, steps = trajectories_J.shape

    # Remover DC (valor medio) en cada trayectoria
    J_detrended = trajectories_J - np.mean(trajectories_J, axis=1, keepdims=True)

    if method == "welch":
        fs = 1.0 / dt
        nperseg = max(256, steps // 8)
        S_total = None
        for k in range(num_traj):
            f, Pxx = welch(J_detrended[k],
                           fs=fs,
                           window='hann',
                           nperseg=nperseg,
                           noverlap=nperseg//2,
                           detrend=False,
                           scaling='density',    # PSD en unidades físicas (p.ej. V^2/Hz)
                           return_onesided=False)
            if S_total is None:
                S_total = Pxx
            else:
                S_total += Pxx
        S_avg = S_total / num_traj
        freqs = 2 * np.pi * fftshift(f)  # pasa a rad/s
        S_avg = fftshift(S_avg)
    else:
        # Método autocorrelación directo
        n_fft = 2 ** int(np.ceil(np.log2(2 * steps)))
        S_total = np.zeros(n_fft, dtype=np.complex128)
        for k in range(num_traj):
            J = J_detrended[k]
            win = windows.get_window("hann", steps)
            J = J * win
            autocorr = correlate(J, np.conjugate(J), mode='full')
            positive_lags = np.arange(steps - 1, 2 * steps - 1)
            autocorr_pos = autocorr[positive_lags]
            S_w = fft(autocorr_pos, n=n_fft)
            S_total += S_w
        S_avg = S_total / num_traj
        freqs = fftfreq(n_fft, dt) * 2 * np.pi
        S_avg = fftshift(S_avg)
        freqs = fftshift(freqs)

    # Espectro de potencia total (magnitud al cuadrado) SIN normalizar
    S_power = np.abs(S_avg)
    #S_power /= np.max(S_power)

    if return_complex:
        return freqs, S_power, S_avg
    else:
        return freqs, S_power