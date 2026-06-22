import numpy as np
import qutip as qt

# ===================== CLASE BASE =====================
class HeterodyneSystem:
    """Clase base para sistemas con detección heterodina"""
    
    def __init__(self, H, psi0, times, C_meas, C_unobs=None, eta=1.0, use_hybrid_jumps=True, seed=None):
        self.H = H
        self.psi0 = psi0
        self.times = times
        self.dt = float(times[1] - times[0])
        self.steps = len(times)
        self.c = C_meas
        self.unobs = C_unobs if C_unobs is not None else []
        self.eta = eta
        self.use_hybrid = use_hybrid_jumps
        self.rng = np.random.default_rng(seed)

        # H_eff incluye TODOS los canales
        self.CdagC_sum = self.c.dag() * self.c
        for Cu in self.unobs:
            self.CdagC_sum = self.CdagC_sum + Cu.dag() * Cu

    def _diffusive_step(self, psi):
        """Paso difusivo para el canal medido"""
        dW1 = self.rng.normal(0.0, np.sqrt(self.dt))
        dW2 = self.rng.normal(0.0, np.sqrt(self.dt))
        dZ = dW1 + 1j * dW2

        H_eff = self.H - 0.5j * self.CdagC_sum
        dpsi = (-1j * H_eff * psi) * self.dt
        dpsi += np.sqrt(self.eta) * (self.c * psi) * dZ

        psi_new = (psi + dpsi).unit()
        return psi_new, dZ

    def _poisson_jumps_unobserved(self, psi):
        """Saltos para canales NO observados"""
        jumped = False
        for Cu in self.unobs:
            rate = float((psi.dag() * Cu.dag() * Cu * psi).real)
            dp = max(0.0, rate * self.dt)
            if self.rng.random() < dp:
                psi = (Cu * psi).unit()
                jumped = True
        return psi, jumped

    def _initialize_trajectory_arrays(self):
        """Inicializa arrays para una trayectoria - MÉTODO A SOBREESCRIBIR"""
        raise NotImplementedError

    def _update_trajectory_observables(self, psi, i, trajectory_data):
        """Actualiza observables durante la trayectoria - MÉTODO A SOBREESCRIBIR"""
        raise NotImplementedError

    def _calculate_photocurrent(self, expectation_c, dZ, shelving_state=False):
        """Calcula la fotocorriente (puede ser sobreescrito)"""
        if shelving_state:
            return 0.0, 0.0
        else:
            real = np.sqrt(self.eta) * expectation_c.real + dZ.real
            imag = np.sqrt(self.eta) * expectation_c.imag + dZ.imag
            return real, imag

    def simulate_single_trajectory(self):
        """Simula una sola trayectoria"""
        psi = self.psi0
        trajectory_data = self._initialize_trajectory_arrays()
        current_shelving = False

        for i in range(self.steps):
            # Paso difusivo para el canal medido
            psi, dZ = self._diffusive_step(psi)
            trajectory_data["dZ_history"][i] = dZ

            # Manejo de saltos no observados (shelving)
            if self.use_hybrid and self.unobs:
                psi, jumped = self._poisson_jumps_unobserved(psi)
                current_shelving = self._update_shelving_state(psi, jumped, current_shelving)
                trajectory_data["in_shelving"][i] = current_shelving

            # Actualizar observables
            self._update_trajectory_observables(psi, i, trajectory_data, dZ, current_shelving)

        return trajectory_data

    def run_multiple_trajectories(self, n_traj=50):
        """Ejecuta múltiples trayectorias y calcula estadísticas"""
        all_trajectories = []

        for k in range(n_traj):
            tr = self.simulate_single_trajectory()
            all_trajectories.append(tr)
            print(f"Trayectoria {k+1}/{n_traj}", end="\r")

        return self._compute_statistics(all_trajectories)

    def _update_shelving_state(self, psi, jumped, current_shelving):
        """Actualiza el estado de shelving - MÉTODO A SOBREESCRIBIR"""
        return current_shelving

    def _compute_statistics(self, all_trajectories):
        """Calcula estadísticas de todas las trayectorias - MÉTODO A SOBREESCRIBIR"""
        raise NotImplementedError


# ===================== SISTEMA DE 3 NIVELES =====================
class ThreeLevelSystem(HeterodyneSystem):
    """Sistema de 3 niveles con detección heterodina"""
    
    def __init__(self, H, psi0, times, C_meas, C_unobs=None, eta=1.0, use_hybrid_jumps=True, seed=None):
        super().__init__(H, psi0, times, C_meas, C_unobs, eta, use_hybrid_jumps, seed)
        
        # Definir operadores para 3 niveles
        self.Aee = qt.basis(3, 0) * qt.basis(3, 0).dag()
        self.Aaa = qt.basis(3, 1) * qt.basis(3, 1).dag()
        self.Agg = qt.basis(3, 2) * qt.basis(3, 2).dag()

    def _initialize_trajectory_arrays(self):
        return {
            "Pe": np.zeros(self.steps),
            "Pa": np.zeros(self.steps), 
            "Pg": np.zeros(self.steps),
            "photocurrent_real": np.zeros(self.steps),
            "photocurrent_imag": np.zeros(self.steps),
            "expectation_c": np.zeros(self.steps, dtype=complex),
            "dZ_history": np.zeros(self.steps, dtype=complex),
            "in_shelving": np.zeros(self.steps, dtype=bool)
        }

    def _update_trajectory_observables(self, psi, i, trajectory_data, dZ, current_shelving):
        """Actualiza observables para el sistema de 3 niveles"""
        trajectory_data["Pe"][i] = qt.expect(self.Aee, psi)
        trajectory_data["Pa"][i] = qt.expect(self.Aaa, psi) 
        trajectory_data["Pg"][i] = qt.expect(self.Agg, psi)
        
        expectation_c = qt.expect(self.c, psi)
        trajectory_data["expectation_c"][i] = expectation_c
        
        # Fotocorriente con corrección de shelving
        real, imag = self._calculate_photocurrent(expectation_c, dZ, current_shelving)
        trajectory_data["photocurrent_real"][i] = real
        trajectory_data["photocurrent_imag"][i] = imag

    def _update_shelving_state(self, psi, jumped, current_shelving):
        """Actualiza estado de shelving para sistema de 3 niveles"""
        Pa_current = qt.expect(self.Aaa, psi)
        Pg_current = qt.expect(self.Agg, psi)
        Pe_current = qt.expect(self.Aee, psi)
        
        if jumped and Pa_current > 0.9:  # Umbral para considerar en |a⟩
            return True
        elif Pg_current > 0.9 or Pe_current > 0.9:
            return False
        else:
            return current_shelving

    def _compute_statistics(self, all_trajectories):
        """Calcula estadísticas para el sistema de 3 niveles"""
        stats = {
            "time": self.times,
            "avg_Pe": np.mean([tr["Pe"] for tr in all_trajectories], axis=0),
            "avg_Pa": np.mean([tr["Pa"] for tr in all_trajectories], axis=0),
            "avg_Pg": np.mean([tr["Pg"] for tr in all_trajectories], axis=0),
            "avg_photocurrent_real": np.mean([tr["photocurrent_real"] for tr in all_trajectories], axis=0),
            "avg_photocurrent_imag": np.mean([tr["photocurrent_imag"] for tr in all_trajectories], axis=0),
            "avg_expectation_c": np.mean([tr["expectation_c"] for tr in all_trajectories], axis=0),
            "avg_in_shelving": np.mean([tr["in_shelving"] for tr in all_trajectories], axis=0),
        }
        
        # Agregar datos individuales de trayectorias si se necesitan
        for key in ["Pe", "Pa", "Pg", "photocurrent_real", "photocurrent_imag", "dZ_history", "in_shelving"]:
            stats[f"traj_{key}"] = np.array([tr[key] for tr in all_trajectories])
            
        return stats


# ===================== SISTEMA DE 2 NIVELES =====================
class TwoLevelSystem(HeterodyneSystem):
    """Sistema de 2 niveles con detección heterodina"""
    
    def __init__(self, H, psi0, times, C_meas, eta=1.0, seed=None):
        # Para 2 niveles no hay canales no observados
        super().__init__(H, psi0, times, C_meas, C_unobs=None, eta=eta, 
                        use_hybrid_jumps=False, seed=seed)
        
        # Definir operadores para 2 niveles
        self.Aee = qt.basis(2, 0) * qt.basis(2, 0).dag()
        self.Agg = qt.basis(2, 1) * qt.basis(2, 1).dag()

    def _initialize_trajectory_arrays(self):
        return {
            "Pe": np.zeros(self.steps),
            "Pg": np.zeros(self.steps),
            "photocurrent_real": np.zeros(self.steps),
            "photocurrent_imag": np.zeros(self.steps),
            "expectation_c": np.zeros(self.steps, dtype=complex),
            "dZ_history": np.zeros(self.steps, dtype=complex)
        }

    def _update_trajectory_observables(self, psi, i, trajectory_data, dZ, current_shelving):
        """Actualiza observables para el sistema de 2 niveles"""
        trajectory_data["Pe"][i] = qt.expect(self.Aee, psi)
        trajectory_data["Pg"][i] = qt.expect(self.Agg, psi)
        
        expectation_c = qt.expect(self.c, psi)
        trajectory_data["expectation_c"][i] = expectation_c
        
        # Fotocorriente normal (sin shelving)
        real, imag = self._calculate_photocurrent(expectation_c, dZ, False)
        trajectory_data["photocurrent_real"][i] = real
        trajectory_data["photocurrent_imag"][i] = imag

    def _compute_statistics(self, all_trajectories):
        """Calcula estadísticas para el sistema de 2 niveles"""
        stats = {
            "time": self.times,
            "avg_Pe": np.mean([tr["Pe"] for tr in all_trajectories], axis=0),
            "avg_Pg": np.mean([tr["Pg"] for tr in all_trajectories], axis=0),
            "avg_photocurrent_real": np.mean([tr["photocurrent_real"] for tr in all_trajectories], axis=0),
            "avg_photocurrent_imag": np.mean([tr["photocurrent_imag"] for tr in all_trajectories], axis=0),
            "avg_expectation_c": np.mean([tr["expectation_c"] for tr in all_trajectories], axis=0),
        }
        
        # Agregar datos individuales de trayectorias
        for key in ["Pe", "Pg", "photocurrent_real", "photocurrent_imag", "dZ_history"]:
            stats[f"traj_{key}"] = np.array([tr[key] for tr in all_trajectories])
            
        return stats


# ===================== DEFINICIÓN DE OPERADORES (para compatibilidad) =====================
# Operadores de 3 niveles
NF = 3
Ke = qt.basis(NF, 0)
Ka = qt.basis(NF, 1)
Kg = qt.basis(NF, 2)

Aee = Ke * Ke.dag()
Aaa = Ka * Ka.dag()
Agg = Kg * Kg.dag()
Aeg = Ke * Kg.dag()
Age = Kg * Ke.dag()
Aea = Ke * Ka.dag()
Aae = Ka * Ke.dag()
Aga = Kg * Ka.dag()
Aag = Ka * Kg.dag()

# Operadores de 2 niveles  
NF2 = 2
Ke2 = qt.basis(NF2, 0)
Kg2 = qt.basis(NF2, 1)

Aee2 = Ke2 * Ke2.dag()
Agg2 = Kg2 * Kg2.dag()
Aeg2 = Ke2 * Kg2.dag()
Age2 = Kg2 * Ke2.dag()