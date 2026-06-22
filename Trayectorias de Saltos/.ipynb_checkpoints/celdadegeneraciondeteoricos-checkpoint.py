import numpy as np

# ==========================================
# Leer tiempos (ignora headers)
# ==========================================
def load_times(filename):
    times = []

    with open(filename, "r") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            try:
                times.append(float(line))
            except ValueError:
                # ignora cualquier cosa que no sea número
                continue

    return np.array(times)


# ==========================================
# Generar teoría correcta (SIN simular)
# ==========================================
def generate_theory(name, sim, times):

    # 👉 creamos un resultado "dummy"
    dummy = MCWFResult(times, sim._params_dict(
        n_realizations=10000,
        target_transition="dummy",
        tmax=2000.0,
        dt0=0.02,
        pmax=0.1,
        seed=None
    ))

    t = np.linspace(0, np.max(times), 500)

    # ===== DARK =====
    if "Dark" in name:
        P = dummy.P_dark(t)

    # ===== BRIGHT =====
    elif "Bright" in name:
        P = dummy.P_bright(t)

    # ===== OB =====
    elif "OB" in name:
        P = dummy.P_OB(t)

    # ===== WAITING =====
    elif "Waiting" in name:
        P = dummy.P_waiting(
            t,
            dummy.params["g"],
            dummy.params["gd"],
            dummy.params["ga"]
        )

    else:
        raise ValueError("Tipo no reconocido")

    return t, P


# ==========================================
# MAPEO CORRECTO
# ==========================================
mapping = {
    "RDark_opt": Dark_opt,
    "RDark_35": Dark_35,
    "RBright_opt": Bright_opt,
    "RBright_35": Bright_35,
    "ROB_opt": OB_opt,
    "ROB_35": OB_35,
    "RWaiting_opt": Waiting_time_opt,
    "RWaiting_35": Waiting_time_35
}


# ==========================================
# GENERAR TODAS LAS TEORÍAS
# ==========================================
for name, sim in mapping.items():

    times = load_times(f"{name}.txt")

    t, P = generate_theory(name, sim, times)

    np.savetxt(
        f"{name}_theory.txt",
        np.column_stack((t, P)),
        header="t P(t)"
    )

    print(f"✔ Teoría correcta generada: {name}")
