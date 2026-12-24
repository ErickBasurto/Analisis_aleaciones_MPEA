"""
Motor de análisis metalúrgico, parser estequiométrico, descriptores termodinámicos
de Hume-Rothery, pruebas estadísticas no paramétricas y frontera de Pareto para MPEAs.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.elemental_data import ELEMENT_DATA, R_GAS, binary_mixing_enthalpy

# Mapeo oficial de columnas crudas (Borg et al. / Citrine) a español técnico limpio
MAPA_COLUMNAS: Dict[str, str] = {
    "IDENTIFIER: Reference ID": "ID de Referencia",
    "FORMULA": "Fórmula Química",
    "PROPERTY: Microstructure": "Microestructura Detallada",
    "PROPERTY: Processing method": "Método de Procesamiento",
    "PROPERTY: BCC/FCC/other": "Estructura Cristalina",
    r"PROPERTY: grain size ($\mu$m)": "Tamaño de Grano (µm)",
    r"PROPERTY: Exp. Density (g/cm$^3$)": "Densidad Experimental (g/cm³)",
    r"PROPERTY: Calculated Density (g/cm$^3$)": "Densidad Calculada (g/cm³)",
    "PROPERTY: HV": "Dureza Vickers (HV)",
    "PROPERTY: Type of test": "Tipo de Ensayo",
    r"PROPERTY: Test temperature ($^\circ$C)": "Temperatura de Prueba (°C)",
    "PROPERTY: YS (MPa)": "Límite Elástico - YS (MPa)",
    "PROPERTY: UTS (MPa)": "Resistencia Máxima - UTS (MPa)",
    "PROPERTY: Elongation (%)": "Elongación Total (%)",
    "PROPERTY: Elongation plastic (%)": "Elongación Plástica (%)",
    "PROPERTY: Exp. Young modulus (GPa)": "Módulo de Young Exp. (GPa)",
    "PROPERTY: Calculated Young modulus (GPa)": "Módulo de Young Calc. (GPa)",
    "PROPERTY: O content (wppm)": "Contenido de Oxígeno (wppm)",
    "PROPERTY: N content (wppm)": "Contenido de Nitrógeno (wppm)",
    "PROPERTY: C content (wppm)": "Contenido de Carbono (wppm)",
    "REFERENCE: doi": "DOI de Publicación",
    "REFERENCE: year": "Año de Publicación",
    "REFERENCE: title": "Título del Artículo",
}

MAPA_ESTRUCTURA: Dict[str, str] = {
    "BCC": "BCC (Cúbica Centrada en el Cuerpo)",
    "FCC": "FCC (Cúbica Centrada en las Caras)",
    "other": "Multifásica / Otra",
}

MAPA_PROCESAMIENTO: Dict[str, str] = {
    "CAST": "Fundición (Cast)",
    "WROUGHT": "Forjado / Deformado (Wrought)",
    "ANNEAL": "Recocido (Anneal)",
    "POWDER": "Pulvimetalurgia (Powder)",
    "OTHER": "Otro Proceso",
}

MAPA_ENSAYO: Dict[str, str] = {
    "C": "Compresión (C)",
    "T": "Tracción (T)",
}

ALL_ELEMENTS_SORTED: List[str] = sorted(ELEMENT_DATA.keys(), key=lambda el: int(ELEMENT_DATA[el]["Z"]))

_TOKEN_REGEX = re.compile(r"([A-Z][a-z]?)([0-9]*\.?[0-9]+)?")


def parse_formula(formula: str) -> Dict[str, float]:
    """
    Convierte una fórmula estequiométrica (con o sin espacios, p. ej.
    'Al0.5 Co1 Cr1 Fe1 Ni1', 'Al0.5CoCrFeNi' o 'Ti25Zr25Hf25Nb25')
    en fracciones molares normalizadas {elemento: c_i} tales que sum(c_i) = 1.0.
    """
    if not isinstance(formula, str) or not formula.strip():
        raise ValueError("La fórmula química no puede estar vacía.")

    cleaned = formula.strip().replace(",", " ").replace("-", " ")
    compact = re.sub(r"\s+", "", cleaned)

    matches = list(_TOKEN_REGEX.finditer(compact))
    if not matches or "".join(m.group(0) for m in matches) != compact:
        raise ValueError(f"Formato estequiométrico inválido en fórmula: '{formula}'")

    raw_counts: Dict[str, float] = {}
    for match in matches:
        el = match.group(1)
        amt_str = match.group(2)
        if el not in ELEMENT_DATA:
            raise ValueError(f"Elemento químico '{el}' no soportado o desconocido en '{formula}'.")
        amt = float(amt_str) if amt_str is not None else 1.0
        if amt < 0:
            raise ValueError(f"Coeficiente negativo para '{el}' en '{formula}'.")
        if amt > 0:
            raw_counts[el] = raw_counts.get(el, 0.0) + amt

    total = sum(raw_counts.values())
    if total <= 0:
        raise ValueError(f"La suma estequiométrica debe ser positiva en '{formula}'.")

    return {el: val / total for el, val in raw_counts.items()}


def format_pretty_formula(composition: Dict[str, float]) -> str:
    """Genera una representación legible ordenada alfabéticamente en porcentajes atómicos."""
    items = sorted(composition.items(), key=lambda kv: (-kv[1], kv[0]))
    return " ".join(f"{el}{val * 100:.1f}%" for el, val in items if val >= 0.001)


def clasificar_temperatura(t: float) -> str:
    """Clasifica la temperatura de ensayo en cuatro regímenes metalúrgicos."""
    if pd.isna(t):
        return "No Reportado"
    if t < 0:
        return "1. Criogénico (< 0 °C)"
    if t <= 35:
        return "2. Ambiente (0 - 35 °C)"
    if t <= 600:
        return "3. Temperatura Media (36 - 600 °C)"
    return "4. Alta Temperatura (> 600 °C)"


def classify_alloy_family(composition: Dict[str, float], rho_rom: float) -> str:
    """
    Clasifica automáticamente una aleación MPEA en su familia metalúrgica principal
    según sus fracciones atómicas y densidad teórica.
    """
    refractory_core = {"Zr", "Nb", "Mo", "Hf", "Ta", "W", "Re", "V"}
    trans_3d = {"Cr", "Mn", "Fe", "Co", "Ni", "Cu"}
    light_set = {"Li", "Mg", "Al", "Ca", "Sc", "Si"}

    c_ref_core = sum(composition.get(el, 0.0) for el in refractory_core)
    c_ti = composition.get("Ti", 0.0)
    c_3d = sum(composition.get(el, 0.0) for el in trans_3d)
    c_al = composition.get("Al", 0.0)
    c_light = sum(composition.get(el, 0.0) for el in light_set)

    if rho_rom < 5.5 or c_light >= 0.40:
        return "Ligera / Baja Densidad"
    if (c_ref_core + c_ti) >= 0.55 and c_ref_core >= 0.25:
        return "Refractaria (RHEA)"
    if c_3d >= 0.50 and c_al >= 0.04:
        return "Transición 3d + Al"
    if c_3d >= 0.50:
        return "Metales de Transición 3d"
    return "Híbrida / Especializada"


def compute_alloy_descriptors(
    composition: Dict[str, float],
    test_temp_c: Optional[float] = None,
) -> Dict[str, object]:
    """
    Calcula los descriptores termodinámicos, electrónicos, geométricos y elásticos
    fundamentales de Hume-Rothery / HEA a partir de las fracciones atómicas normalizadas.
    """
    elements = [el for el, c in composition.items() if c > 0]
    n_elem = len(elements)

    # 1. Entropía configuracional ideal de mezcla: ΔS_mix = -R * Σ c_i ln(c_i)
    ds_r = -sum(c * math.log(c) for c in composition.values() if c > 0)
    ds_j = R_GAS * ds_r

    if ds_r < 1.0:
        entropy_class = "Baja Entropía (< 1.0 R)"
    elif ds_r < 1.5:
        entropy_class = "Media Entropía (1.0 - 1.5 R)"
    else:
        entropy_class = "Alta Entropía (≥ 1.5 R)"

    # 2. Concentración de Electrones de Valencia (VEC, regla de Guo et al. 2011)
    vec = sum(c * float(ELEMENT_DATA[el]["vec"]) for el, c in composition.items())
    if vec < 6.87:
        guo_phase = "BCC (Cúbica Centrada en el Cuerpo)"
    elif vec < 8.0:
        guo_phase = "Multifásica / Otra"
    else:
        guo_phase = "FCC (Cúbica Centrada en las Caras)"

    # 3. Radio atómico promedio y distorsión de red δ_r (%) [Zhang et al. 2008]
    r_bar = sum(c * float(ELEMENT_DATA[el]["radius"]) for el, c in composition.items())
    delta_r_pct = 100.0 * math.sqrt(
        sum(c * ((1.0 - float(ELEMENT_DATA[el]["radius"]) / r_bar) ** 2) for el, c in composition.items())
    )

    # 4. Electronegatividad promedio y diferencia Δχ de Pauling
    chi_bar = sum(c * float(ELEMENT_DATA[el]["chi"]) for el, c in composition.items())
    delta_chi = math.sqrt(
        sum(c * ((float(ELEMENT_DATA[el]["chi"]) - chi_bar) ** 2) for el, c in composition.items())
    )

    # 5. Entalpía de mezcla ΔH_mix = 4 * Σ_{i<j} ΔH_ij^mix * c_i * c_j (kJ/mol)
    dh_mix = 0.0
    for idx_a in range(n_elem):
        el_a = elements[idx_a]
        c_a = composition[el_a]
        for idx_b in range(idx_a + 1, n_elem):
            el_b = elements[idx_b]
            c_b = composition[el_b]
            dh_mix += 4.0 * binary_mixing_enthalpy(el_a, el_b) * c_a * c_b

    # 6. Temperatura de fusión teórica (Regla de las Mezclas) y parámetro Ω de Yang-Zhang
    tm_k = sum(c * float(ELEMENT_DATA[el]["tm"]) for el, c in composition.items())
    tm_c = tm_k - 273.15

    # Ω = (T_m * ΔS_mix) / |ΔH_mix|  (con ΔS_mix en J/mol·K y ΔH_mix convertido a J/mol)
    if abs(dh_mix) < 0.05:
        omega = 99.9
    else:
        omega = min(99.9, (tm_k * ds_j) / (abs(dh_mix) * 1000.0))

    if delta_r_pct <= 6.6 and -15.0 <= dh_mix <= 5.0 and omega >= 1.1:
        zhang_zone = "Solución Sólida Simple (SS)"
    elif delta_r_pct <= 6.6 and -22.0 <= dh_mix < -15.0:
        zhang_zone = "Transición Solución Sólida / Ordenada"
    else:
        zhang_zone = "Tendencia Intermetálica / Multifásica"

    # 7. Densidad teórica por regla de las mezclas molar: ρ = (Σ c_i A_i) / (Σ c_i A_i / ρ_i)
    molar_mass = sum(c * float(ELEMENT_DATA[el]["mass"]) for el, c in composition.items())
    molar_vol = sum(
        c * float(ELEMENT_DATA[el]["mass"]) / float(ELEMENT_DATA[el]["density"])
        for el, c in composition.items()
    )
    rho_rom = molar_mass / molar_vol

    # 8. Módulo de Young teórico por regla de las mezclas (GPa)
    e_rom = sum(c * float(ELEMENT_DATA[el]["young_gpa"]) for el, c in composition.items())

    # 9. Familia metalúrgica
    family = classify_alloy_family(composition, rho_rom)

    # 10. Temperatura homóloga T_test(K) / T_m(K)
    if test_temp_c is not None and not pd.isna(test_temp_c):
        homologous_t = max(0.0, (float(test_temp_c) + 273.15) / tm_k)
    else:
        homologous_t = np.nan

    return {
        "Número de Elementos (N)": n_elem,
        "Entropía de Mezcla (ΔS_mix / R)": round(ds_r, 4),
        "Entropía de Mezcla (J/mol·K)": round(ds_j, 3),
        "Clase Entrópica": entropy_class,
        "VEC": round(vec, 3),
        "Fase Predicha (Regla VEC de Guo)": guo_phase,
        "Radio Atómico Promedio (Å)": round(r_bar, 4),
        "Distorsión Reticular δ_r (%)": round(delta_r_pct, 3),
        "Electronegatividad Promedio (χ)": round(chi_bar, 3),
        "Diferencia Electronegatividad Δχ": round(delta_chi, 4),
        "Entalpía de Mezcla ΔH_mix (kJ/mol)": round(dh_mix, 2),
        "Temp. Fusión Teórica Tm (K)": round(tm_k, 1),
        "Temp. Fusión Teórica Tm (°C)": round(tm_c, 1),
        "Parámetro Termodinámico Ω": round(omega, 2),
        "Zona de Zhang-Yang": zhang_zone,
        "Densidad Teórica ROM (g/cm³)": round(rho_rom, 3),
        "Módulo Young ROM (GPa)": round(e_rom, 1),
        "Familia Metalúrgica": family,
        "Temperatura Homóloga (T/Tm)": round(homologous_t, 4) if not pd.isna(homologous_t) else np.nan,
    }


def load_raw_standardized_dataset(csv_path: str = "MPEA_dataset.csv") -> pd.DataFrame:
    """
    Carga MPEA_dataset.csv de solo lectura y estandariza columnas y categorías al español
    con compatibilidad total para Pandas 2.x y Pandas 3.x.
    """
    df_crudo = pd.read_csv(csv_path)
    df_raw = df_crudo.rename(columns=MAPA_COLUMNAS).copy()

    df_raw["Estructura Cristalina"] = df_raw["Estructura Cristalina"].replace(MAPA_ESTRUCTURA)
    df_raw["Método de Procesamiento"] = df_raw["Método de Procesamiento"].replace(MAPA_PROCESAMIENTO)
    df_raw["Tipo de Ensayo"] = df_raw["Tipo de Ensayo"].replace(MAPA_ENSAYO)
    return df_raw


def enrich_dataset_with_metallurgy(
    csv_path: str = "MPEA_dataset.csv",
    include_element_columns: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Ejecuta el flujo completo de carga, deduplicación e ingeniería de características
    físico-químicas y mecánicas sin alterar jamás el CSV original.

    Retorna:
      - df_raw: Dataset original renombrado (1,545 filas)
      - df_dedup: Dataset sin duplicados exactos enriquecido con Hume-Rothery (1,525 filas)
      - df_filtered: Subconjunto con YS, Temp, Estructura y Densidad válidos (1,065 filas)
    """
    df_raw = load_raw_standardized_dataset(csv_path)
    df_dedup = df_raw.drop_duplicates().reset_index(drop=True).copy()

    descriptor_rows: List[Dict[str, object]] = []
    elem_rows: List[Dict[str, float]] = []

    formulas = df_dedup["Fórmula Química"].tolist()
    temps = df_dedup["Temperatura de Prueba (°C)"].tolist()

    # Cache por fórmula única para acelerar el cálculo
    formula_cache: Dict[str, Tuple[Dict[str, float], Dict[str, object]]] = {}

    for formula, t_c in zip(formulas, temps):
        if formula not in formula_cache:
            comp = parse_formula(formula)
            base_desc = compute_alloy_descriptors(comp, test_temp_c=None)
            formula_cache[formula] = (comp, base_desc)
        else:
            comp, base_desc = formula_cache[formula]

        row_desc = dict(base_desc)
        tm_k = float(row_desc["Temp. Fusión Teórica Tm (K)"])
        if not pd.isna(t_c):
            row_desc["Temperatura Homóloga (T/Tm)"] = round(max(0.0, (float(t_c) + 273.15) / tm_k), 4)
        else:
            row_desc["Temperatura Homóloga (T/Tm)"] = np.nan
        row_desc["Composición Atómica Legible"] = format_pretty_formula(comp)
        descriptor_rows.append(row_desc)

        if include_element_columns:
            elem_rows.append({f"frac_{el}": round(comp.get(el, 0.0), 6) for el in ALL_ELEMENTS_SORTED})

    df_desc = pd.DataFrame(descriptor_rows, index=df_dedup.index)
    df_dedup = pd.concat([df_dedup, df_desc], axis=1)

    if include_element_columns:
        df_elem = pd.DataFrame(elem_rows, index=df_dedup.index)
        df_dedup = pd.concat([df_dedup, df_elem], axis=1)

    # Variables derivadas mecánicas y térmicas
    col_ys = "Límite Elástico - YS (MPa)"
    col_uts = "Resistencia Máxima - UTS (MPa)"
    col_dens = "Densidad Calculada (g/cm³)"
    col_temp = "Temperatura de Prueba (°C)"
    col_struct = "Estructura Cristalina"
    col_spec_ys = "Resistencia Específica (MPa·cm³/g)"

    df_dedup[col_spec_ys] = (df_dedup[col_ys] / df_dedup[col_dens]).round(2)
    df_dedup["Relación Endurecimiento (UTS / YS)"] = (df_dedup[col_uts] / df_dedup[col_ys]).round(3)
    df_dedup["Régimen Térmico"] = df_dedup[col_temp].apply(clasificar_temperatura)

    df_filtered = df_dedup.dropna(subset=[col_ys, col_temp, col_struct, col_dens]).reset_index(drop=True).copy()
    return df_raw, df_dedup, df_filtered


def compute_pareto_mask(
    df: pd.DataFrame,
    col_x: str,
    col_y: str,
    maximize_x: bool = True,
    maximize_y: bool = True,
) -> pd.Series:
    """
    Identifica los puntos no dominados (Frontera de Pareto exacta 2D) dentro de un DataFrame.
    Devuelve una Serie booleana alineada con el índice de `df`.
    """
    valid = df[[col_x, col_y]].dropna()
    mask = pd.Series(False, index=df.index)
    if valid.empty:
        return mask

    x_vals = valid[col_x].to_numpy(dtype=float) * (1.0 if maximize_x else -1.0)
    y_vals = valid[col_y].to_numpy(dtype=float) * (1.0 if maximize_y else -1.0)

    order = np.lexsort((-y_vals, -x_vals))
    best_y = -np.inf
    pareto_positions: List[int] = []

    for pos in order:
        if y_vals[pos] > best_y:
            pareto_positions.append(pos)
            best_y = y_vals[pos]

    pareto_indices = valid.index[pareto_positions]
    mask.loc[pareto_indices] = True
    return mask


def run_kruskal_and_posthoc(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
) -> Dict[str, object]:
    """
    Ejecuta prueba ómnibus no paramétrica de Kruskal-Wallis seguida de comparaciones
    pareadas de Mann-Whitney U con corrección de Holm-Bonferroni y tamaño del efecto ε².
    """
    sub = df[[group_col, value_col]].dropna()
    groups = sorted(sub[group_col].unique())
    samples = [sub[sub[group_col] == g][value_col].to_numpy(dtype=float) for g in groups]

    h_stat, p_kw = stats.kruskal(*samples)
    n_total = len(sub)
    # Tamaño del efecto ordinal epsilon-cuadrado: ε² = H / ((n² - 1)/(n + 1)) = H / (n - 1)
    epsilon_sq = float(h_stat / max(1, (n_total - 1)))

    raw_pairs = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            g1, g2 = groups[i], groups[j]
            s1, s2 = samples[i], samples[j]
            u_stat, p_raw = stats.mannwhitneyu(s1, s2, alternative="two-sided")
            # Correlación rango-biserial r_rb = 1 - 2U/(n1*n2) o 2U/(n1*n2) - 1
            r_rb = (2.0 * u_stat) / (len(s1) * len(s2)) - 1.0
            raw_pairs.append({
                "Grupo A": g1,
                "Grupo B": g2,
                "Mediana A": round(float(np.median(s1)), 2),
                "Mediana B": round(float(np.median(s2)), 2),
                "Estadístico U": round(float(u_stat), 1),
                "p_raw": float(p_raw),
                "Tamaño Efecto (r_rb)": round(float(r_rb), 3),
            })

    # Corrección secuencial de Holm-Bonferroni
    m = len(raw_pairs)
    sorted_idx = sorted(range(m), key=lambda k: raw_pairs[k]["p_raw"])
    p_holm = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(sorted_idx):
        adj = min(1.0, raw_pairs[orig_idx]["p_raw"] * (m - rank))
        running_max = max(running_max, adj)
        p_holm[orig_idx] = running_max

    for k in range(m):
        raw_pairs[k]["p_holm"] = raw_pairs[k]["p_raw"]
        raw_pairs[k]["p_ajustado (Holm)"] = p_holm[k]
        raw_pairs[k]["Significativo (α=0.05)"] = "Sí" if p_holm[k] < 0.05 else "No"

    return {
        "variable": value_col,
        "n_total": n_total,
        "kruskal_H": round(float(h_stat), 3),
        "kruskal_p": float(p_kw),
        "epsilon_sq": round(epsilon_sq, 4),
        "posthoc": raw_pairs,
    }
