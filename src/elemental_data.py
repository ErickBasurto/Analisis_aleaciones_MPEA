"""
Base de datos física, química y termodinámica de los 30 elementos constituyentes
presentes en el dataset MPEA/HEA de Borg et al. (Citrine Informatics).

Fuentes metalúrgicas estándar:
- S. Guo et al., J. Appl. Phys. 109, 103505 (2011) [VEC y reglas de estabilidad de fase].
- A. Takeuchi & A. Inoue, Mater. Trans. 46, 2817-2829 (2005) [Radios atómicos y entalpías de mezcla de Miedema].
- F. R. de Boer et al., Cohesion in Metals: Transition Metal Alloys, North-Holland (1988) [Modelo de Miedema].
- D. B. Miracle & O. N. Senkov, Acta Mater. 122, 448-511 (2017) [Propiedades físicas de elementos MPEA].
"""

from __future__ import annotations
from typing import Dict, Tuple

# Constante universal de los gases ideales en J/(mol·K)
R_GAS = 8.314462618

# Diccionario maestro de propiedades elementales:
# Z: número atómico
# name_es: nombre en español
# group_cat: familia en la tabla periódica para clasificación MPEA
# mass: masa atómica estándar (g/mol)
# radius: radio atómico metálico/covalente efectivo en Å (convención Takeuchi-Inoue / Guo-Liu)
# vec: concentración de electrones de valencia (s + d/p de valencia, convención Guo et al. 2011)
# chi: electronegatividad de Pauling
# tm: temperatura de fusión (K)
# density: densidad elemental a 25 °C (g/cm³)
# young_gpa: módulo de Young policristalino a 25 °C (GPa)
# phi, nws13, vm23, hyb_rp: parámetros semiempíricos de Miedema (phi* [V], n_ws^(1/3) [d.u.^(1/3)], V_m^(2/3) [cm²], R/P)
ELEMENT_DATA: Dict[str, Dict[str, object]] = {
    "Li": {"Z": 3,  "name_es": "Litio",      "group_cat": "light",      "mass": 6.941,   "radius": 1.520, "vec": 1,  "chi": 0.98, "tm": 453.65,  "density": 0.534,  "young_gpa": 4.9,   "phi": 2.85, "nws13": 0.98, "vm23": 5.5,  "hyb_rp": 0.0},
    "B":  {"Z": 5,  "name_es": "Boro",       "group_cat": "metalloid",  "mass": 10.811,  "radius": 0.820, "vec": 3,  "chi": 2.04, "tm": 2349.0,  "density": 2.340,  "young_gpa": 400.0, "phi": 5.30, "nws13": 1.75, "vm23": 2.8,  "hyb_rp": 1.9},
    "C":  {"Z": 6,  "name_es": "Carbono",    "group_cat": "nonmetal",   "mass": 12.011,  "radius": 0.770, "vec": 4,  "chi": 2.55, "tm": 3823.0,  "density": 2.267,  "young_gpa": 400.0, "phi": 6.24, "nws13": 1.90, "vm23": 2.2,  "hyb_rp": 2.1},
    "Mg": {"Z": 12, "name_es": "Magnesio",   "group_cat": "light",      "mass": 24.305,  "radius": 1.602, "vec": 2,  "chi": 1.31, "tm": 923.0,   "density": 1.738,  "young_gpa": 45.0,  "phi": 3.45, "nws13": 1.17, "vm23": 5.8,  "hyb_rp": 0.4},
    "Al": {"Z": 13, "name_es": "Aluminio",   "group_cat": "light",      "mass": 26.982,  "radius": 1.432, "vec": 3,  "chi": 1.61, "tm": 933.47,  "density": 2.700,  "young_gpa": 70.0,  "phi": 4.20, "nws13": 1.39, "vm23": 4.6,  "hyb_rp": 1.9},
    "Si": {"Z": 14, "name_es": "Silicio",    "group_cat": "metalloid",  "mass": 28.086,  "radius": 1.153, "vec": 4,  "chi": 1.90, "tm": 1687.0,  "density": 2.329,  "young_gpa": 112.0, "phi": 4.70, "nws13": 1.50, "vm23": 4.2,  "hyb_rp": 2.1},
    "Ca": {"Z": 20, "name_es": "Calcio",     "group_cat": "light",      "mass": 40.078,  "radius": 1.974, "vec": 2,  "chi": 1.00, "tm": 1115.0,  "density": 1.550,  "young_gpa": 20.0,  "phi": 2.55, "nws13": 0.91, "vm23": 8.8,  "hyb_rp": 0.4},
    "Sc": {"Z": 21, "name_es": "Escandio",   "group_cat": "light",      "mass": 44.956,  "radius": 1.641, "vec": 3,  "chi": 1.36, "tm": 1814.0,  "density": 2.985,  "young_gpa": 74.0,  "phi": 3.25, "nws13": 1.27, "vm23": 6.1,  "hyb_rp": 0.7},
    "Ti": {"Z": 22, "name_es": "Titanio",    "group_cat": "refractory", "mass": 47.867,  "radius": 1.462, "vec": 4,  "chi": 1.54, "tm": 1941.0,  "density": 4.506,  "young_gpa": 116.0, "phi": 3.80, "nws13": 1.52, "vm23": 4.8,  "hyb_rp": 1.0},
    "V":  {"Z": 23, "name_es": "Vanadio",    "group_cat": "refractory", "mass": 50.942,  "radius": 1.316, "vec": 5,  "chi": 1.63, "tm": 2183.0,  "density": 6.110,  "young_gpa": 128.0, "phi": 4.25, "nws13": 1.64, "vm23": 4.1,  "hyb_rp": 1.0},
    "Cr": {"Z": 24, "name_es": "Cromo",      "group_cat": "3d",         "mass": 51.996,  "radius": 1.249, "vec": 6,  "chi": 1.66, "tm": 2180.0,  "density": 7.190,  "young_gpa": 279.0, "phi": 4.65, "nws13": 1.73, "vm23": 3.7,  "hyb_rp": 1.0},
    "Mn": {"Z": 25, "name_es": "Manganeso",  "group_cat": "3d",         "mass": 54.938,  "radius": 1.350, "vec": 7,  "chi": 1.55, "tm": 1519.0,  "density": 7.440,  "young_gpa": 198.0, "phi": 4.45, "nws13": 1.61, "vm23": 3.8,  "hyb_rp": 1.0},
    "Fe": {"Z": 26, "name_es": "Hierro",     "group_cat": "3d",         "mass": 55.845,  "radius": 1.241, "vec": 8,  "chi": 1.83, "tm": 1811.0,  "density": 7.874,  "young_gpa": 211.0, "phi": 4.93, "nws13": 1.77, "vm23": 3.7,  "hyb_rp": 1.0},
    "Co": {"Z": 27, "name_es": "Cobalto",    "group_cat": "3d",         "mass": 58.933,  "radius": 1.251, "vec": 9,  "chi": 1.88, "tm": 1768.0,  "density": 8.900,  "young_gpa": 209.0, "phi": 5.10, "nws13": 1.75, "vm23": 3.5,  "hyb_rp": 1.0},
    "Ni": {"Z": 28, "name_es": "Níquel",     "group_cat": "3d",         "mass": 58.693,  "radius": 1.246, "vec": 10, "chi": 1.91, "tm": 1728.0,  "density": 8.908,  "young_gpa": 200.0, "phi": 5.20, "nws13": 1.75, "vm23": 3.5,  "hyb_rp": 1.0},
    "Cu": {"Z": 29, "name_es": "Cobre",      "group_cat": "3d",         "mass": 63.546,  "radius": 1.278, "vec": 11, "chi": 1.90, "tm": 1357.77, "density": 8.960,  "young_gpa": 130.0, "phi": 4.45, "nws13": 1.47, "vm23": 3.7,  "hyb_rp": 0.3},
    "Zn": {"Z": 30, "name_es": "Zinc",       "group_cat": "other_metal","mass": 65.380,  "radius": 1.395, "vec": 12, "chi": 1.65, "tm": 692.68,  "density": 7.140,  "young_gpa": 108.0, "phi": 4.10, "nws13": 1.32, "vm23": 4.4,  "hyb_rp": 1.4},
    "Ga": {"Z": 31, "name_es": "Galio",      "group_cat": "other_metal","mass": 69.723,  "radius": 1.392, "vec": 3,  "chi": 1.81, "tm": 302.91,  "density": 5.910,  "young_gpa": 9.8,   "phi": 4.10, "nws13": 1.31, "vm23": 5.2,  "hyb_rp": 1.9},
    "Y":  {"Z": 39, "name_es": "Itrio",      "group_cat": "rare_earth", "mass": 88.906,  "radius": 1.801, "vec": 3,  "chi": 1.22, "tm": 1799.0,  "density": 4.472,  "young_gpa": 64.0,  "phi": 3.20, "nws13": 1.21, "vm23": 7.3,  "hyb_rp": 0.7},
    "Zr": {"Z": 40, "name_es": "Circonio",   "group_cat": "refractory", "mass": 91.224,  "radius": 1.603, "vec": 4,  "chi": 1.33, "tm": 2128.0,  "density": 6.511,  "young_gpa": 68.0,  "phi": 3.45, "nws13": 1.41, "vm23": 5.8,  "hyb_rp": 1.0},
    "Nb": {"Z": 41, "name_es": "Niobio",     "group_cat": "refractory", "mass": 92.906,  "radius": 1.429, "vec": 5,  "chi": 1.60, "tm": 2750.0,  "density": 8.570,  "young_gpa": 105.0, "phi": 4.05, "nws13": 1.64, "vm23": 4.9,  "hyb_rp": 1.0},
    "Mo": {"Z": 42, "name_es": "Molibdeno",  "group_cat": "refractory", "mass": 95.950,  "radius": 1.363, "vec": 6,  "chi": 2.16, "tm": 2896.0,  "density": 10.280, "young_gpa": 329.0, "phi": 4.65, "nws13": 1.77, "vm23": 4.4,  "hyb_rp": 1.0},
    "Pd": {"Z": 46, "name_es": "Paladio",    "group_cat": "noble",      "mass": 106.420, "radius": 1.375, "vec": 10, "chi": 2.20, "tm": 1828.05, "density": 12.023, "young_gpa": 121.0, "phi": 5.45, "nws13": 1.67, "vm23": 4.3,  "hyb_rp": 1.0},
    "Ag": {"Z": 47, "name_es": "Plata",      "group_cat": "noble",      "mass": 107.868, "radius": 1.445, "vec": 11, "chi": 1.93, "tm": 1234.93, "density": 10.490, "young_gpa": 83.0,  "phi": 4.35, "nws13": 1.36, "vm23": 4.7,  "hyb_rp": 0.15},
    "Sn": {"Z": 50, "name_es": "Estaño",     "group_cat": "other_metal","mass": 118.710, "radius": 1.620, "vec": 4,  "chi": 1.96, "tm": 505.08,  "density": 7.265,  "young_gpa": 50.0,  "phi": 4.15, "nws13": 1.24, "vm23": 6.4,  "hyb_rp": 2.1},
    "Nd": {"Z": 60, "name_es": "Neodimio",   "group_cat": "rare_earth", "mass": 144.242, "radius": 1.821, "vec": 3,  "chi": 1.14, "tm": 1297.0,  "density": 7.010,  "young_gpa": 41.0,  "phi": 3.19, "nws13": 1.20, "vm23": 7.5,  "hyb_rp": 0.7},
    "Hf": {"Z": 72, "name_es": "Hafnio",     "group_cat": "refractory", "mass": 178.490, "radius": 1.578, "vec": 4,  "chi": 1.30, "tm": 2506.0,  "density": 13.310, "young_gpa": 78.0,  "young_shear": 30.0, "phi": 3.60, "nws13": 1.45, "vm23": 5.6,  "hyb_rp": 1.0},
    "Ta": {"Z": 73, "name_es": "Tántalo",    "group_cat": "refractory", "mass": 180.948, "radius": 1.430, "vec": 5,  "chi": 1.50, "tm": 3290.0,  "density": 16.650, "young_gpa": 186.0, "phi": 4.05, "nws13": 1.63, "vm23": 4.9,  "hyb_rp": 1.0},
    "W":  {"Z": 74, "name_es": "Tungsteno",  "group_cat": "refractory", "mass": 183.840, "radius": 1.367, "vec": 6,  "chi": 2.36, "tm": 3695.0,  "density": 19.250, "young_gpa": 411.0, "phi": 4.80, "nws13": 1.81, "vm23": 4.5,  "hyb_rp": 1.0},
    "Re": {"Z": 75, "name_es": "Renio",      "group_cat": "refractory", "mass": 186.207, "radius": 1.375, "vec": 7,  "chi": 1.90, "tm": 3459.0,  "density": 21.020, "young_gpa": 463.0, "phi": 5.20, "nws13": 1.85, "vm23": 4.3,  "hyb_rp": 1.0},
}

# Matriz explícita de entalpías binarias de mezcla líquida a composición equiatómica ΔH_mix^AB (kJ/mol)
# de Takeuchi & Inoue, Mater. Trans. 46, 2817 (2005) para los pares principales en MPEAs/HEAs.
# Para cualquier par secundario no listado aquí, se calcula analíticamente con el modelo de Miedema.
TAKEUCHI_INOUE_PAIRS: Dict[Tuple[str, str], float] = {
    # Sistemas 3d clásicos (Co, Cr, Fe, Mn, Ni, Cu, V)
    ("Co", "Cr"): -4.0,  ("Co", "Fe"): -1.0,  ("Co", "Mn"): -5.0,  ("Co", "Ni"): 0.0,   ("Co", "Cu"): 6.0,   ("Co", "V"): -14.0,
    ("Cr", "Fe"): -1.0,  ("Cr", "Mn"): 2.0,   ("Cr", "Ni"): -7.0,  ("Cr", "Cu"): 12.0,  ("Cr", "V"): -2.0,
    ("Fe", "Mn"): 0.0,   ("Fe", "Ni"): -2.0,  ("Fe", "Cu"): 13.0,  ("Fe", "V"): -7.0,
    ("Mn", "Ni"): -8.0,  ("Mn", "Cu"): 4.0,   ("Mn", "V"): -1.0,
    ("Ni", "Cu"): 4.0,   ("Ni", "V"): -18.0,  ("Cu", "V"): 5.0,
    # Pares con Aluminio (críticos para transición FCC -> BCC/B2)
    ("Al", "Co"): -19.0, ("Al", "Cr"): -10.0, ("Al", "Fe"): -11.0, ("Al", "Mn"): -19.0, ("Al", "Ni"): -22.0,
    ("Al", "Cu"): -1.0,  ("Al", "Ti"): -30.0, ("Al", "V"): -16.0,  ("Al", "Zr"): -44.0, ("Al", "Nb"): -18.0,
    ("Al", "Mo"): -5.0,  ("Al", "Ta"): -19.0, ("Al", "Hf"): -39.0, ("Al", "W"): -2.0,   ("Al", "Si"): -19.0,
    ("Al", "Mg"): -2.0,  ("Al", "Li"): -4.0,  ("Al", "Zn"): 1.0,
    # Sistemas Refractarios (Ti, Zr, Hf, V, Nb, Ta, Mo, W, Cr)
    ("Ti", "Zr"): 0.0,   ("Ti", "Hf"): 0.0,   ("Ti", "V"): -2.0,   ("Ti", "Nb"): 2.0,   ("Ti", "Ta"): 1.0,
    ("Ti", "Mo"): -4.0,  ("Ti", "W"): -6.0,   ("Ti", "Cr"): -7.0,  ("Ti", "Fe"): -17.0, ("Ti", "Co"): -28.0,
    ("Ti", "Ni"): -35.0, ("Ti", "Cu"): -9.0,  ("Ti", "Mn"): -8.0,  ("Ti", "Si"): -66.0,
    ("Zr", "Hf"): 0.0,   ("Zr", "V"): -4.0,   ("Zr", "Nb"): 4.0,   ("Zr", "Ta"): 3.0,   ("Zr", "Mo"): -6.0,
    ("Zr", "W"): -9.0,   ("Zr", "Cr"): -12.0, ("Zr", "Fe"): -25.0, ("Zr", "Co"): -41.0, ("Zr", "Ni"): -49.0,
    ("Zr", "Cu"): -23.0, ("Hf", "V"): -2.0,   ("Hf", "Nb"): 4.0,   ("Hf", "Ta"): 3.0,   ("Hf", "Mo"): -4.0,
    ("Hf", "W"): -6.0,   ("Hf", "Cr"): -9.0,  ("Hf", "Fe"): -21.0, ("Hf", "Co"): -35.0, ("Hf", "Ni"): -42.0,
    ("Nb", "Ta"): 0.0,   ("Nb", "Mo"): -6.0,  ("Nb", "W"): -8.0,   ("Nb", "V"): -1.0,   ("Nb", "Cr"): -7.0,
    ("Nb", "Fe"): -16.0, ("Nb", "Co"): -25.0, ("Nb", "Ni"): -30.0, ("Nb", "Cu"): 3.0,   ("Nb", "Mn"): -4.0,
    ("Ta", "Mo"): -5.0,  ("Ta", "W"): -7.0,   ("Ta", "V"): -1.0,   ("Ta", "Cr"): -7.0,  ("Ta", "Fe"): -15.0,
    ("Ta", "Co"): -24.0, ("Ta", "Ni"): -29.0, ("Mo", "W"): 0.0,    ("Mo", "V"): 0.0,    ("Mo", "Cr"): 0.0,
    ("Mo", "Fe"): -2.0,  ("Mo", "Co"): -5.0,  ("Mo", "Ni"): -7.0,  ("Mo", "Cu"): 19.0,  ("Mo", "Mn"): 5.0,
    ("W", "V"): -1.0,    ("W", "Cr"): 1.0,    ("W", "Fe"): 0.0,    ("W", "Co"): -1.0,   ("W", "Ni"): -3.0,
    # Pares con Silicio (formador de siliciuros / segundas fases)
    ("Si", "Co"): -38.0, ("Si", "Cr"): -37.0, ("Si", "Fe"): -35.0, ("Si", "Ni"): -40.0, ("Si", "Mn"): -45.0,
    ("Si", "Cu"): -19.0, ("Si", "Nb"): -56.0, ("Si", "Mo"): -35.0, ("Si", "V"): -48.0,  ("Si", "Zr"): -84.0,
}


def binary_mixing_enthalpy(el_a: str, el_b: str) -> float:
    """
    Devuelve la entalpía binaria de mezcla equiatómica ΔH_AB^mix (kJ/mol).
    Prioriza los valores tabulados de Takeuchi & Inoue (2005); si el par no está
    en la tabla explícita, evalúa la aproximación interfacial de Miedema.
    """
    if el_a == el_b:
        return 0.0
    pair = (el_a, el_b) if (el_a, el_b) in TAKEUCHI_INOUE_PAIRS else (el_b, el_a)
    if pair in TAKEUCHI_INOUE_PAIRS:
        return float(TAKEUCHI_INOUE_PAIRS[pair])

    a = ELEMENT_DATA[el_a]
    b = ELEMENT_DATA[el_b]
    d_phi = float(a["phi"]) - float(b["phi"])
    d_nws = float(a["nws13"]) - float(b["nws13"])
    nws_inv_mean = 0.5 * (1.0 / float(a["nws13"]) + 1.0 / float(b["nws13"]))
    v_mean = 0.5 * (float(a["vm23"]) + float(b["vm23"]))

    # Constantes estándar de Miedema: P ≈ 14.1 (metales de transición) / 12.35 (mixtos), Q/P = 9.4
    is_trans_a = a["group_cat"] in {"3d", "refractory", "noble", "rare_earth"}
    is_trans_b = b["group_cat"] in {"3d", "refractory", "noble", "rare_earth"}
    if is_trans_a and is_trans_b:
        p_const = 14.1
        rp_term = 0.0
    elif (not is_trans_a) and (not is_trans_b):
        p_const = 10.6
        rp_term = 0.0
    else:
        p_const = 12.35
        rp_term = 0.73 * float(a["hyb_rp"] if not is_trans_a else b["hyb_rp"])

    # Entalpía interfacial equiatómica ΔH_AB ≈ (V_mean / nws_inv_mean) * P * (-Δφ² + 9.4*(Δn_ws^(1/3))² - R/P) / 2
    dh = 0.5 * (v_mean / nws_inv_mean) * p_const * (-(d_phi ** 2) + 9.4 * (d_nws ** 2) - rp_term)
    return round(float(np.clip(dh, -95.0, 45.0)) if "np" in globals() else max(-95.0, min(45.0, dh)), 2)


# Referencias comerciales de aleaciones de ingeniería convencionales para mapas de Ashby
REFERENCE_ALLOYS = [
    {
        "name": "Acero Inoxidable 316L",
        "category": "Acero Austenítico (FCC)",
        "density": 8.00,
        "ys_mpa": 290.0,
        "elong_pct": 50.0,
        "max_service_temp_c": 650,
    },
    {
        "name": "Acero Maraging C300",
        "category": "Acero Ultra-Alta Resistencia",
        "density": 8.00,
        "ys_mpa": 1950.0,
        "elong_pct": 9.0,
        "max_service_temp_c": 450,
    },
    {
        "name": "Ti-6Al-4V (Grado 5)",
        "category": "Aleación Aeroespacial Ti (α+β)",
        "density": 4.43,
        "ys_mpa": 950.0,
        "elong_pct": 14.0,
        "max_service_temp_c": 400,
    },
    {
        "name": "Inconel 718",
        "category": "Superaleación Base Ni",
        "density": 8.19,
        "ys_mpa": 1035.0,
        "elong_pct": 18.0,
        "max_service_temp_c": 700,
    },
    {
        "name": "Aluminio 7075-T6",
        "category": "Aleación Ligera Aeroespacial",
        "density": 2.81,
        "ys_mpa": 503.0,
        "elong_pct": 11.0,
        "max_service_temp_c": 150,
    },
]
