"""
Script de construcción reproducible de artefactos procesados y datos para MPEA Lab.
Respeta estrictamente la integridad de `MPEA_dataset.csv` (solo lectura) y genera:
  - `data/mpea_enriched.csv`: Dataset deduplicado con 23 descriptores nuevos de Hume-Rothery.
  - `data/ml_evaluation_summary.json`: Métricas ML (GroupKFold y KFold), pruebas de Kruskal-Wallis y fronteras de Pareto.
  - `web/data/mpea_bundle.js`: Paquete autónomo de datos, tabla periódica y bosque ligero para MPEA Lab.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.elemental_data import ELEMENT_DATA, REFERENCE_ALLOYS, TAKEUCHI_INOUE_PAIRS
from src.ml_models import MPEAPredictiveSuite
from src.mpea_analytics import (
    compute_pareto_mask,
    enrich_dataset_with_metallurgy,
    run_kruskal_and_posthoc,
)


def _clean_val(val):
    if val is None:
        return None
    if isinstance(val, (float, np.floating)):
        if np.isnan(val) or np.isinf(val):
            return None
        return round(float(val), 4)
    if isinstance(val, (int, np.integer)):
        return int(val)
    return val


def build_all() -> None:
    csv_path = ROOT_DIR / "MPEA_dataset.csv"
    data_dir = ROOT_DIR / "data"
    web_data_dir = ROOT_DIR / "web" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    web_data_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Enriqueciendo dataset con termodinámica y descriptores de Hume-Rothery...")
    df_raw, df_dedup, df_filtered = enrich_dataset_with_metallurgy(str(csv_path), include_element_columns=False)

    # Frontera de Pareto 1: Resistencia Específica vs Elongación a Temp. Ambiente (20 - 30 °C)
    col_temp = "Temperatura de Prueba (°C)"
    col_spec_ys = "Resistencia Específica (MPa·cm³/g)"
    col_elong = "Elongación Total (%)"
    col_ys = "Límite Elástico - YS (MPa)"
    col_dens = "Densidad Calculada (g/cm³)"

    mask_rt = (df_dedup[col_temp] >= 20) & (df_dedup[col_temp] <= 30)
    pareto_rt_mask = pd.Series(False, index=df_dedup.index)
    pareto_rt_sub = compute_pareto_mask(
        df_dedup.loc[mask_rt], col_elong, col_spec_ys, maximize_x=True, maximize_y=True
    )
    pareto_rt_mask.loc[pareto_rt_sub.index] = pareto_rt_sub
    df_dedup["Pareto Temp. Ambiente (Esp. YS vs Ductilidad)"] = pareto_rt_mask

    # Frontera de Pareto 2: Alta Temperatura (>= 800 °C) — Maximizar YS vs Minimizar Densidad
    mask_ht = df_dedup[col_temp] >= 800
    pareto_ht_mask = pd.Series(False, index=df_dedup.index)
    pareto_ht_sub = compute_pareto_mask(
        df_dedup.loc[mask_ht], col_dens, col_ys, maximize_x=False, maximize_y=True
    )
    pareto_ht_mask.loc[pareto_ht_sub.index] = pareto_ht_sub
    df_dedup["Pareto Alta Temp. (≥800°C: YS vs Baja Densidad)"] = pareto_ht_mask

    enriched_csv_path = data_dir / "mpea_enriched.csv"
    df_dedup.to_csv(enriched_csv_path, index=False, encoding="utf-8-sig")
    print(f"      -> Guardado: {enriched_csv_path} ({len(df_dedup)} registros x {df_dedup.shape[1]} columnas)")

    print("[2/4] Ejecutando pruebas inferenciales no paramétricas (Kruskal-Wallis + Holm-Bonferroni)...")
    df_rt = df_filtered[(df_filtered[col_temp] >= 20) & (df_filtered[col_temp] <= 30)].copy()
    stats_ys_rt = run_kruskal_and_posthoc(df_rt, "Estructura Cristalina", col_ys)
    stats_spec_rt = run_kruskal_and_posthoc(df_rt, "Estructura Cristalina", col_spec_ys)
    stats_elong_rt = run_kruskal_and_posthoc(df_rt, "Estructura Cristalina", col_elong)

    print("[3/4] Entrenando y validando modelos ML (GroupKFold sin fuga composicional)...")
    suite = MPEAPredictiveSuite()
    ml_metrics = suite.fit_and_evaluate(str(csv_path))
    compact_forest = suite.export_compact_browser_forest(n_trees_export=35, max_depth_export=9)

    summary_payload = {
        "dataset_overview": {
            "raw_rows": int(len(df_raw)),
            "deduplicated_rows": int(len(df_dedup)),
            "duplicates_removed": int(len(df_raw) - len(df_dedup)),
            "valid_mechanical_rows": int(len(df_filtered)),
            "room_temp_rows": int(len(df_rt)),
            "unique_formulas": int(df_dedup["Fórmula Química"].nunique()),
            "unique_elements": 30,
            "unique_dois": int(df_dedup["DOI de Publicación"].nunique()),
            "year_min": int(df_dedup["Año de Publicación"].min()),
            "year_max": int(df_dedup["Año de Publicación"].max()),
            "rom_density_pearson_r": round(
                float(df_dedup[col_dens].corr(df_dedup["Densidad Teórica ROM (g/cm³)"])), 5
            ),
            "exp_vs_calc_density_pearson_r": round(
                float(
                    df_dedup.dropna(subset=[col_dens, "Densidad Experimental (g/cm³)"])[col_dens].corr(
                        df_dedup.dropna(subset=[col_dens, "Densidad Experimental (g/cm³)"])[
                            "Densidad Experimental (g/cm³)"
                        ]
                    )
                ),
                4,
            ),
        },
        "statistical_tests_room_temp": {
            "yield_strength_mpa": stats_ys_rt,
            "specific_yield_strength": stats_spec_rt,
            "elongation_pct": stats_elong_rt,
        },
        "ml_evaluation": {
            "phase_classification": ml_metrics["phase_classification"],
            "ys_regression": {
                k: v for k, v in ml_metrics["ys_regression"].items() if k != "oof_predictions_sample"
            },
        },
    }

    summary_json_path = data_dir / "ml_evaluation_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)
    print(f"      -> Guardado: {summary_json_path}")

    print("[4/4] Empaquetando registros interactivos y motor autónomo para MPEA Lab...")
    records_web = []
    for idx, row in df_dedup.iterrows():
        records_web.append({
            "id": int(idx + 1),
            "ref_id": int(row["ID de Referencia"]),
            "formula": str(row["Fórmula Química"]),
            "comp_pretty": str(row["Composición Atómica Legible"]),
            "phase": str(row["Estructura Cristalina"]),
            "micro": _clean_val(row["Microestructura Detallada"]),
            "proc": _clean_val(row["Método de Procesamiento"]) or "No Reportado",
            "test": _clean_val(row["Tipo de Ensayo"]) or "No Reportado",
            "family": str(row["Familia Metalúrgica"]),
            "entropy_class": str(row["Clase Entrópica"]),
            "regime": str(row["Régimen Térmico"]),
            "n_elem": int(row["Número de Elementos (N)"]),
            "ds_r": _clean_val(row["Entropía de Mezcla (ΔS_mix / R)"]),
            "vec": _clean_val(row["VEC"]),
            "guo_phase": str(row["Fase Predicha (Regla VEC de Guo)"]),
            "delta_r": _clean_val(row["Distorsión Reticular δ_r (%)"]),
            "delta_h": _clean_val(row["Entalpía de Mezcla ΔH_mix (kJ/mol)"]),
            "delta_chi": _clean_val(row["Diferencia Electronegatividad Δχ"]),
            "omega": _clean_val(row["Parámetro Termodinámico Ω"]),
            "zhang_zone": str(row["Zona de Zhang-Yang"]),
            "tm_c": _clean_val(row["Temp. Fusión Teórica Tm (°C)"]),
            "tm_k": _clean_val(row["Temp. Fusión Teórica Tm (K)"]),
            "t_hom": _clean_val(row["Temperatura Homóloga (T/Tm)"]),
            "rho": _clean_val(row[col_dens]),
            "rho_exp": _clean_val(row["Densidad Experimental (g/cm³)"]),
            "temp_c": _clean_val(row[col_temp]),
            "ys": _clean_val(row[col_ys]),
            "uts": _clean_val(row["Resistencia Máxima - UTS (MPa)"]),
            "spec_ys": _clean_val(row[col_spec_ys]),
            "elong": _clean_val(row[col_elong]),
            "hv": _clean_val(row["Dureza Vickers (HV)"]),
            "young_calc": _clean_val(row["Módulo de Young Calc. (GPa)"]),
            "young_exp": _clean_val(row["Módulo de Young Exp. (GPa)"]),
            "grain_um": _clean_val(row["Tamaño de Grano (µm)"]),
            "pareto_rt": bool(row["Pareto Temp. Ambiente (Esp. YS vs Ductilidad)"]),
            "pareto_ht": bool(row["Pareto Alta Temp. (≥800°C: YS vs Baja Densidad)"]),
            "year": int(row["Año de Publicación"]),
            "doi": str(row["DOI de Publicación"]),
            "title": _clean_val(row["Título del Artículo"]),
        })

    # Serializar matriz explícita de entalpías binarias para cálculo exacto en JS
    enthalpy_pairs_js = {f"{a}-{b}": val for (a, b), val in TAKEUCHI_INOUE_PAIRS.items()}

    web_bundle = {
        "overview": summary_payload["dataset_overview"],
        "statistical_tests": summary_payload["statistical_tests_room_temp"],
        "ml_evaluation": ml_metrics,
        "elements": ELEMENT_DATA,
        "enthalpy_pairs": enthalpy_pairs_js,
        "reference_alloys": REFERENCE_ALLOYS,
        "compact_forest": compact_forest,
        "records": records_web,
    }

    bundle_js_path = web_data_dir / "mpea_bundle.js"
    with open(bundle_js_path, "w", encoding="utf-8") as f:
        f.write("window.MPEA_BUNDLE = ")
        json.dump(web_bundle, f, separators=(",", ":"), ensure_ascii=False)
        f.write(";\n")
    size_kb = os.path.getsize(bundle_js_path) / 1024.0
    print(f"      -> Guardado: {bundle_js_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    build_all()
