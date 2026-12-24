"""
Modelado predictivo de Informática de Materiales para aleaciones MPEA/HEA:
1. Clasificación multiclase de Estructura Cristalina (BCC, FCC, Multifásica / Otra).
2. Regresión de Límite Elástico (YS, MPa) con intervalos de incertidumbre por cuantiles del ensamble.
3. Evaluación rigurosa mediante GroupKFold agrupado por Fórmula Química para evitar fuga composicional.
4. Exportación de árboles compactos a JSON para inferencia instantánea tanto en Python como en navegador.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.mpea_analytics import (
    ALL_ELEMENTS_SORTED,
    compute_alloy_descriptors,
    enrich_dataset_with_metallurgy,
    format_pretty_formula,
    parse_formula,
)

# Elementos clave con mayor presencia estadística en el dataset MPEA
KEY_ELEMENTS: List[str] = [
    "Al", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zr", "Nb", "Mo", "Hf", "Ta", "W", "Si"
]

PROCESSING_CATEGORIES: List[str] = [
    "Fundición (Cast)",
    "Forjado / Deformado (Wrought)",
    "Recocido (Anneal)",
    "Pulvimetalurgia (Powder)",
    "Otro Proceso",
    "No Reportado",
]

TEST_MODE_CATEGORIES: List[str] = [
    "Compresión (C)",
    "Tracción (T)",
    "No Reportado",
]

PHASE_CLASSES: List[str] = [
    "BCC (Cúbica Centrada en el Cuerpo)",
    "FCC (Cúbica Centrada en las Caras)",
    "Multifásica / Otra",
]

DESCRIPTOR_COLS: List[str] = [
    "Número de Elementos (N)",
    "Entropía de Mezcla (ΔS_mix / R)",
    "VEC",
    "Radio Atómico Promedio (Å)",
    "Distorsión Reticular δ_r (%)",
    "Electronegatividad Promedio (χ)",
    "Diferencia Electronegatividad Δχ",
    "Entalpía de Mezcla ΔH_mix (kJ/mol)",
    "Temp. Fusión Teórica Tm (K)",
    "Parámetro Termodinámico Ω",
    "Densidad Teórica ROM (g/cm³)",
    "Módulo Young ROM (GPa)",
]


def build_phase_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Construye la matriz de características físico-químicas y de proceso para clasificación de fase."""
    feats = df[DESCRIPTOR_COLS].copy()
    for el in KEY_ELEMENTS:
        col_el = f"frac_{el}"
        feats[col_el] = df[col_el] if col_el in df.columns else 0.0

    proc_series = df["Método de Procesamiento"].fillna("No Reportado")
    for cat in PROCESSING_CATEGORIES:
        feats[f"proc_{cat}"] = (proc_series == cat).astype(float)

    return feats.astype(float)


def build_ys_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Construye la matriz de características físico-químicas, térmicas y mecánicas para regresión de YS."""
    feats = build_phase_feature_frame(df)
    feats["Temperatura de Prueba (°C)"] = df["Temperatura de Prueba (°C)"].astype(float)
    feats["Temperatura Homóloga (T/Tm)"] = df["Temperatura Homóloga (T/Tm)"].astype(float)

    test_series = df["Tipo de Ensayo"].fillna("No Reportado")
    for cat in TEST_MODE_CATEGORIES:
        feats[f"test_{cat}"] = (test_series == cat).astype(float)

    return feats.astype(float)


def _single_record_frames(
    composition: Dict[str, float],
    processing_method: str,
    test_temp_c: float,
    test_mode: str,
) -> Tuple[Dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Construye descriptores y DataFrames de 1 fila listos para predicción de fase y límite elástico."""
    desc = compute_alloy_descriptors(composition, test_temp_c=test_temp_c)
    row_dict: Dict[str, object] = dict(desc)
    for el in ALL_ELEMENTS_SORTED:
        row_dict[f"frac_{el}"] = composition.get(el, 0.0)
    row_dict["Método de Procesamiento"] = processing_method or "Fundición (Cast)"
    row_dict["Temperatura de Prueba (°C)"] = float(test_temp_c)
    row_dict["Tipo de Ensayo"] = test_mode or "Compresión (C)"

    df_one = pd.DataFrame([row_dict])
    return desc, build_phase_feature_frame(df_one), build_ys_feature_frame(df_one)


class MPEAPredictiveSuite:
    """
    Suite predictiva completa para clasificación cristalográfica, estimación de límite elástico
    con incertidumbre y búsqueda de aleaciones experimentales vecinas.
    """

    def __init__(self) -> None:
        self.phase_model = ExtraTreesClassifier(
            n_estimators=180,
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )
        self.ys_model = ExtraTreesRegressor(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        self.phase_feature_names: List[str] = []
        self.ys_feature_names: List[str] = []
        self.df_reference: Optional[pd.DataFrame] = None
        self.ref_comp_matrix: Optional[np.ndarray] = None
        self.metrics_summary: Dict[str, object] = {}

    def fit_and_evaluate(self, csv_path: str = "MPEA_dataset.csv") -> Dict[str, object]:
        """Entrena los modelos sobre el dataset enriquecido y calcula métricas CV y GroupKFold."""
        _, df_dedup, df_filtered = enrich_dataset_with_metallurgy(
            csv_path=csv_path, include_element_columns=True
        )
        self.df_reference = df_dedup.copy()
        self.ref_comp_matrix = df_dedup[[f"frac_{el}" for el in ALL_ELEMENTS_SORTED]].to_numpy(dtype=float)

        # --- 1. Evaluación Clasificación de Estructura Cristalina (n = 1,525) ---
        X_phase = build_phase_feature_frame(df_dedup)
        y_phase = df_dedup["Estructura Cristalina"].to_numpy()
        groups_phase = df_dedup["Fórmula Química"].to_numpy()
        self.phase_feature_names = list(X_phase.columns)

        # Benchmark físico: Regla VEC de Guo
        guo_preds = df_dedup["Fase Predicha (Regla VEC de Guo)"].to_numpy()
        guo_acc = float(accuracy_score(y_phase, guo_preds))
        guo_f1 = float(f1_score(y_phase, guo_preds, average="macro"))
        mask_sp = np.isin(y_phase, [PHASE_CLASSES[0], PHASE_CLASSES[1]])
        guo_sp_acc = float(accuracy_score(y_phase[mask_sp], (df_dedup.loc[mask_sp, "VEC"] < 7.4).map(
            {True: PHASE_CLASSES[0], False: PHASE_CLASSES[1]}
        )))

        # Validación StratifiedKFold (interpolación estándar)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_phase_skf = np.empty_like(y_phase)
        for tr, va in skf.split(X_phase, y_phase):
            clf = ExtraTreesClassifier(
                n_estimators=180, max_depth=14, min_samples_leaf=2,
                class_weight="balanced_subsample", random_state=42, n_jobs=-1
            )
            clf.fit(X_phase.iloc[tr], y_phase[tr])
            oof_phase_skf[va] = clf.predict(X_phase.iloc[va])

        # Validación estricta GroupKFold por Fórmula Química (cero fuga composicional)
        gkf = GroupKFold(n_splits=5)
        oof_phase_gkf = np.empty_like(y_phase)
        oof_rf_gkf = np.empty_like(y_phase)
        for tr, va in gkf.split(X_phase, y_phase, groups=groups_phase):
            clf_et = ExtraTreesClassifier(
                n_estimators=180, max_depth=14, min_samples_leaf=2,
                class_weight="balanced_subsample", random_state=42, n_jobs=-1
            )
            clf_et.fit(X_phase.iloc[tr], y_phase[tr])
            oof_phase_gkf[va] = clf_et.predict(X_phase.iloc[va])

            clf_rf = RandomForestClassifier(
                n_estimators=180, max_depth=14, min_samples_leaf=2,
                class_weight="balanced_subsample", random_state=42, n_jobs=-1
            )
            clf_rf.fit(X_phase.iloc[tr], y_phase[tr])
            oof_rf_gkf[va] = clf_rf.predict(X_phase.iloc[va])

        # Ajuste final sobre el conjunto completo
        self.phase_model.fit(X_phase, y_phase)
        phase_importances = pd.Series(
            self.phase_model.feature_importances_, index=self.phase_feature_names
        ).sort_values(ascending=False)

        # --- 2. Evaluación Regresión de Límite Elástico YS (n = 1,065) ---
        X_ys = build_ys_feature_frame(df_filtered)
        y_ys = df_filtered["Límite Elástico - YS (MPa)"].to_numpy(dtype=float)
        groups_ys = df_filtered["Fórmula Química"].to_numpy()
        self.ys_feature_names = list(X_ys.columns)

        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        oof_ys_kf = np.zeros_like(y_ys)
        for tr, va in kf.split(X_ys):
            reg = ExtraTreesRegressor(
                n_estimators=200, max_depth=16, min_samples_leaf=2, random_state=42, n_jobs=-1
            )
            reg.fit(X_ys.iloc[tr], y_ys[tr])
            oof_ys_kf[va] = reg.predict(X_ys.iloc[va])

        oof_ys_et_gkf = np.zeros_like(y_ys)
        oof_ys_rf_gkf = np.zeros_like(y_ys)
        oof_ys_ridge_gkf = np.zeros_like(y_ys)
        for tr, va in gkf.split(X_ys, y_ys, groups=groups_ys):
            reg_et = ExtraTreesRegressor(
                n_estimators=200, max_depth=16, min_samples_leaf=2, random_state=42, n_jobs=-1
            )
            reg_et.fit(X_ys.iloc[tr], y_ys[tr])
            oof_ys_et_gkf[va] = reg_et.predict(X_ys.iloc[va])

            reg_rf = RandomForestRegressor(
                n_estimators=200, max_depth=16, min_samples_leaf=2, random_state=42, n_jobs=-1
            )
            reg_rf.fit(X_ys.iloc[tr], y_ys[tr])
            oof_ys_rf_gkf[va] = reg_rf.predict(X_ys.iloc[va])

            pipe_ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=15.0))])
            pipe_ridge.fit(X_ys.iloc[tr], y_ys[tr])
            oof_ys_ridge_gkf[va] = np.clip(pipe_ridge.predict(X_ys.iloc[va]), 10.0, None)

        self.ys_model.fit(X_ys, y_ys)
        ys_importances = pd.Series(
            self.ys_model.feature_importances_, index=self.ys_feature_names
        ).sort_values(ascending=False)

        cm_gkf = confusion_matrix(y_phase, oof_phase_gkf, labels=PHASE_CLASSES)

        self.metrics_summary = {
            "phase_classification": {
                "n_samples": int(len(y_phase)),
                "n_unique_formulas": int(df_dedup["Fórmula Química"].nunique()),
                "classes": PHASE_CLASSES,
                "guo_rule_3class_accuracy": round(guo_acc, 4),
                "guo_rule_3class_macro_f1": round(guo_f1, 4),
                "guo_single_phase_bcc_fcc_accuracy": round(guo_sp_acc, 4),
                "extratrees_stratified_kfold_accuracy": round(float(accuracy_score(y_phase, oof_phase_skf)), 4),
                "extratrees_stratified_kfold_macro_f1": round(float(f1_score(y_phase, oof_phase_skf, average="macro")), 4),
                "randomforest_groupkfold_accuracy": round(float(accuracy_score(y_phase, oof_rf_gkf)), 4),
                "randomforest_groupkfold_macro_f1": round(float(f1_score(y_phase, oof_rf_gkf, average="macro")), 4),
                "extratrees_groupkfold_accuracy": round(float(accuracy_score(y_phase, oof_phase_gkf)), 4),
                "extratrees_groupkfold_macro_f1": round(float(f1_score(y_phase, oof_phase_gkf, average="macro")), 4),
                "confusion_matrix_groupkfold": cm_gkf.tolist(),
                "top_features": [
                    {"feature": k, "importance": round(float(v), 4)}
                    for k, v in phase_importances.head(12).items()
                ],
            },
            "ys_regression": {
                "n_samples": int(len(y_ys)),
                "n_unique_formulas": int(df_filtered["Fórmula Química"].nunique()),
                "ridge_groupkfold": {
                    "r2": round(float(r2_score(y_ys, oof_ys_ridge_gkf)), 4),
                    "mae_mpa": round(float(mean_absolute_error(y_ys, oof_ys_ridge_gkf)), 2),
                    "rmse_mpa": round(float(np.sqrt(mean_squared_error(y_ys, oof_ys_ridge_gkf))), 2),
                },
                "randomforest_groupkfold": {
                    "r2": round(float(r2_score(y_ys, oof_ys_rf_gkf)), 4),
                    "mae_mpa": round(float(mean_absolute_error(y_ys, oof_ys_rf_gkf)), 2),
                    "rmse_mpa": round(float(np.sqrt(mean_squared_error(y_ys, oof_ys_rf_gkf))), 2),
                },
                "extratrees_groupkfold": {
                    "r2": round(float(r2_score(y_ys, oof_ys_et_gkf)), 4),
                    "mae_mpa": round(float(mean_absolute_error(y_ys, oof_ys_et_gkf)), 2),
                    "rmse_mpa": round(float(np.sqrt(mean_squared_error(y_ys, oof_ys_et_gkf))), 2),
                },
                "extratrees_standard_kfold": {
                    "r2": round(float(r2_score(y_ys, oof_ys_kf)), 4),
                    "mae_mpa": round(float(mean_absolute_error(y_ys, oof_ys_kf)), 2),
                    "rmse_mpa": round(float(np.sqrt(mean_squared_error(y_ys, oof_ys_kf))), 2),
                },
                "top_features": [
                    {"feature": k, "importance": round(float(v), 4)}
                    for k, v in ys_importances.head(12).items()
                ],
                "oof_predictions_sample": [
                    {
                        "formula": str(df_filtered.iloc[i]["Fórmula Química"]),
                        "phase": str(df_filtered.iloc[i]["Estructura Cristalina"]),
                        "temp_c": float(df_filtered.iloc[i]["Temperatura de Prueba (°C)"]),
                        "actual_ys": round(float(y_ys[i]), 1),
                        "pred_ys": round(float(oof_ys_et_gkf[i]), 1),
                    }
                    for i in range(len(y_ys))
                ],
            },
        }
        return self.metrics_summary

    def predict_virtual_alloy(
        self,
        formula: str,
        processing_method: str = "Fundición (Cast)",
        test_temp_c: float = 25.0,
        test_mode: str = "Compresión (C)",
        include_thermal_curve: bool = True,
    ) -> Dict[str, object]:
        """
        Evalúa cualquier fórmula química MPEA propuesta por el usuario:
        - Descriptores exactos de Hume-Rothery y termodinámica.
        - Distribución de probabilidad de fase cristalina (ML + Regla VEC de Guo).
        - Predicción de Límite Elástico (MPa), Resistencia Específica e intervalo [P15, P85].
        - Curva térmica completa (-196 °C a 1400 °C) y las 5 aleaciones experimentales más cercanas.
        """
        comp = parse_formula(formula)
        desc, X_p, X_y = _single_record_frames(comp, processing_method, test_temp_c, test_mode)

        probs = self.phase_model.predict_proba(X_p)[0]
        class_labels = list(self.phase_model.classes_)
        prob_map = {cls: round(float(p), 4) for cls, p in zip(class_labels, probs)}
        pred_phase = max(prob_map.items(), key=lambda kv: kv[1])[0]

        # Predicción por cada árbol del ensamble para cuantificar dispersión [P15, P85]
        X_y_arr = X_y.to_numpy(dtype=float)
        tree_preds = np.array([tree.predict(X_y_arr)[0] for tree in self.ys_model.estimators_], dtype=float)
        ys_mean = float(np.mean(tree_preds))
        ys_p15 = float(np.percentile(tree_preds, 15))
        ys_p85 = float(np.percentile(tree_preds, 85))
        rho = float(desc["Densidad Teórica ROM (g/cm³)"])

        thermal_curve = []
        if include_thermal_curve:
            curve_temps = [-196, -100, 25, 200, 400, 600, 800, 1000, 1200, 1400]
            curve_rows = []
            for t_pt in curve_temps:
                _, _, X_y_pt = _single_record_frames(comp, processing_method, float(t_pt), test_mode)
                curve_rows.append(X_y_pt)
            X_curve = pd.concat(curve_rows, ignore_index=True)
            X_curve_arr = X_curve.to_numpy(dtype=float)
            all_tree_curve = np.array([tree.predict(X_curve_arr) for tree in self.ys_model.estimators_])
            means_c = np.mean(all_tree_curve, axis=0)
            p15_c = np.percentile(all_tree_curve, 15, axis=0)
            p85_c = np.percentile(all_tree_curve, 85, axis=0)
            tm_k = float(desc["Temp. Fusión Teórica Tm (K)"])
            for idx_t, t_pt in enumerate(curve_temps):
                thermal_curve.append({
                    "temp_c": t_pt,
                    "homologous_t": round(max(0.0, (t_pt + 273.15) / tm_k), 3),
                    "ys_pred_mpa": round(float(means_c[idx_t]), 1),
                    "ys_p15_mpa": round(float(p15_c[idx_t]), 1),
                    "ys_p85_mpa": round(float(p85_c[idx_t]), 1),
                })

        neighbors = self.find_nearest_experimental_alloys(comp, top_k=5)

        return {
            "formula_input": formula,
            "pretty_composition": format_pretty_formula(comp),
            "atomic_fractions": {k: round(v, 4) for k, v in sorted(comp.items(), key=lambda x: -x[1])},
            "conditions": {
                "processing_method": processing_method,
                "test_temp_c": float(test_temp_c),
                "test_mode": test_mode,
            },
            "descriptors": desc,
            "phase_prediction": {
                "predicted_class": pred_phase,
                "probabilities": prob_map,
                "guo_vec_rule": desc["Fase Predicha (Regla VEC de Guo)"],
            },
            "mechanical_prediction": {
                "ys_mpa": round(ys_mean, 1),
                "ys_p15_mpa": round(ys_p15, 1),
                "ys_p85_mpa": round(ys_p85, 1),
                "specific_ys": round(ys_mean / rho, 1),
                "specific_ys_p15": round(ys_p15 / rho, 1),
                "specific_ys_p85": round(ys_p85 / rho, 1),
            },
            "thermal_curve": thermal_curve,
            "nearest_experimental": neighbors,
        }

    def find_nearest_experimental_alloys(
        self, composition: Dict[str, float], top_k: int = 5
    ) -> List[Dict[str, object]]:
        """Encuentra las aleaciones experimentales reales más similares por similitud coseno estequiométrica."""
        if self.df_reference is None or self.ref_comp_matrix is None:
            return []

        q_vec = np.array([composition.get(el, 0.0) for el in ALL_ELEMENTS_SORTED], dtype=float)
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            return []

        ref_norms = np.linalg.norm(self.ref_comp_matrix, axis=1)
        sims = (self.ref_comp_matrix @ q_vec) / np.maximum(1e-12, ref_norms * q_norm)

        df_tmp = self.df_reference.copy()
        df_tmp["_sim"] = sims
        # Priorizar registros con límite elástico reportado y agrupar por fórmula única
        df_tmp["_has_ys"] = df_tmp["Límite Elástico - YS (MPa)"].notna().astype(int)
        df_tmp = df_tmp.sort_values(
            by=["_sim", "_has_ys"], ascending=[False, False]
        ).drop_duplicates(subset=["Fórmula Química"])

        results = []
        for _, row in df_tmp.head(top_k).iterrows():
            ys_val = row["Límite Elástico - YS (MPa)"]
            el_val = row["Elongación Total (%)"]
            hv_val = row["Dureza Vickers (HV)"]
            temp_val = row["Temperatura de Prueba (°C)"]
            results.append({
                "formula": str(row["Fórmula Química"]),
                "similarity_pct": round(float(row["_sim"]) * 100.0, 1),
                "phase": str(row["Estructura Cristalina"]),
                "microstructure": None if pd.isna(row["Microestructura Detallada"]) else str(row["Microestructura Detallada"]),
                "processing": None if pd.isna(row["Método de Procesamiento"]) else str(row["Método de Procesamiento"]),
                "temp_c": None if pd.isna(temp_val) else float(temp_val),
                "ys_mpa": None if pd.isna(ys_val) else float(ys_val),
                "elong_pct": None if pd.isna(el_val) else float(el_val),
                "hv": None if pd.isna(hv_val) else float(hv_val),
                "density": float(row["Densidad Calculada (g/cm³)"]),
                "doi": str(row["DOI de Publicación"]),
                "year": int(row["Año de Publicación"]),
            })
        return results

    def export_compact_browser_forest(self, n_trees_export: int = 35, max_depth_export: int = 9) -> Dict[str, object]:
        """
        Entrena y serializa una versión ultraligera de los bosques de decisión en JSON puro
        (~200 KB) para permitir inferencia instantánea en el navegador incluso en modo estático
        (GitHub Pages / archivo local sin servidor Python).
        """
        if self.df_reference is None:
            raise RuntimeError("Debe llamarse fit_and_evaluate() antes de exportar el modelo web.")

        df_dedup = self.df_reference
        df_filtered = df_dedup.dropna(
            subset=[
                "Límite Elástico - YS (MPa)",
                "Temperatura de Prueba (°C)",
                "Estructura Cristalina",
                "Densidad Calculada (g/cm³)",
            ]
        ).reset_index(drop=True)

        X_p = build_phase_feature_frame(df_dedup)
        y_p = df_dedup["Estructura Cristalina"].to_numpy()

        X_y = build_ys_feature_frame(df_filtered)
        y_y = df_filtered["Límite Elástico - YS (MPa)"].to_numpy(dtype=float)

        clf_compact = ExtraTreesClassifier(
            n_estimators=n_trees_export,
            max_depth=max_depth_export,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=42,
        )
        clf_compact.fit(X_p, y_p)

        reg_compact = ExtraTreesRegressor(
            n_estimators=n_trees_export,
            max_depth=max_depth_export + 1,
            min_samples_leaf=3,
            random_state=42,
        )
        reg_compact.fit(X_y, y_y)

        def serialize_tree(tree_obj, is_classifier: bool) -> List[List[float]]:
            t = tree_obj.tree_
            nodes = []
            for i in range(t.node_count):
                left = int(t.children_left[i])
                right = int(t.children_right[i])
                if left == -1:
                    val = t.value[i][0]
                    if is_classifier:
                        tot = float(np.sum(val))
                        probs = [round(float(v / tot), 3) if tot > 0 else 0.0 for v in val]
                        nodes.append([-1, probs])
                    else:
                        nodes.append([-1, round(float(val[0]), 1)])
                else:
                    nodes.append([
                        int(t.feature[i]),
                        round(float(t.threshold[i]), 4),
                        left,
                        right,
                    ])
            return nodes

        return {
            "phase_classes": list(clf_compact.classes_),
            "phase_features": list(X_p.columns),
            "ys_features": list(X_y.columns),
            "phase_trees": [serialize_tree(est, True) for est in clf_compact.estimators_],
            "ys_trees": [serialize_tree(est, False) for est in reg_compact.estimators_],
        }
