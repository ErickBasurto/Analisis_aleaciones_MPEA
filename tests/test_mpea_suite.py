"""
Suite integral de pruebas automatizadas para Analisis_aleaciones_MPEA y MPEA Lab:
- Integridad intacta de `MPEA_dataset.csv`
- Parser estequiométrico y física exacta de Hume-Rothery (Cantor, Senkov, correlación Citrine)
- Pruebas estadísticas no paramétricas y frontera matemática de Pareto
- Suite predictiva ML (`GroupKFold`), intervalos de incertidumbre y vecinos químicos
- Servidor HTTP + API REST `/api/health` y `/api/predict`
- Consistencia completa de IDs entre `web/app.js` y `web/index.html`
- Esquema y ejecución sin errores de `Proyecto1_Materiales.ipynb`
"""

from __future__ import annotations

import json
import math
import re
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import nbformat
import pandas as pd
import pytest

from app import create_handler
from src.ml_models import MPEAPredictiveSuite
from src.mpea_analytics import (
    compute_alloy_descriptors,
    compute_pareto_mask,
    enrich_dataset_with_metallurgy,
    parse_formula,
    run_kruskal_and_posthoc,
)

ROOT = Path(__file__).resolve().parent.parent


def test_original_dataset_integrity():
    csv_path = ROOT / "MPEA_dataset.csv"
    assert csv_path.exists(), "MPEA_dataset.csv debe existir en la raíz."
    df = pd.read_csv(csv_path)
    assert df.shape == (1545, 23), "Las dimensiones originales (1545x23) deben permanecer intactas."
    assert "FORMULA" in df.columns
    assert "PROPERTY: YS (MPa)" in df.columns


def test_formula_parser_variants():
    c1 = parse_formula("Al0.5 Co1 Cr1 Fe1 Ni1")
    c2 = parse_formula("Al0.5CoCrFeNi")
    assert math.isclose(sum(c1.values()), 1.0, rel_tol=1e-9)
    for el in c1:
        assert math.isclose(c1[el], c2[el], rel_tol=1e-9)

    c_pct = parse_formula("Ti25 Zr25 Hf25 Nb25")
    for el in ["Ti", "Zr", "Hf", "Nb"]:
        assert math.isclose(c_pct[el], 0.25, rel_tol=1e-9)

    with pytest.raises(ValueError):
        parse_formula("ElementoInexistente99")


def test_hume_rothery_canonical_alloys():
    # Aleación clásica de Cantor: CoCrFeMnNi equiatómica -> ΔS_mix = ln(5)*R, VEC = 8.00 (FCC)
    cantor = compute_alloy_descriptors(parse_formula("Co1 Cr1 Fe1 Mn1 Ni1"), test_temp_c=25.0)
    assert math.isclose(cantor["Entropía de Mezcla (ΔS_mix / R)"], math.log(5), rel_tol=1e-3)
    assert math.isclose(cantor["VEC"], 8.0, abs_tol=1e-3)
    assert cantor["Fase Predicha (Regla VEC de Guo)"] == "FCC (Cúbica Centrada en las Caras)"
    assert cantor["Entalpía de Mezcla ΔH_mix (kJ/mol)"] == pytest.approx(-4.16, abs=0.05)

    # Aleación refractaria de Senkov: NbMoTaW equiatómica -> ΔS_mix = ln(4)*R, VEC = 5.50 (BCC)
    senkov = compute_alloy_descriptors(parse_formula("Nb1 Mo1 Ta1 W1"), test_temp_c=1000.0)
    assert math.isclose(senkov["Entropía de Mezcla (ΔS_mix / R)"], math.log(4), rel_tol=1e-3)
    assert math.isclose(senkov["VEC"], 5.5, abs_tol=1e-3)
    assert senkov["Fase Predicha (Regla VEC de Guo)"] == "BCC (Cúbica Centrada en el Cuerpo)"
    assert senkov["Familia Metalúrgica"] == "Refractaria (RHEA)"
    assert 0.35 < senkov["Temperatura Homóloga (T/Tm)"] < 0.45


def test_enrichment_rom_correlation_and_stats():
    df_raw, df_dedup, df_filtered = enrich_dataset_with_metallurgy(str(ROOT / "MPEA_dataset.csv"))
    assert len(df_raw) == 1545
    assert len(df_dedup) == 1525
    assert len(df_filtered) == 1065

    r_rom = df_dedup["Densidad Calculada (g/cm³)"].corr(df_dedup["Densidad Teórica ROM (g/cm³)"])
    assert r_rom > 0.999, f"Correlación ROM esperada > 0.999, obtenida: {r_rom}"

    df_rt = df_filtered[
        (df_filtered["Temperatura de Prueba (°C)"] >= 20)
        & (df_filtered["Temperatura de Prueba (°C)"] <= 30)
    ]
    kw = run_kruskal_and_posthoc(df_rt, "Estructura Cristalina", "Límite Elástico - YS (MPa)")
    assert kw["kruskal_p"] < 1e-30
    assert kw["epsilon_sq"] > 0.20
    assert len(kw["posthoc"]) == 3

    pareto_mask = compute_pareto_mask(
        df_rt,
        "Elongación Total (%)",
        "Resistencia Específica (MPa·cm³/g)",
        maximize_x=True,
        maximize_y=True,
    )
    assert int(pareto_mask.sum()) >= 5


def test_ml_suite_and_live_http_api():
    suite = MPEAPredictiveSuite()
    metrics = suite.fit_and_evaluate(str(ROOT / "MPEA_dataset.csv"))
    assert metrics["phase_classification"]["extratrees_groupkfold_accuracy"] > 0.74
    assert metrics["ys_regression"]["extratrees_groupkfold"]["r2"] > 0.68

    handler_cls = create_handler(suite)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base_url = f"http://127.0.0.1:{port}"

        # 1. Salud del servidor
        with urllib.request.urlopen(f"{base_url}/api/health", timeout=5) as r_health:
            assert r_health.status == 200
            health_data = json.loads(r_health.read().decode("utf-8"))
            assert health_data["status"] == "ok"

        # 2. Carga de index.html estático
        with urllib.request.urlopen(f"{base_url}/", timeout=5) as r_idx:
            assert r_idx.status == 200
            html_body = r_idx.read().decode("utf-8")
            assert "MPEA Lab" in html_body
            assert "Erick Basurto" in html_body

        # 3. Predicción POST válida
        req_payload = json.dumps({
            "formula": "Ti1 Zr1 Hf1 Nb1 Ta1",
            "processing_method": "Fundición (Cast)",
            "test_temp_c": 25.0,
            "test_mode": "Tracción (T)",
            "include_thermal_curve": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/api/predict",
            data=req_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r_pred:
            assert r_pred.status == 200
            pred_json = json.loads(r_pred.read().decode("utf-8"))
            assert pred_json["ok"] is True
            res = pred_json["result"]
            mp = res["mechanical_prediction"]
            assert mp["ys_p15_mpa"] <= mp["ys_mpa"] <= mp["ys_p85_mpa"]
            assert math.isclose(sum(res["phase_prediction"]["probabilities"].values()), 1.0, abs_tol=1e-2)
            assert len(res["thermal_curve"]) == 10
            assert len(res["nearest_experimental"]) == 5

        # 4. Manejo limpio de error ante fórmula inválida
        bad_req = urllib.request.Request(
            f"{base_url}/api/predict",
            data=json.dumps({"formula": "Zz99"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=5)
        assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()


def test_frontend_dom_ids_and_notebook_validity():
    html_text = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js_text = (ROOT / "web" / "app.js").read_text(encoding="utf-8")

    html_ids = set(re.findall(r'id="([^"]+)"', html_text))
    js_ids = set(re.findall(r'getElementById\("([^"]+)"\)', js_text))
    missing_ids = js_ids - html_ids
    assert not missing_ids, f"IDs referenciados en app.js ausentes en index.html: {missing_ids}"

    assert (ROOT / "web" / "data" / "mpea_bundle.js").exists()
    assert (ROOT / "data" / "mpea_enriched.csv").exists()

    nb = nbformat.read(ROOT / "Proyecto1_Materiales.ipynb", as_version=4)
    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 8
    for c in code_cells:
        assert c.execution_count is not None and c.execution_count >= 1
        assert len(c.outputs) >= 1
        for out in c.outputs:
            assert out.output_type != "error", f"Error encontrado en celda {c.metadata.get('id')}"
