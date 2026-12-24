"""
Servidor web local y API REST de predicción metalúrgica para MPEA Lab.

Uso:
    python app.py                 # Inicia en http://127.0.0.1:8000 y abre el navegador
    python app.py --port 8050     # Puerto personalizado
    python app.py --no-browser    # Sin abrir pestaña automáticamente
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.build_artifacts import build_all
from src.ml_models import MPEAPredictiveSuite


def create_handler(suite: MPEAPredictiveSuite):
    """Crea un manejador HTTP que sirve `web/` y expone endpoints JSON `/api/*`."""

    class MPEALabHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(WEB_DIR), **kwargs)

        def log_message(self, fmt: str, *args) -> None:
            # Registro limpio y conciso en consola
            sys.stdout.write(f"[MPEA Lab] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/health":
                self._send_json({
                    "status": "ok",
                    "mode": "python-live",
                    "engine": "ExtraTrees Ensemble (scikit-learn, 200 árboles)",
                    "python_version": sys.version.split()[0],
                })
                return

            if parsed.path == "/api/predict":
                qs = parse_qs(parsed.query)
                formula = qs.get("formula", ["Al0.5 Co1 Cr1 Fe1 Ni1"])[0]
                proc = qs.get("processing", ["Fundición (Cast)"])[0]
                test_mode = qs.get("test_mode", ["Compresión (C)"])[0]
                try:
                    temp_c = float(qs.get("temp_c", ["25"])[0])
                    result = suite.predict_virtual_alloy(
                        formula=formula,
                        processing_method=proc,
                        test_temp_c=temp_c,
                        test_mode=test_mode,
                        include_thermal_curve=True,
                    )
                    self._send_json({"ok": True, "result": result})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/metrics":
                self._send_json({"ok": True, "metrics": suite.metrics_summary})
                return

            return super().do_GET()

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/predict":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                    data = json.loads(raw_body)
                    formula = str(data.get("formula", "Al0.5 Co1 Cr1 Fe1 Ni1"))
                    proc = str(data.get("processing_method", "Fundición (Cast)"))
                    temp_c = float(data.get("test_temp_c", 25.0))
                    test_mode = str(data.get("test_mode", "Compresión (C)"))
                    result = suite.predict_virtual_alloy(
                        formula=formula,
                        processing_method=proc,
                        test_temp_c=temp_c,
                        test_mode=test_mode,
                        include_thermal_curve=bool(data.get("include_thermal_curve", True)),
                    )
                    self._send_json({"ok": True, "result": result})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            self._send_json({"ok": False, "error": "Ruta no encontrada."}, status=HTTPStatus.NOT_FOUND)

    return MPEALabHandler


def main() -> None:
    mimetypes.add_type("application/javascript", ".js")
    mimetypes.add_type("text/css", ".css")

    parser = argparse.ArgumentParser(description="Servidor interactivo MPEA Lab")
    parser.add_argument("--host", default="127.0.0.1", help="Host local (por defecto: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Puerto TCP (por defecto: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="No abrir navegador automáticamente")
    args = parser.parse_args()

    bundle_path = WEB_DIR / "data" / "mpea_bundle.js"
    if not bundle_path.exists():
        print("[MPEA Lab] Generando artefactos iniciales de datos y modelos...")
        build_all()

    print("[MPEA Lab] Inicializando motor predictivo scikit-learn en memoria...")
    suite = MPEAPredictiveSuite()
    suite.fit_and_evaluate(str(ROOT_DIR / "MPEA_dataset.csv"))

    handler_cls = create_handler(suite)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    url = f"http://{args.host}:{args.port}"
    print(f"\n==============================================================")
    print(f"  MPEA Lab activo en: {url}")
    print(f"  Presiona Ctrl+C para detener el servidor.")
    print(f"==============================================================\n")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[MPEA Lab] Servidor detenido limpiamente.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
