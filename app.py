"""Interactive Web Application server for Project 13: Superdense Coding Messenger."""
from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import threading
import traceback
from urllib.parse import urlparse

import matplotlib
matplotlib.use("Agg")
import numpy as np
import qiskit
from qiskit.primitives import StatevectorSampler
import qiskit_aer

from channel_security import (
    eve_report,
    make_simulator,
    run_noise_sweep,
    transmit_message_detailed,
)
from superdense_protocol import (
    MESSAGES,
    analyze_bell_state,
    build_circuit,
    circuit_text_diagram,
)
from visualizations import OUTPUT_DIR, render_circuit_base64

ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"
PLOT_LOCK = threading.Lock()

GALLERY_META = [
    ("circuits.png", "Quantum Circuits", "All four ideal Bell-state encoding circuits plus Eve mid-circuit interception."),
    ("histograms.png", "Ideal Histograms", "StatevectorSampler readout counts across 00, 01, 10, and 11 (100% deterministic)."),
    ("reduced_density_matrix.png", "Reduced Density Matrix ρ_A", "Proof that all four Bell states share identical local state ρ_A = I/2."),
    ("eve_attack.png", "Eavesdropper (Eve) Attack", "Eve sees 50/50 noise while Bob suffers ~50% Z-bit error (~25% overall BER)."),
    ("ber_vs_noise.png", "Hardware Noise Sweep", "AerSimulator BER vs CX depolarizing error with exact analytical theory curves."),
    ("qubit_savings.png", "Channel Throughput Savings", "Classical (8 qubits/char) vs Superdense Coding (4 flying qubits/char)."),
]


def _clamp_int(val, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(val)))
    except (TypeError, ValueError):
        return default


def _clamp_float(val, default: float, lo: float, hi: float) -> float:
    try:
        return max(lo, min(hi, float(val)))
    except (TypeError, ValueError):
        return default


def _safe_child(base: Path, name: str) -> Path | None:
    try:
        target = (base / name).resolve()
        target.relative_to(base.resolve())
        return target if target.is_file() else None
    except ValueError:
        return None


class SuperdenseHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        print(f"[HTTP] {self.address_string()} - {format % args}", flush=True)

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        ctype, _ = mimetypes.guess_type(str(path))
        if ctype is None:
            ctype = "application/octet-stream"
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            target = STATIC_DIR / "index.html"
            if target.is_file():
                self._send_file(target)
                return
            self._send_json({"error": "index.html missing"}, HTTPStatus.NOT_FOUND)
            return
        if path.startswith("/static/"):
            target = _safe_child(STATIC_DIR, path[len("/static/"):])
            if target:
                self._send_file(target)
                return
            self._send_json({"error": "Static asset not found"}, HTTPStatus.NOT_FOUND)
            return
        if path.startswith("/outputs/"):
            target = _safe_child(OUTPUT_DIR, path[len("/outputs/"):])
            if target:
                self._send_file(target)
                return
            self._send_json({"error": "Output figure not found"}, HTTPStatus.NOT_FOUND)
            return
        if path == "/api/health":
            self._send_json(
                {
                    "status": "ok",
                    "versions": {
                        "qiskit": qiskit.__version__,
                        "qiskit_aer": qiskit_aer.__version__,
                        "numpy": np.__version__,
                        "matplotlib": matplotlib.__version__,
                    },
                }
            )
            return
        if path == "/api/gallery":
            items = []
            for filename, title, desc in GALLERY_META:
                fp = OUTPUT_DIR / filename
                if fp.is_file():
                    items.append(
                        {
                            "filename": filename,
                            "url": f"/outputs/{filename}",
                            "title": title,
                            "description": desc,
                            "size_kb": round(fp.stat().st_size / 1024, 1),
                        }
                    )
            self._send_json({"items": items})
            return
        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._read_json_body()
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body"}, HTTPStatus.BAD_REQUEST)
            return
        try:
            if path == "/api/transmit":
                text = str(body.get("message", "QUANTUM"))
                if not text:
                    self._send_json({"error": "Message cannot be empty."}, HTTPStatus.BAD_REQUEST)
                    return
                if len(text) > 80:
                    self._send_json({"error": "Keep message length at 80 characters or fewer."}, HTTPStatus.BAD_REQUEST)
                    return
                if not text.isascii():
                    self._send_json({"error": "Only ASCII characters are supported."}, HTTPStatus.BAD_REQUEST)
                    return
                result = transmit_message_detailed(
                    text=text,
                    cx_error=_clamp_float(body.get("cx_error", 0.0), 0.0, 0.0, 0.25),
                    readout_error=_clamp_float(body.get("readout_error", 0.0), 0.0, 0.0, 0.25),
                    eve=bool(body.get("eve", False)),
                    seed=_clamp_int(body.get("seed", 42), 42, 0, 1_000_000),
                    spot_check_count=_clamp_int(body.get("spot_check_count", 20), 20, 0, 100),
                )
                self._send_json(result)
                return
            if path == "/api/protocol":
                msg = str(body.get("msg", "11"))
                if msg not in MESSAGES:
                    self._send_json({"error": f"msg must be one of {MESSAGES}"}, HTTPStatus.BAD_REQUEST)
                    return
                eve = bool(body.get("eve", False))
                shots = _clamp_int(body.get("shots", 1024), 1024, 64, 16384)
                seed = _clamp_int(body.get("seed", 42), 42, 0, 1_000_000)
                qc = build_circuit(msg, eve=eve)
                eve_counts = None
                if eve:
                    mem = make_simulator(seed=seed).run(qc, shots=shots, memory=True).result().get_memory()
                    bob_counts = {m: 0 for m in MESSAGES}
                    eve_counts = {"0": 0, "1": 0}
                    for shot in mem:
                        b_bit, e_bit = shot.split()
                        bob_counts[b_bit] = bob_counts.get(b_bit, 0) + 1
                        eve_counts[e_bit] = eve_counts.get(e_bit, 0) + 1
                    sim_used = "AerSimulator (mid-circuit measurement)"
                else:
                    raw = StatevectorSampler(seed=seed).run([qc], shots=shots).result()[0].data.meas.get_counts()
                    bob_counts = {m: raw.get(m, 0) for m in MESSAGES}
                    sim_used = "StatevectorSampler (ideal)"
                with PLOT_LOCK:
                    circuit_png = render_circuit_base64(msg, eve=eve, dark=True)
                self._send_json(
                    {
                        "msg": msg,
                        "eve": eve,
                        "shots": shots,
                        "simulator": sim_used,
                        "bob_counts": bob_counts,
                        "eve_counts": eve_counts,
                        "state": analyze_bell_state(msg),
                        "circuit_text": circuit_text_diagram(msg, eve=eve),
                        "circuit_image": f"data:image/png;base64,{circuit_png}",
                    }
                )
                return
            if path == "/api/eve-benchmark":
                shots = _clamp_int(body.get("shots", 4000), 4000, 200, 50000)
                seed = _clamp_int(body.get("seed", 42), 42, 0, 1_000_000)
                self._send_json({"shots": shots, "rows": eve_report(shots=shots, seed=seed)})
                return
            if path == "/api/noise-sweep":
                shots = _clamp_int(body.get("shots", 4000), 4000, 400, 40000)
                max_cx = _clamp_float(body.get("max_cx_error", 0.15), 0.15, 0.02, 0.25)
                readout = _clamp_float(body.get("readout_error", 0.02), 0.02, 0.0, 0.15)
                steps = _clamp_int(body.get("steps", 11), 11, 5, 21)
                base_seed = _clamp_int(body.get("base_seed", 42), 42, 0, 1_000_000)
                rates = (0.0,) if readout == 0.0 else (0.0, readout)
                self._send_json(run_noise_sweep(shots=shots, max_cx_error=max_cx, steps=steps, readout_rates=rates, base_seed=base_seed))
                return
            self._send_json({"error": "Endpoint not found"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            traceback.print_exc()
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Superdense Coding Messenger Web App")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), SuperdenseHandler)
    print(f"Superdense Coding Messenger Web App running at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
