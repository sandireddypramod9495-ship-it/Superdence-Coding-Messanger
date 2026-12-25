"""Publication-quality Matplotlib visualisations for Superdense Coding Messenger."""
from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyBboxPatch, Rectangle
import numpy as np

from channel_security import theoretical_ber
from superdense_protocol import MESSAGE_META, MESSAGES, analyze_bell_state

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def _draw_meter(ax, x: float, y: float, size: float, fc: str, ec: str, fg: str) -> None:
    box = FancyBboxPatch(
        (x - size / 2, y - size / 2), size, size,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=1.5, zorder=4,
    )
    ax.add_patch(box)
    arc = Arc((x, y - size * 0.14), size * 0.62, size * 0.56, angle=0, theta1=18, theta2=162, color=fg, lw=1.4, zorder=5)
    ax.add_patch(arc)
    ax.plot([x, x + size * 0.22], [y - size * 0.14, y + size * 0.22], color=fg, lw=1.5, zorder=5)


def _draw_gate(ax, x: float, y: float, label: str, size: float, fc: str, ec: str, fg: str) -> None:
    box = FancyBboxPatch(
        (x - size / 2, y - size / 2), size, size,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=4,
    )
    ax.add_patch(box)
    ax.text(x, y, label, ha="center", va="center", fontsize=11, fontweight="bold", color=fg, zorder=5)


def _draw_cx(ax, x: float, y_ctrl: float, y_tgt: float, color: str, bg: str) -> None:
    ax.plot([x, x], [y_ctrl, y_tgt], color=color, lw=2.0, zorder=3)
    ax.scatter([x], [y_ctrl], s=85, color=color, zorder=4)
    r = 0.22
    circle = plt.Circle((x, y_tgt), r, facecolor=bg, edgecolor=color, lw=2.0, zorder=4)
    ax.add_patch(circle)
    ax.plot([x - r, x + r], [y_tgt, y_tgt], color=color, lw=1.8, zorder=5)
    ax.plot([x, x], [y_tgt - r, y_tgt + r], color=color, lw=1.8, zorder=5)


def draw_single_circuit(ax, msg: str, eve: bool = False, dark: bool = False) -> None:
    meta = MESSAGE_META[msg]
    if dark:
        bg, wire, fg, muted = "#0f172a", "#94a3b8", "#f8fafc", "#cbd5e1"
        c_band = ["#1e1b4b", "#083344", "#3f1d2e" if eve else "#172554", "#064e3b"]
        c_band_label = ["#c4b5fd", "#67e8f9", "#fda4af" if eve else "#93c5fd", "#6ee7b7"]
        gate_h, gate_x, gate_z = ("#4f46e5", "#818cf8", "#fff"), ("#0284c7", "#38bdf8", "#fff"), ("#7c3aed", "#c4b5fd", "#fff")
        gate_cx, meter_c, eve_meter_c, barrier_c = "#a78bfa", ("#1e293b", "#34d399", "#34d399"), ("#4c0519", "#fb7185", "#fda4af"), "#475569"
    else:
        bg, wire, fg, muted = "#ffffff", "#334155", "#0f172a", "#475569"
        c_band = ["#ede9fe", "#e0f2fe", "#ffe4e6" if eve else "#f1f5f9", "#d1fae5"]
        c_band_label = ["#5b21b6", "#0369a1", "#be123c" if eve else "#475569", "#047857"]
        gate_h, gate_x, gate_z = ("#6366f1", "#4338ca", "#fff"), ("#0284c7", "#0369a1", "#fff"), ("#7c3aed", "#5b21b6", "#fff")
        gate_cx, meter_c, eve_meter_c, barrier_c = "#4f46e5", ("#ecfdf5", "#059669", "#065f46"), ("#fff1f2", "#e11d48", "#9f1239"), "#94a3b8"

    ax.set_facecolor(bg)
    y_a, y_b, y_c = 2.0, 1.0, 0.0
    max_x = 10.6 if eve else 9.0
    bands = [(0.55, 2.75, "1. Charlie\nBell Pair |Φ⁺⟩"), (2.85, 5.25, f"2. Alice\nEncode '{msg}'")]
    if eve:
        bands += [(5.35, 6.85, "3. Eve\nIntercept"), (6.95, 10.15, "4. Bob\nDecode & Read")]
    else:
        bands += [(5.35, 6.25, "Channel\n1 qubit"), (6.35, 8.65, "3. Bob\nDecode & Read")]
    for (x0, x1, label), fc, lc in zip(bands, c_band, c_band_label):
        ax.add_patch(Rectangle((x0, 0.42), x1 - x0, 2.18, facecolor=fc, edgecolor="none", alpha=0.58 if dark else 0.7, zorder=0))
        ax.text((x0 + x1) / 2, 2.86, label, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=lc)
    for bx in ([2.8, 5.3, 6.9] if eve else [2.8, 5.3]):
        ax.plot([bx, bx], [0.45, 2.55], linestyle="--", linewidth=1.2, color=barrier_c, zorder=2)

    ax.plot([0.4, max_x - 0.5], [y_a, y_a], color=wire, lw=1.7, zorder=1)
    ax.plot([0.4, max_x - 0.5], [y_b, y_b], color=wire, lw=1.7, zorder=1)
    ax.plot([0.4, max_x - 0.5], [y_c + 0.035, y_c + 0.035], color=muted, lw=1.1, zorder=1)
    ax.plot([0.4, max_x - 0.5], [y_c - 0.035, y_c - 0.035], color=muted, lw=1.1, zorder=1)
    ax.text(0.32, y_a, "q₁ (Alice)", ha="right", va="center", fontsize=9.2, fontweight="bold", color=fg)
    ax.text(0.32, y_b, "q₀ (Bob)", ha="right", va="center", fontsize=9.2, fontweight="bold", color=fg)
    ax.text(0.32, y_c, "c (2 bits)", ha="right", va="center", fontsize=8.8, color=muted)

    _draw_gate(ax, 1.25, y_a, "H", 0.56, *gate_h)
    _draw_cx(ax, 2.15, y_a, y_b, gate_cx, bg)
    gates = meta["gates_short"]
    if not gates:
        _draw_gate(ax, 4.05, y_a, "I", 0.56, bg if dark else "#f8fafc", wire, fg)
    elif len(gates) == 1:
        _draw_gate(ax, 4.05, y_a, gates[0], 0.56, *(gate_x if gates[0] == "X" else gate_z))
    else:
        _draw_gate(ax, 3.60, y_a, "X", 0.56, *gate_x)
        _draw_gate(ax, 4.50, y_a, "Z", 0.56, *gate_z)

    if eve:
        _draw_meter(ax, 6.10, y_a, 0.56, *eve_meter_c)
        ax.plot([6.10, 6.10], [y_a - 0.28, y_c + 0.06], color=eve_meter_c[1], lw=1.2, ls=":", zorder=2)
        ax.text(6.10, y_c - 0.26, "eve", ha="center", va="top", fontsize=7.6, color=eve_meter_c[1], fontweight="bold")
        cx_x, h_x, m_x = 7.45, 8.35, 9.35
    else:
        ax.annotate("", xy=(6.12, y_a + 0.22), xytext=(5.48, y_a + 0.22), arrowprops=dict(arrowstyle="->", color=c_band_label[2], lw=1.6))
        cx_x, h_x, m_x = 6.75, 7.45, 8.20

    _draw_cx(ax, cx_x, y_a, y_b, gate_cx, bg)
    _draw_gate(ax, h_x, y_a, "H", 0.56, *gate_h)
    _draw_meter(ax, m_x, y_a, 0.54, *meter_c)
    _draw_meter(ax, m_x, y_b, 0.54, *meter_c)
    ax.plot([m_x - 0.04, m_x - 0.04], [y_b - 0.28, y_c + 0.04], color=meter_c[1], lw=1.2, zorder=2)
    ax.plot([m_x + 0.04, m_x + 0.04], [y_b - 0.28, y_c + 0.04], color=meter_c[1], lw=1.2, zorder=2)
    ax.text(m_x, y_c - 0.26, "q₁q₀" if not eve else "~50% err", ha="center", va="top", fontsize=7.8,
            color=eve_meter_c[1] if eve else muted, fontweight="bold")
    ax.set_xlim(-1.05, max_x - 0.2)
    ax.set_ylim(-0.55, 3.55)
    ax.axis("off")


def render_circuit_base64(msg: str, eve: bool = False, dark: bool = True) -> str:
    fig, ax = plt.subplots(figsize=(9.2, 3.1), dpi=160)
    bg = "#0f172a" if dark else "#ffffff"
    fig.patch.set_facecolor(bg)
    draw_single_circuit(ax, msg, eve=eve, dark=dark)
    plt.tight_layout(pad=0.35)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=bg, dpi=160)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")
