"""Superdense coding protocol: Bell pair, Alice's encoder, Bob's decoder.

Qubit convention (matching Qiskit's little-endian readout):
    Alice = qubit 1 (q1, displayed on the LEFT)
    Bob   = qubit 0 (q0, displayed on the RIGHT)
"""
from __future__ import annotations

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.quantum_info import Statevector, partial_trace

ALICE, BOB = 1, 0
MESSAGES = ["00", "01", "10", "11"]

MESSAGE_META = {
    "00": {
        "gate": "I (Identity)",
        "gates_short": [],
        "bell_state": "|Φ⁺⟩",
        "equation": "(|00⟩ + |11⟩) / √2",
        "description": "No gate applied; shared pair stays in |Φ⁺⟩.",
    },
    "01": {
        "gate": "X (Bit-flip)",
        "gates_short": ["X"],
        "bell_state": "|Ψ⁺⟩",
        "equation": "(|01⟩ + |10⟩) / √2",
        "description": "Pauli-X flips Alice's qubit, moving the pair to the odd-parity |Ψ⁺⟩ state.",
    },
    "10": {
        "gate": "Z (Phase-flip)",
        "gates_short": ["Z"],
        "bell_state": "|Φ⁻⟩",
        "equation": "(|00⟩ - |11⟩) / √2",
        "description": "Pauli-Z flips the relative phase of Alice's |1⟩ component.",
    },
    "11": {
        "gate": "Z · X (X then Z)",
        "gates_short": ["X", "Z"],
        "bell_state": "|Ψ⁻⟩",
        "equation": "(|01⟩ - |10⟩) / √2",
        "description": "Pauli-X followed by Pauli-Z produces the singlet state |Ψ⁻⟩.",
    },
}


def create_bell_pair(qc: QuantumCircuit, a: int = ALICE, b: int = BOB) -> None:
    qc.h(a)
    qc.cx(a, b)
    qc.barrier(label="Entangled")


def encode_message(qc: QuantumCircuit, qubit: int, msg: str) -> None:
    if msg not in MESSAGES:
        raise ValueError(f"Message must be one of {MESSAGES}, got {msg!r}")
    if msg[1] == "1":
        qc.x(qubit)
    if msg[0] == "1":
        qc.z(qubit)
    qc.barrier(label="In transit")


def decode_message(qc: QuantumCircuit, a: int = ALICE, b: int = BOB) -> None:
    qc.cx(a, b)
    qc.h(a)
    qc.measure_all()


def build_encoded_state_circuit(msg: str) -> QuantumCircuit:
    qc = QuantumCircuit(2)
    create_bell_pair(qc)
    encode_message(qc, ALICE, msg)
    return qc


def build_circuit(msg: str, eve: bool = False) -> QuantumCircuit:
    qc = QuantumCircuit(2)
    create_bell_pair(qc)
    encode_message(qc, ALICE, msg)
    if eve:
        record = ClassicalRegister(1, "eve")
        qc.add_register(record)
        qc.measure(ALICE, record[0])
        qc.barrier(label="Intercepted")
    decode_message(qc)
    return qc


def analyze_bell_state(msg: str) -> dict:
    sv = Statevector.from_instruction(build_encoded_state_circuit(msg))
    rho_a = partial_trace(sv, [BOB]).data
    identity_half = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex)
    is_maximally_mixed = bool(np.allclose(rho_a, identity_half, atol=1e-10))
    amplitudes = np.real_if_close(sv.data)
    basis_labels = ["|00⟩", "|01⟩", "|10⟩", "|11⟩"]

    return {
        "msg": msg,
        **MESSAGE_META[msg],
        "basis_labels": basis_labels,
        "amplitudes": [float(np.real(a)) for a in amplitudes],
        "probabilities": [float(np.abs(a) ** 2) for a in amplitudes],
        "rho_a": [[float(np.real(x)) for x in row] for row in rho_a],
        "rho_a_imag": [[float(np.imag(x)) for x in row] for row in rho_a],
        "eve_prob_0": float(np.real(rho_a[0, 0])),
        "eve_prob_1": float(np.real(rho_a[1, 1])),
        "is_maximally_mixed": is_maximally_mixed,
    }


def circuit_text_diagram(msg: str, eve: bool = False) -> str:
    return str(build_circuit(msg, eve=eve).draw("text"))
