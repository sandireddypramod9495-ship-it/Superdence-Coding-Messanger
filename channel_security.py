"""Quantum channel simulation: ideal, noisy hardware, and Eve interception."""
from __future__ import annotations

from collections import Counter
import random

import numpy as np
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

from superdense_protocol import MESSAGE_META, MESSAGES, build_circuit
from text_codec import bit_pairs_to_text, text_to_bit_pairs


def make_simulator(
    cx_error: float = 0.0,
    readout_error: float = 0.0,
    seed: int | None = 42,
) -> AerSimulator:
    noise = NoiseModel()
    if cx_error > 0:
        noise.add_all_qubit_quantum_error(depolarizing_error(cx_error, 2), ["cx"])
    if readout_error > 0:
        r = readout_error
        noise.add_all_qubit_readout_error(ReadoutError([[1 - r, r], [r, 1 - r]]))
    kwargs = {"noise_model": noise}
    if seed is not None:
        kwargs["seed_simulator"] = seed
    return AerSimulator(**kwargs)


def transmit(pairs: list[str], sim: AerSimulator, eve: bool = False) -> tuple[list[str], list[str | None]]:
    received: list[str | None] = [None] * len(pairs)
    spied: list[str | None] = [None] * len(pairs)
    for msg, count in Counter(pairs).items():
        shots = sim.run(build_circuit(msg, eve=eve), shots=count, memory=True).result().get_memory()
        positions = (i for i, p in enumerate(pairs) if p == msg)
        for i, shot in zip(positions, shots):
            parts = shot.split()
            received[i] = parts[0]
            spied[i] = parts[1] if eve else None
    return [r for r in received if r is not None], spied


def bit_error_rate(sent: list[str], received: list[str]) -> float:
    s, r = "".join(sent), "".join(received)
    if not s:
        return 0.0
    return sum(a != b for a, b in zip(s, r)) / len(s)


def packet_error_rate(sent: list[str], received: list[str]) -> float:
    if not sent:
        return 0.0
    return sum(a != b for a, b in zip(sent, received)) / len(sent)


def theoretical_ber(cx_error: float | np.ndarray, readout_error: float = 0.0):
    base = (1.0 - (1.0 - cx_error) ** 2) / 2.0
    return readout_error + (1.0 - 2.0 * readout_error) * base


def transmit_message_detailed(
    text: str,
    cx_error: float = 0.0,
    readout_error: float = 0.0,
    eve: bool = False,
    seed: int = 42,
    spot_check_count: int = 0,
) -> dict:
    if not text or not text.isascii():
        raise ValueError("Message must be non-empty ASCII text.")

    pairs = text_to_bit_pairs(text)
    sim = make_simulator(cx_error=cx_error, readout_error=readout_error, seed=seed)
    received, spied = transmit(pairs, sim, eve=eve)
    decoded_text = bit_pairs_to_text(received)

    packets = []
    for idx, (sent_p, got_p, eve_bit) in enumerate(zip(pairs, received, spied)):
        char_idx = idx // 4
        meta = MESSAGE_META[sent_p]
        packets.append(
            {
                "index": idx,
                "char_index": char_idx,
                "char": text[char_idx],
                "packet_in_char": idx % 4,
                "sent": sent_p,
                "received": got_p,
                "eve_bit": eve_bit,
                "correct": sent_p == got_p,
                "z_error": sent_p[0] != got_p[0],
                "x_error": sent_p[1] != got_p[1],
                "gate": meta["gate"],
                "bell_state": meta["bell_state"],
                "equation": meta["equation"],
            }
        )

    characters = []
    for char_idx, ch in enumerate(text):
        sent_slice = pairs[char_idx * 4 : (char_idx + 1) * 4]
        got_slice = received[char_idx * 4 : (char_idx + 1) * 4]
        sent_bin = "".join(sent_slice)
        got_bin = "".join(got_slice)
        got_byte = int(got_bin, 2)
        got_char = chr(got_byte) if got_byte < 128 else ""
        characters.append(
            {
                "index": char_idx,
                "sent_char": ch,
                "received_char": got_char,
                "sent_ascii": ord(ch),
                "received_ascii": got_byte,
                "sent_binary": sent_bin,
                "received_binary": got_bin,
                "match": sent_bin == got_bin,
                "packets": packets[char_idx * 4 : (char_idx + 1) * 4],
            }
        )

    spot_check = None
    if spot_check_count > 0:
        rng = random.Random(seed)
        test_sent = [rng.choice(MESSAGES) for _ in range(spot_check_count)]
        test_got, _ = transmit(test_sent, make_simulator(cx_error, readout_error, seed=seed + 1000), eve=eve)
        mismatches = sum(a != b for a, b in zip(test_sent, test_got))
        spot_check = {
            "count": spot_check_count,
            "mismatches": mismatches,
            "mismatch_rate": mismatches / spot_check_count,
            "tampering_detected": mismatches > 0 and (eve or mismatches / spot_check_count > 0.25),
            "alert": mismatches > 0,
            "detection_probability_vs_eve": 1.0 - (0.5 ** spot_check_count),
        }

    ber = bit_error_rate(pairs, received)
    per = packet_error_rate(pairs, received)
    char_errors = sum(not c["match"] for c in characters)
    return {
        "sent_text": text,
        "decoded_text": decoded_text,
        "char_count": len(text),
        "char_errors": char_errors,
        "qubits_sent": len(pairs),
        "classical_qubits_required": 2 * len(pairs),
        "qubits_saved": len(pairs),
        "savings_percent": 50.0,
        "cx_error": cx_error,
        "readout_error": readout_error,
        "eve": eve,
        "ber": ber,
        "per": per,
        "bit_accuracy": 1.0 - ber,
        "packet_accuracy": 1.0 - per,
        "exact_match": decoded_text == text,
        "characters": characters,
        "packets": packets,
        "spot_check": spot_check,
    }


def eve_report(sim: AerSimulator | None = None, shots: int = 20_000, seed: int = 42) -> list[dict]:
    rows = []
    for idx, msg in enumerate(MESSAGES):
        run_sim = sim if sim is not None else make_simulator(seed=seed + idx)
        sent = [msg] * shots
        got, spied = transmit(sent, run_sim, eve=True)
        rows.append(
            {
                "msg": msg,
                "bell_state": MESSAGE_META[msg]["bell_state"],
                "shots": shots,
                "eve_ones": spied.count("1") / shots,
                "eve_zeros": spied.count("0") / shots,
                "bob_correct": got.count(msg) / shots,
                "z_bit_errors": sum(g[0] != msg[0] for g in got) / shots,
                "x_bit_errors": sum(g[1] != msg[1] for g in got) / shots,
                "ber": bit_error_rate(sent, got),
                "per": packet_error_rate(sent, got),
            }
        )
    return rows


def run_noise_sweep(
    shots: int = 20_000,
    max_cx_error: float = 0.15,
    steps: int = 11,
    readout_rates: tuple[float, ...] = (0.0, 0.02),
    base_seed: int = 42,
) -> dict:
    rates = np.linspace(0.0, max_cx_error, steps)
    sent = MESSAGES * (shots // 4)
    if not sent:
        sent = MESSAGES
    total_shots = len(sent)
    curves = {}
    for r_idx, readout in enumerate(readout_rates):
        simulated = []
        theory = []
        for p_idx, p in enumerate(rates):
            sim = make_simulator(float(p), float(readout), seed=base_seed + r_idx * 100 + p_idx)
            got, _ = transmit(sent, sim, eve=False)
            simulated.append(bit_error_rate(sent, got))
            theory.append(float(theoretical_ber(float(p), float(readout))))
        curves[f"{readout:.4f}"] = {
            "readout_error": float(readout),
            "simulated_ber": simulated,
            "theory_ber": theory,
        }
    return {
        "shots_per_point": total_shots,
        "cx_rates": [float(r) for r in rates],
        "curves": curves,
    }
