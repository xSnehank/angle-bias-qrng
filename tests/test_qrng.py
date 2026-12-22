"""Tests for qrng.py. The same file runs on both branches: python -m pytest"""

import math
import multiprocessing
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

import qrng
from qrng import (BACKEND_KIND, BitPool, Batch, Calibration, Chip, HealthAlarm, OutOfBits,
                  QRNG, QRNGError, QualityError)


def bits_of(text):
    return np.array([int(c) for c in text], dtype=np.uint8)


class ModelChip(Chip):
    """A pretend chip with known error rates, so the pipeline can be tested exactly."""

    name = "model"
    is_quantum = False

    def __init__(self, p0_given_1, p1_given_0, seed=1):
        self.p0_given_1 = np.array(p0_given_1)
        self.p1_given_0 = np.array(p1_given_0)
        self.random = np.random.default_rng(seed)

    def usable_qubits(self):
        return list(range(len(self.p0_given_1)))

    def run(self, circuits, qubits, shots):
        results = []
        for circuit in circuits:
            angles = np.zeros(len(qubits))
            for item in circuit.data:
                if item.operation.name == "rx":
                    angles[circuit.find_bit(item.qubits[0]).index] = item.operation.params[0]
            p = np.sin(angles / 2) ** 2
            p1 = p * (1 - self.p0_given_1[qubits]) + (1 - p) * self.p1_given_0[qubits]
            results.append((self.random.random((shots, len(qubits))) < p1).astype(np.uint8))
        return results


def leaning_chip(n=60, seed=1):
    """Every qubit leans towards 0 by 1 to 3 percent."""
    return ModelChip(np.linspace(0.03, 0.07, n), np.full(n, 0.01), seed)


@pytest.fixture
def ready():
    q = QRNG(leaning_chip())
    q.calibrate()
    q.generate()
    return q


# ---------------------------------------------------------------- NIST SP 800-22

PI_100 = bits_of("11001001000011111101101010100010001000010110100011"
                 "00001000110100110001001100011001100010100010111000")


@pytest.mark.parametrize("p, expected", [
    (lambda: qrng.frequency_test(bits_of("1011010101")), 0.527089),
    (lambda: qrng.frequency_test(PI_100), 0.109599),
    (lambda: qrng.block_frequency_test(bits_of("0110011010"), 3), 0.801252),
    (lambda: qrng.block_frequency_test(PI_100, 10), 0.706438),
    (lambda: qrng.runs_test(bits_of("1001101011")), 0.147232),
    (lambda: qrng.runs_test(PI_100), 0.500798),
    (lambda: qrng.longest_run_test(bits_of(
        "11001100000101010110110001001100111000000000001001001101010100010001001111010110"
        "100000001101011111001100111001101101100010110010")), 0.180598),
    (lambda: qrng.serial_test(bits_of("0011011101"), 3)[0], 0.808792),
    (lambda: qrng.serial_test(bits_of("0011011101"), 3)[1], 0.670320),
    (lambda: qrng.approximate_entropy_test(bits_of("0100110101"), 3), 0.261961),
    (lambda: qrng.approximate_entropy_test(PI_100, 2), 0.235301),
    (lambda: qrng.cumulative_sums_test(bits_of("1011010111"))[0], 0.4116588),
    (lambda: qrng.cumulative_sums_test(PI_100)[0], 0.219194),
    (lambda: qrng.cumulative_sums_test(PI_100)[1], 0.114866),
])
def test_nist_worked_examples(p, expected):
    assert p() == pytest.approx(expected, abs=2e-5)


def test_spectral_by_hand():
    # NIST prints 0.029523 for this example because it counts 4 peaks below the limit.
    # The five peaks are 0, 2, 4.47, 2 and 4.47 and the limit is 5.47, so all 5 are below.
    # The formula, also the one in NIST's C source, then gives:
    d = (5 - 0.95 * 10 / 2) / math.sqrt(10 * 0.95 * 0.05 / 4)
    expected = math.erfc(d / math.sqrt(2))
    assert expected == pytest.approx(0.468160, abs=1e-6)
    assert qrng.spectral_test(bits_of("1001010011")) == pytest.approx(expected)


@pytest.fixture(scope="module")
def e_million():
    """The first million binary digits of e, NIST's own large test sequence."""
    def split(a, b):                                # sum of 1/k! as an exact fraction
        if b - a == 1:
            return 1, b
        middle = (a + b) // 2
        p1, q1 = split(a, middle)
        p2, q2 = split(middle, b)
        return p1 * q2 + p2, q1 * q2
    p, q = split(0, 80_000)
    value = ((p + q) << 1_000_050) // q
    data = value.to_bytes((value.bit_length() + 7) // 8, "big")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    return bits[np.argmax(bits):][:1_000_000]


@pytest.mark.parametrize("name, p, expected", [
    ("frequency", lambda e: qrng.frequency_test(e), 0.953749),
    ("block frequency", lambda e: qrng.block_frequency_test(e, 128), 0.211072),
    ("runs", lambda e: qrng.runs_test(e), 0.561917),
    ("longest run", lambda e: qrng.longest_run_test(e), 0.718945),
    ("matrix rank", lambda e: qrng.matrix_rank_test(e), 0.306156),
    ("matrix rank, 100k bits", lambda e: qrng.matrix_rank_test(e[:100_000]), 0.532069),
    ("serial 1", lambda e: qrng.serial_test(e, 2)[0], 0.843764),
    ("serial 2", lambda e: qrng.serial_test(e, 2)[1], 0.561915),
    ("approximate entropy", lambda e: qrng.approximate_entropy_test(e, 10), 0.700073),
    ("cumulative sums forward", lambda e: qrng.cumulative_sums_test(e)[0], 0.669887),
    ("cumulative sums backward", lambda e: qrng.cumulative_sums_test(e)[1], 0.724266),
])
def test_nist_million_digits_of_e(e_million, name, p, expected):
    assert p(e_million) == pytest.approx(expected, abs=2e-5)


def test_nist_suite_accepts_fair_and_rejects_bad_bits():
    results = [qrng.run_nist_tests(qrng.computer_bits(100_000, seed=s)) for s in range(20)]
    assert sum(r["passed"] for r in results) >= 18
    assert not results[0]["skipped"]
    assert not qrng.run_nist_tests(qrng.computer_bits(100_000, 0.52, seed=1))["passed"]
    assert not qrng.run_nist_tests(np.tile([0, 1, 1, 0], 25_000))["passed"]
    assert not qrng.run_nist_tests([0, 1] * 10)["passed"]      # too short to say anything


# ------------------------------------------------------------ angle and calibration

def test_compensation_angle_gives_exactly_half():
    p0_given_1 = np.array([0.0, 0.03, 0.05, 0.01])
    p1_given_0 = np.array([0.0, 0.0, 0.01, 0.04])
    p = np.sin(qrng.compensation_angle(p0_given_1, p1_given_0) / 2) ** 2
    assert p * (1 - p0_given_1) + (1 - p) * p1_given_0 == pytest.approx([0.5] * 4)
    assert qrng.compensation_angle(0, 0) == pytest.approx(math.pi / 2)
    assert qrng.compensation_angle(0.05, 0) > math.pi / 2      # leans to 0: stronger pulse


def test_calibration_measures_the_lean_and_drops_bad_qubits(tmp_path):
    q = QRNG(ModelChip([0.05, 0.40, 0.02], [0.01, 0.01, 0.30]))
    calibration = q.calibrate(shots=50_000)
    assert calibration.qubits == [0] and calibration.dropped == [1, 2]
    assert calibration.lean[0] == pytest.approx(0.02, abs=0.002)
    calibration.save(tmp_path / "c.json")
    assert Calibration.load(tmp_path / "c.json") == calibration


def test_correction_removes_the_lean():
    q = QRNG(leaning_chip())
    q.calibrate(shots=20_000)
    standard, corrected = q.compare(shots=20_000)
    assert standard["share_of_zeros"] == pytest.approx(0.52, abs=0.002)
    assert corrected["share_of_zeros"] == pytest.approx(0.50, abs=0.002)
    assert not standard["nist_passed"] and corrected["nist_passed"]
    assert corrected["toeplitz_bits"] > standard["toeplitz_bits"] > standard["von_neumann_bits"]


def test_old_or_foreign_calibration_is_refused():
    q = QRNG(leaning_chip())
    with pytest.raises(QRNGError, match="calibrate"):
        q.measure()
    q.calibrate()
    q.calibration.backend_kind = "something else"
    with pytest.raises(QRNGError, match="other branch"):
        q.measure()
    q.calibration.backend_kind = BACKEND_KIND
    q.calibration.chip_name = "another"
    with pytest.raises(QRNGError, match="belongs to"):
        q.measure()
    q.calibration.chip_name = "model"
    q.calibration.created = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat()
    with pytest.raises(QRNGError, match="too old"):
        q.measure()


# ------------------------------------------------------------------ health and quality

def test_health_alarm_stops_keys_until_a_good_batch(ready):
    ready.aes_key()
    good = ready.chip.p0_given_1
    ready.chip.p0_given_1 = good + 0.12                         # decay suddenly gets worse
    with pytest.raises(HealthAlarm) as error:
        ready.generate()
    assert error.value.report["share_of_zeros"] > 0.52
    for issue in (ready.aes_key, ready.otp, ready.otp_seed, ready.api_key):
        with pytest.raises(HealthAlarm):
            issue()
    ready.chip.p0_given_1 = good
    ready.generate()
    ready.aes_key()


def test_a_single_drifting_qubit_is_dropped_not_fatal():
    q = QRNG(leaning_chip())
    q.calibrate()
    q.chip.p0_given_1[7] = 0.5
    report = q.generate()
    assert report["qubits_drifted"] == [7] and report["qubits_used"] == 59


def test_batch_failing_nist_is_discarded(ready):
    before = len(ready.pool)
    ready.chip.p0_given_1 = ready.chip.p0_given_1 + 0.012       # too small for the alarm
    with pytest.raises(QualityError) as error:
        ready.generate(shots=20_000)
    assert not isinstance(error.value, HealthAlarm)
    assert error.value.report["nist_raw"]["failed"]
    assert len(ready.pool) == before
    assert ready.generate(shots=20_000, strict=False)["nist_extracted"]["passed"]


# ------------------------------------------------------------------------- extraction

def test_toeplitz_matches_the_matrix_definition():
    random = np.random.default_rng(3)
    bits, seed = random.integers(0, 2, 300), random.integers(0, 2, 300 + 120 - 1)
    matrix = np.array([[seed[i - j + 299] for j in range(300)] for i in range(120)])
    assert (qrng.toeplitz_extract(bits, 120, seed) == matrix @ bits % 2).all()


def test_toeplitz_removes_heavy_bias():
    bits = qrng.computer_bits(200_000, 0.6, seed=4)
    assert not qrng.run_nist_tests(bits)["passed"]
    output = qrng.toeplitz_extract(bits)
    assert 0.70 < len(output) / len(bits) < -math.log2(0.6)
    assert abs(qrng.share_of_zeros(output) - 0.5) < 0.006


def test_min_entropy_counts_each_qubit_separately():
    # One qubit stuck at 0 and one stuck at 1 look fair together but hold no randomness.
    stuck = np.tile([0, 1], (1000, 1))
    assert qrng.share_of_zeros(stuck) == 0.5
    assert qrng.min_entropy(stuck) == 0
    assert qrng.extractable_length(stuck) == 0


def test_von_neumann():
    assert qrng.von_neumann(bits_of("0110001101")).tolist() == [0, 1, 0]
    output = qrng.von_neumann(qrng.computer_bits(400_000, 0.7, seed=5))
    assert abs(qrng.share_of_zeros(output) - 0.5) < 0.01


# ----------------------------------------------------------------------- pools and numbers

def test_conversions():
    assert qrng.bits_to_int(bits_of("1010")) == 10
    assert qrng.bits_to_bytes(bits_of("0000000111111111")) == b"\x01\xff"
    assert qrng.bits_to_bytes(qrng.bytes_to_bits(b"quantum")) == b"quantum"
    assert qrng.bits_to_floats(bits_of("1000"), 4)[0] == 0.5 + 1 / 32
    for precision in (1, 32, 52):
        for bit in (0, 1):
            assert 0 < qrng.bits_to_floats(np.full(precision, bit), precision)[0] < 1


def test_pool_never_repeats_bits():
    bits = qrng.computer_bits(1000, seed=6)
    pool = BitPool(bits[:600])
    pool.add(bits[600:])
    assert (np.concatenate([pool.take(250) for _ in range(4)]) == bits).all()
    with pytest.raises(OutOfBits):
        pool.take(1)


def test_random_numbers_are_fair():
    pool = BitPool(qrng.computer_bits(3_000_000, seed=7))
    counts = np.bincount([pool.randbelow(6) for _ in range(60_000)], minlength=6)
    assert len(counts) == 6 and np.sum((counts - 10_000) ** 2 / 10_000) < 25
    values = pool.random(50_000)
    assert abs(values.mean() - 0.5) < 0.006 and abs(values.var() - 1 / 12) < 0.002
    assert isinstance(pool.random(), float)
    deck = list(range(52))
    pool.shuffle(deck)
    assert deck != list(range(52)) and sorted(deck) == list(range(52))
    assert pool.choice(["a"]) == "a" and pool.choice("xyz") in "xyz"


def test_biased_bits_spoil_a_monte_carlo():
    # The report's shielding example: a wall two absorption lengths thick lets exp(-2) through.
    def share_through(pool):
        return np.mean(-np.log(pool.random(100_000)) > 2)
    fair = share_through(BitPool(qrng.computer_bits(3_200_000, seed=8)))
    biased = share_through(BitPool(qrng.computer_bits(3_200_000, 0.52, seed=8)))
    assert fair == pytest.approx(math.exp(-2), abs=0.004)
    assert biased > 0.145


def _draw(path, results):
    pool = BitPool(path=path)
    results.put([pool.take(64).tobytes() for _ in range(25)])


def test_programs_sharing_a_pool_file_never_get_the_same_bits(tmp_path):
    path = str(tmp_path / "pool.npz")
    BitPool(qrng.computer_bits(4 * 25 * 64, seed=9), path=path)
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    workers = [context.Process(target=_draw, args=(path, results)) for _ in range(4)]
    for worker in workers:
        worker.start()
    draws = [draw for _ in workers for draw in results.get(timeout=60)]
    for worker in workers:
        worker.join()
    assert len(set(draws)) == 100 and len(BitPool(path=path)) == 0


def test_pool_file_keeps_reports_and_refuses_the_other_branch(tmp_path):
    path = str(tmp_path / "pool.npz")
    q = QRNG(leaning_chip(), pool_file=path)
    q.calibrate()
    report = q.generate()
    left = len(q.pool)
    key = QRNG(pool_file=path).aes_key()                        # no chip needed
    assert key.report == report and len(q.pool) == left - 256

    other = str(tmp_path / "other.npz")
    BitPool(path=other).add(qrng.computer_bits(1000), {"backend_kind": "something else"})
    with pytest.raises(QRNGError, match="other branch"):
        QRNG(pool_file=other)


def test_saved_batch(tmp_path):
    q = QRNG(leaning_chip())
    q.calibrate()
    batch = q.measure(100, corrected=False)
    batch.save(tmp_path / "b.npz")
    loaded = Batch.load(tmp_path / "b.npz")
    assert (loaded.bits == batch.bits).all() and loaded.qubits == batch.qubits
    assert not loaded.corrected and len(loaded.pool()) == 6000


# ------------------------------------------------------------------------------- outputs

def test_key_formats(ready):
    assert len(ready.aes_key(128).value) == 16 and len(ready.aes_key(256).value) == 32
    with pytest.raises(ValueError):
        ready.aes_key(100)
    codes = [ready.otp().value for _ in range(300)]
    assert all(len(c) == 6 and c.isdigit() for c in codes) and len(set(codes)) > 290
    assert any(c.startswith("0") for c in codes)
    seed = ready.otp_seed().value
    assert len(seed) == 32 and set(seed) <= set("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567")
    key = ready.api_key(length=40, prefix="sk_")
    assert key.value.startswith("sk_") and len(key.value) == 43
    assert key.value not in repr(key)
    assert key.report["nist_raw"]["passed"] and key.report["is_quantum"] is False
    assert len(ready.random_bytes(12)) == 12


# ------------------------------------------------------------------ the chip, per branch

def test_branch_has_the_right_chip():
    """Catches the simulator being merged into main, or the other way round."""
    git = subprocess.run(["git", "branch", "--show-current"], capture_output=True, text=True,
                         cwd=Path(qrng.__file__).parent)
    expected = {"main": "ibm", "simulator": "simulator"}.get(git.stdout.strip())
    if expected is None:
        pytest.skip("not on main or simulator")
    assert BACKEND_KIND == expected


@pytest.mark.skipif(BACKEND_KIND != "ibm", reason="main branch only")
def test_hardware_code_path_on_an_offline_fake_chip():
    # Same Sampler code as on the real chip, but run locally: no account, no quantum minutes.
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2
    chip = Chip(FakeManilaV2())
    assert not chip.is_quantum                                  # a fake never counts as real
    ones, mixed = chip.run([qrng.rotation_circuit([0, math.pi, 0]),
                            qrng.rotation_circuit([math.pi / 2] * 3)], [3, 0, 4], 2000)
    assert ones.shape == (2000, 3) and ones.dtype == np.uint8
    assert ones.mean(axis=0) == pytest.approx([0, 1, 0], abs=0.12)
    assert mixed.mean(axis=0) == pytest.approx([0.5] * 3, abs=0.08)
    q = QRNG(chip)
    q.calibrate()
    assert q.generate(shots=20_000, strict=False)["key_bits"] > 50_000


@pytest.mark.skipif(BACKEND_KIND != "simulator", reason="simulator branch only")
def test_simulated_chip_leans_like_the_real_one():
    chip = Chip("ibm_marrakesh", seed=1)
    assert not chip.is_quantum
    qubits = chip.usable_qubits()
    bits, = chip.run([qrng.rotation_circuit([math.pi / 2] * len(qubits))], qubits, 20_000)
    properties = chip.backend.properties()
    lean = [(properties.qubit_property(q, "prob_meas0_prep1")[0]
             - properties.qubit_property(q, "prob_meas1_prep0")[0]) / 2 for q in qubits]
    measured = 0.5 - bits.mean(axis=0)
    assert np.max(np.abs(lean)) > 0.02                          # some qubits lean a lot
    assert np.abs(measured - lean).max() < 5 * 0.5 / math.sqrt(20_000) + 0.002


@pytest.mark.skipif(BACKEND_KIND != "simulator", reason="simulator branch only")
def test_full_pipeline_on_the_simulated_chip():
    q = QRNG(Chip("ibm_marrakesh", seed=2))
    q.calibrate()
    standard, corrected = q.compare()
    assert corrected["mean_qubit_lean"] < standard["mean_qubit_lean"]
    report = q.generate(strict=False)
    assert report["is_quantum"] is False and report["key_bits"] > 400_000
    assert len(q.aes_key().value) == 32
