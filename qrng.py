"""
qrng.py - quantum random numbers with angle bias compensation.

This is the one module every application imports. Typical use:

    from qrng import QRNG

    q = QRNG()                  # connect to a chip
    q.calibrate()               # 1. measure each qubit's lean
    q.generate(shots=4096)      # 2-5. generate, monitor, test, extract
    key = q.aes_key(256)        # 6. output
    key.value                   # the key itself (bytes)
    key.report                  # its quality report (dict)

Sections
    1. Settings and errors
    2. The chip              <- the ONLY part that differs between the branches
    3. Calibration and angle correction
    4. Health alarm
    5. NIST SP 800-22 tests
    6. Extraction: von Neumann, min-entropy, Toeplitz hashing
    7. BitPool: turning bits into numbers
    8. QRNG: the full pipeline and the key outputs

Bits are always numpy arrays of 0s and 1s. Bits that come straight from a chip
are 2-D: one row per shot, one column per qubit.
"""

import base64
import json
import math
import os
import secrets
import string
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
from qiskit import QuantumCircuit, transpile
from scipy.signal import fftconvolve
from scipy.special import erfc, gammaincc
from scipy.stats import norm

# =============================================================================
# 1. Settings and errors
# =============================================================================

MAX_READ_ERROR = 0.10         # calibration drops qubits that misread more often than this
MAX_CALIBRATION_HOURS = 24    # IBM retunes its chips about daily, so older data is refused
BATCH_TOLERANCE = 0.01        # alarm if the whole batch is further than this from 50% zeros
QUBIT_TOLERANCE = 0.02        # a single qubit further than this from 50% is dropped
MAX_DRIFTED_SHARE = 0.10      # alarm if more than this share of the qubits drifted
NIST_ALPHA = 0.001            # p-values below this fail (SP 800-22 allows 0.001 to 0.01)
SECURITY_BITS = 64            # extracted bits are within 2^-64 of perfectly uniform


class QRNGError(Exception):
    """Base class for every error raised by this module."""


class QualityError(QRNGError):
    """A batch failed its checks and was discarded. Details are in `.report`."""

    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report or {}


class HealthAlarm(QualityError):
    """The share of 0s drifted. No keys are issued until a good batch is generated."""


class OutOfBits(QRNGError):
    """The pool does not hold enough unused bits. Generate another batch."""


# =============================================================================
# 2. The chip  (SIMULATED IBM NOISE - this section differs on the main branch)
# =============================================================================
# Both branches define the same two names, BACKEND_KIND and Chip, so the rest of
# this file and every application runs unchanged on either branch.

from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError
from qiskit_ibm_runtime import fake_provider

BACKEND_KIND = "simulator"
DEFAULT_CHIP = "ibm_marrakesh"
QUBITS_PER_GROUP = 6          # how many qubits are simulated together


class Chip:
    """A simulated IBM chip with the errors that IBM measured on the real one.

    backend: the name of a real chip, such as "ibm_marrakesh", "ibm_fez",
             "ibm_kingston" or "ibm_torino". None means DEFAULT_CHIP.
    seed:    makes the results repeatable, for tests.

    The bits come from a computer formula, so they are never truly random.
    """

    is_quantum = False

    def __init__(self, backend=None, seed=None):
        self.name = backend or DEFAULT_CHIP
        snapshot = "Fake" + self.name.removeprefix("ibm_").capitalize()
        if not hasattr(fake_provider, snapshot):
            raise QRNGError(f"Qiskit has no noise data for a chip called {self.name}")
        self.backend = getattr(fake_provider, snapshot)()
        self.noise = self._noise_model()
        self._seeds = np.random.default_rng(seed)

    def _noise_model(self):
        """Pulse errors and decay from Qiskit, plus separate misread rates for 0 and 1.

        Qiskit's own readout model uses one average rate for both, and with equal
        rates a qubit has no lean at all. So the two measured rates are added here.
        """
        noise = NoiseModel.from_backend(self.backend, readout_error=False)
        properties = self.backend.properties()
        for qubit in self.usable_qubits():
            p0_given_1 = properties.qubit_property(qubit, "prob_meas0_prep1")[0]
            p1_given_0 = properties.qubit_property(qubit, "prob_meas1_prep0")[0]
            noise.add_readout_error(ReadoutError([[1 - p1_given_0, p1_given_0],
                                                  [p0_given_1, 1 - p0_given_1]]), [qubit])
        return noise

    def usable_qubits(self):
        """Physical qubits that are not switched off or broken."""
        return _working_qubits(self.backend.target)

    def run(self, circuits, qubits, shots):
        """Run circuits on the given physical qubits; returns one bit array each."""
        return [self._run_one(circuit, list(qubits), shots) for circuit in circuits]

    def _run_one(self, circuit, qubits, shots):
        # Our qubits never interact, so simulating them in small groups gives exactly
        # the same statistics as all 150 at once, which would not fit in memory.
        angles = [0.0] * len(qubits)
        for item in circuit.data:
            if item.operation.name == "rx":
                angles[circuit.find_bit(item.qubits[0]).index] = item.operation.params[0]
        groups = []
        for start in range(0, len(qubits), QUBITS_PER_GROUP):
            part = slice(start, start + QUBITS_PER_GROUP)
            groups.append(transpile(rotation_circuit(angles[part]), backend=self.backend,
                                    initial_layout=qubits[part], optimization_level=1))
        simulator = AerSimulator(noise_model=self.noise, method="density_matrix",
                                 seed_simulator=int(self._seeds.integers(2 ** 31)))
        result = simulator.run(groups, shots=shots, memory=True).result()
        if not result.success:
            raise QRNGError(f"simulation failed: {result.status}")
        columns = []
        for i, group in enumerate(groups):
            values = np.array([int(text, 16) for text in result.data(i)["memory"]])
            columns.append(values[:, None] >> np.arange(group.num_clbits) & 1)
        return np.hstack(columns).astype(np.uint8)


# =============================================================================
# 3. Calibration and angle correction
# =============================================================================

def _working_qubits(target):
    """Qubits whose pulse and measurement both exist and are not marked as failed."""
    def works(gate, qubit):
        if (qubit,) not in target[gate]:
            return False
        properties = target[gate][(qubit,)]
        return properties is None or properties.error is None or properties.error < 1

    return [q for q in range(target.num_qubits) if works("sx", q) and works("measure", q)]


def rotation_circuit(angles):
    """Rotate qubit i by angles[i], then measure all. pi/2 is the standard pulse."""
    n = len(angles)
    circuit = QuantumCircuit(n, n)
    for i, angle in enumerate(angles):
        if angle != 0:
            circuit.rx(float(angle), i)
    circuit.barrier()
    circuit.measure(range(n), range(n))
    return circuit


def compensation_angle(p0_given_1, p1_given_0):
    """The rotation angle that makes a leaning qubit read 0 and 1 equally often.

    p0_given_1: how often the qubit reads 0 when it was set to 1 (decay + misreads)
    p1_given_0: how often it reads 1 when it was set to 0 (misreads)

    A qubit put in state 1 with probability p reads 1 with probability
        p * (1 - p0_given_1) + (1 - p) * p1_given_0
    Setting this to 1/2 gives p, and a rotation by angle gives p = sin^2(angle / 2).
    """
    p0_given_1 = np.asarray(p0_given_1, dtype=float)
    p1_given_0 = np.asarray(p1_given_0, dtype=float)
    p = (0.5 - p1_given_0) / (1 - p0_given_1 - p1_given_0)
    return 2 * np.arcsin(np.sqrt(p))


@dataclass
class Calibration:
    """Measured lean and corrected angle of every healthy qubit of one chip."""

    chip_name: str
    backend_kind: str       # which branch it was measured on
    created: str
    shots: int
    qubits: list            # physical qubit numbers that passed
    p0_given_1: list        # same order as qubits
    p1_given_0: list
    angles: list            # corrected rotation angles, in radians
    dropped: list           # qubits rejected as unhealthy

    @property
    def lean(self):
        """Expected excess of 0s per qubit with the standard pulse (0.02 = 52% zeros)."""
        return (np.array(self.p0_given_1) - np.array(self.p1_given_0)) / 2

    @property
    def age_hours(self):
        age = datetime.now(timezone.utc) - datetime.fromisoformat(self.created)
        return age.total_seconds() / 3600

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.__dict__, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))


@dataclass
class Batch:
    """Raw bits from one run: bits[shot, column], where column i is qubits[i].

    Saved batches are for simulations and plots. Keys can only be made from
    a fresh batch, inside QRNG.generate(), so saved bits can never become keys.
    """

    bits: np.ndarray
    qubits: list
    corrected: bool         # True: corrected angles, False: standard pulse
    chip_name: str
    is_quantum: bool
    created: str

    def pool(self):
        """These raw bits as a BitPool, ready to feed a simulation."""
        return BitPool(self.bits)

    def save(self, path):
        info = {k: v for k, v in self.__dict__.items() if k != "bits"}
        np.savez_compressed(path, bits=self.bits, info=json.dumps(info))

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            return cls(bits=f["bits"], **json.loads(str(f["info"])))


# =============================================================================
# 4. Health alarm
# =============================================================================

def share_of_zeros(bits):
    """Fraction of bits that are 0; 0.5 is perfectly fair."""
    return 1 - float(np.mean(bits))


def check_health(bits):
    """Check the share of 0s of the batch and of every qubit in it.

    Limits are the tolerances in section 1 plus four standard errors, so small
    batches do not raise false alarms. Returns a dict; "keep" lists the columns
    (qubits) that are still fine.
    """
    bits = _as_columns(bits)
    shots, n = bits.shape
    zeros = 1 - bits.mean(axis=0)
    drifted = np.abs(zeros - 0.5) > QUBIT_TOLERANCE + 4 * 0.5 / math.sqrt(shots)
    keep = np.flatnonzero(~drifted)

    problem = None
    overall = share_of_zeros(bits[:, keep]) if len(keep) else share_of_zeros(bits)
    if drifted.mean() > MAX_DRIFTED_SHARE:
        problem = f"{drifted.sum()} of {n} qubits drifted away from 50% zeros"
    elif abs(overall - 0.5) > BATCH_TOLERANCE + 4 * 0.5 / math.sqrt(shots * len(keep)):
        problem = f"the batch has {overall:.2%} zeros"
    return {"ok": problem is None, "problem": problem, "share_of_zeros": overall,
            "keep": keep.tolist(), "drifted": np.flatnonzero(drifted).tolist()}


def _as_columns(bits):
    """Treat a plain bit string as the output of a single qubit."""
    bits = np.asarray(bits, dtype=np.uint8)
    return bits.reshape(-1, 1) if bits.ndim == 1 else bits


# =============================================================================
# 5. NIST SP 800-22 tests
# =============================================================================
# Each test takes a 1-D bit array and returns its p-value(s): the chance that a
# perfect random source would look at least this uneven. These are the nine tests
# that suit our batch sizes. The other six (both template tests, universal, linear
# complexity, both random excursions tests) are meant for about a million bits.

def frequency_test(bits):
    """Are there about as many 1s as 0s?"""
    n = len(bits)
    return float(erfc(abs(2 * int(np.sum(bits)) - n) / math.sqrt(2 * n)))


def block_frequency_test(bits, block=None):
    """Are 1s and 0s balanced inside every block, not only overall?"""
    n = len(bits)
    block = block or max(20, math.ceil(n / 99))     # NIST: under 100 blocks, each 20+ bits
    count = n // block
    share = np.reshape(bits[:count * block], (count, block)).mean(axis=1)
    return float(gammaincc(count / 2, 4 * block * np.sum((share - 0.5) ** 2) / 2))


def runs_test(bits):
    """Do the bits switch between 0 and 1 as often as they should?"""
    n = len(bits)
    ones = np.mean(bits)
    if abs(ones - 0.5) >= 2 / math.sqrt(n):
        return 0.0                                  # NIST: too biased for this test to apply
    runs = 1 + np.count_nonzero(np.diff(bits.astype(np.int8)))
    spread = 2 * math.sqrt(2 * n) * ones * (1 - ones)
    return float(erfc(abs(runs - 2 * n * ones * (1 - ones)) / spread))


def longest_run_test(bits):
    """Is the longest streak of 1s in each block of normal length?"""
    n = len(bits)
    if n < 6272:
        block, low, probs = 8, 1, [0.2148, 0.3672, 0.2305, 0.1875]
    elif n < 750_000:
        block, low, probs = 128, 4, [0.1174, 0.2430, 0.2493, 0.1752, 0.1027, 0.1124]
    else:
        block, low, probs = 10_000, 10, [0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727]
    count = n // block
    blocks = np.reshape(bits[:count * block], (count, block))
    streak = np.zeros(count, dtype=int)
    longest = np.zeros(count, dtype=int)
    for column in blocks.T:                         # all blocks advance together
        streak = (streak + 1) * column
        longest = np.maximum(longest, streak)
    groups = np.clip(longest - low, 0, len(probs) - 1)
    observed = np.bincount(groups, minlength=len(probs))
    expected = count * np.array(probs)
    chi2 = np.sum((observed - expected) ** 2 / expected)
    return float(gammaincc((len(probs) - 1) / 2, chi2 / 2))


def matrix_rank_test(bits):
    """Do 32x32 blocks of bits show linear dependence between their rows?"""
    count = len(bits) // 1024
    rows = np.packbits(np.reshape(bits[:count * 1024], (count, 32, 32)), axis=2)
    rows = rows.view(">u4")[:, :, 0].astype(np.uint32)
    rank = np.zeros(count, dtype=int)
    everything = np.arange(count)
    for shift in range(31, -1, -1):                 # Gaussian elimination on all blocks at once
        has_bit = (rows >> np.uint32(shift)) & np.uint32(1)
        usable = has_bit.astype(bool) & (np.arange(32) >= rank[:, None])
        found = usable.any(axis=1)
        which, pivot, top = everything[found], usable.argmax(axis=1)[found], rank[found]
        pivot_rows = rows[which, pivot]
        rows[which, pivot] = rows[which, top]
        rows[which, top] = pivot_rows
        below = ((rows[which] >> np.uint32(shift)) & np.uint32(1)).astype(bool)
        below &= np.arange(32) > top[:, None]
        rows[which] ^= below * pivot_rows[:, None]
        rank[found] += 1
    full, minus_one = np.sum(rank == 32), np.sum(rank == 31)
    observed = np.array([full, minus_one, count - full - minus_one])
    expected = count * np.array([0.28878810, 0.57757619, 0.13363571])
    return float(np.exp(-np.sum((observed - expected) ** 2 / expected) / 2))


def spectral_test(bits):
    """Does a Fourier transform reveal repeating patterns?"""
    n = len(bits)
    peaks = np.abs(np.fft.rfft(2.0 * bits - 1))[:n // 2]
    below = np.count_nonzero(peaks < math.sqrt(n * math.log(1 / 0.05)))
    d = (below - 0.95 * n / 2) / math.sqrt(n * 0.95 * 0.05 / 4)
    return float(erfc(abs(d) / math.sqrt(2)))


def _pattern_counts(bits, length):
    """How often each `length`-bit pattern occurs, wrapping around the end."""
    codes = np.zeros(len(bits), dtype=np.int64)
    for i in range(length):
        codes = codes * 2 + np.roll(bits, -i)
    return np.bincount(codes, minlength=2 ** length)


def serial_test(bits, length=None):
    """Do all patterns of a given length appear equally often? Returns two p-values."""
    n = len(bits)
    length = length or min(16, int(math.log2(n)) - 3)

    def psi2(m):
        if m <= 0:
            return 0.0
        return 2 ** m / n * float(np.sum(_pattern_counts(bits, m).astype(float) ** 2)) - n

    a, b, c = psi2(length), psi2(length - 1), psi2(length - 2)
    return (float(gammaincc(2 ** (length - 2), (a - b) / 2)),
            float(gammaincc(2 ** (length - 3), (a - 2 * b + c) / 2)))


def approximate_entropy_test(bits, length=None):
    """Does knowing the last few bits help to predict the next one?"""
    n = len(bits)
    length = length or max(1, min(10, int(math.log2(n)) - 6))

    def phi(m):
        share = _pattern_counts(bits, m) / n
        share = share[share > 0]
        return float(np.sum(share * np.log(share)))

    chi2 = 2 * n * (math.log(2) - (phi(length) - phi(length + 1)))
    return float(gammaincc(2 ** (length - 1), chi2 / 2))


def cumulative_sums_test(bits):
    """Does the running total of +1/-1 wander too far? Returns (forward, backward)."""
    n = len(bits)
    steps = 2 * np.asarray(bits, dtype=np.int64) - 1

    def p_value(walk):
        z = int(np.max(np.abs(np.cumsum(walk))))
        root = math.sqrt(n)
        k = np.arange(int((-n / z + 1) / 4), int((n / z - 1) / 4) + 1)
        first = np.sum(norm.cdf((4 * k + 1) * z / root) - norm.cdf((4 * k - 1) * z / root))
        k = np.arange(int((-n / z - 3) / 4), int((n / z - 1) / 4) + 1)
        second = np.sum(norm.cdf((4 * k + 3) * z / root) - norm.cdf((4 * k + 1) * z / root))
        return float(1 - first + second)

    return p_value(steps), p_value(steps[::-1])


# name: (test, fewest bits it needs)
NIST_TESTS = {
    "frequency": (frequency_test, 100),
    "block_frequency": (block_frequency_test, 100),
    "runs": (runs_test, 100),
    "longest_run": (longest_run_test, 128),
    "matrix_rank": (matrix_rank_test, 38_912),
    "spectral": (spectral_test, 1000),
    "serial": (serial_test, 1000),
    "approximate_entropy": (approximate_entropy_test, 1000),
    "cumulative_sums": (cumulative_sums_test, 100),
}


def run_nist_tests(bits):
    """Run every NIST test that the number of bits allows.

    Works on bits from any source: qubits, the Zener dongle or a computer.
    Returns {"passed", "p_values", "failed", "skipped"}.
    """
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    p_values, skipped = {}, []
    for name, (test, fewest) in NIST_TESTS.items():
        if len(bits) < fewest:
            skipped.append(name)
            continue
        result = test(bits)
        if isinstance(result, tuple):
            p_values[name + "_1"], p_values[name + "_2"] = result
        else:
            p_values[name] = result
    failed = [name for name, p in p_values.items() if p < NIST_ALPHA]
    return {"passed": bool(p_values) and not failed,
            "p_values": p_values, "failed": failed, "skipped": skipped}


# =============================================================================
# 6. Extraction: von Neumann, min-entropy, Toeplitz hashing
# =============================================================================

def von_neumann(bits):
    """Classic debiasing, kept for comparison: throws away 75% of the bits or more.

    Takes pairs from the same qubit: 01 -> 0, 10 -> 1, 00 and 11 are discarded.
    """
    bits = _as_columns(bits)
    pairs = len(bits) // 2
    first, second = bits[0:2 * pairs:2], bits[1:2 * pairs:2]
    return first[first != second]


def min_entropy(bits):
    """Truly unpredictable bits contained in a batch (a cautious estimate).

    NIST SP 800-90B "most common value" estimate for each qubit, then summed. It
    assumes that shots and qubits do not influence each other.
    """
    bits = _as_columns(bits)
    shots = len(bits)
    if shots < 2:
        return 0.0
    ones = bits.mean(axis=0)
    likeliest = np.maximum(ones, 1 - ones)
    upper = likeliest + 2.576 * np.sqrt(likeliest * (1 - likeliest) / (shots - 1))
    return float(np.sum(-shots * np.log2(np.minimum(upper, 1))))


def extractable_length(bits):
    """How many near-perfect bits Toeplitz hashing may output (leftover hash lemma)."""
    return max(0, math.floor(min_entropy(bits) - 2 * SECURITY_BITS))


def toeplitz_extract(bits, length=None, seed=None):
    """Toeplitz hashing: compress the bits so that no leftover bias remains.

    length: number of output bits; by default the most that is safe.
    seed:   the random bits that define the Toeplitz matrix, len(bits) + length - 1
            of them. By default fresh ones from the operating system. The seed only
            picks the matrix and may even be public: the randomness of the output
            comes from `bits`.
    """
    if length is None:
        length = extractable_length(bits)
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    if not 0 <= length <= len(bits):
        raise ValueError("length must be between 0 and the number of input bits")
    if length == 0:
        return np.zeros(0, dtype=np.uint8)
    needed = len(bits) + length - 1
    if seed is None:
        seed = bytes_to_bits(secrets.token_bytes(needed // 8 + 1))[:needed]
    if len(seed) != needed:
        raise ValueError(f"the seed must have {needed} bits")
    # Multiplying by a Toeplitz matrix is a convolution, so an FFT does it quickly.
    product = fftconvolve(np.asarray(seed, dtype=float), bits.astype(float), mode="valid")
    return (np.rint(product).astype(np.int64) % 2).astype(np.uint8)


# =============================================================================
# 7. BitPool: turning bits into numbers
# =============================================================================

def bits_to_bytes(bits):
    """Pack bits into bytes, first bit first. The count must be a multiple of 8."""
    if len(bits) % 8:
        raise ValueError("the number of bits must be a multiple of 8")
    return np.packbits(bits).tobytes()


def bytes_to_bits(data):
    """The reverse of bits_to_bytes."""
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def bits_to_int(bits):
    """Read bits as one whole number, first bit most significant."""
    return int("".join(map(str, np.asarray(bits).tolist())) or "0", 2)


def bits_to_floats(bits, precision=32):
    """Turn every `precision` bits into one number strictly between 0 and 1.

    0 and 1 themselves never occur, so log(u) is always safe.
    """
    if not 1 <= precision <= 52:
        raise ValueError("precision must be between 1 and 52")
    count = len(bits) // precision
    groups = np.reshape(bits[:count * precision], (count, precision))
    return groups @ 0.5 ** np.arange(1, precision + 1) + 0.5 ** (precision + 1)


def computer_bits(n, share_of_zeros=0.5, seed=None):
    """Ordinary computer-generated bits, for comparisons only. Never use them for keys."""
    generator = np.random.default_rng(seed)
    return (generator.random(n) >= share_of_zeros).astype(np.uint8)


class BitPool:
    """A supply of bits that hands out each bit once.

    BitPool(bits) wraps any bits (raw qubit, Zener or computer bits), so an
    application can be run on different sources just by swapping the pool.

    With `path` the pool lives in that file. Several programs can share the file:
    bits are removed from it before they are handed out, so none is used twice.
    """

    def __init__(self, bits=None, path=None):
        self.path = path
        self._batches = []                          # [unused bits, quality report] pairs
        self._mutex = threading.RLock()
        if bits is not None:
            self.add(bits)

    # ---- filling and emptying ----

    def add(self, bits, report=None):
        """Put new bits into the pool, optionally with their quality report."""
        with self._exclusive():
            self._batches.append([np.array(bits, dtype=np.uint8).ravel(), report or {}])

    def __len__(self):
        """Number of unused bits left."""
        with self._exclusive():
            return sum(len(bits) for bits, _ in self._batches)

    def reports(self):
        """Quality reports of the batches that still have unused bits."""
        with self._exclusive():
            return [report for _, report in self._batches]

    def take(self, n):
        """Remove and return n bits."""
        with self._exclusive():
            available = sum(len(bits) for bits, _ in self._batches)
            if n > available:
                raise OutOfBits(f"{n} bits needed but only {available} left")
            parts, missing = [], n
            while missing > 0:
                bits = self._batches[0][0]
                parts.append(bits[:missing])
                self._batches[0][0] = bits[missing:]
                missing -= len(parts[-1])
                if len(self._batches[0][0]) == 0:
                    self._batches.pop(0)
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint8)

    def take_with_report(self, n):
        """Remove n bits that all come from one batch; returns (bits, its report)."""
        with self._exclusive():
            for i, (bits, report) in enumerate(self._batches):
                if len(bits) >= n:
                    self._batches[i][0] = bits[n:]
                    self._batches = [b for b in self._batches if len(b[0])]
                    break
            else:
                raise OutOfBits(f"no batch in the pool has {n} unused bits left")
        return bits[:n], report

    # ---- numbers for applications ----

    def bytes(self, n):
        """n random bytes."""
        return bits_to_bytes(self.take(8 * n))

    def random(self, size=None, precision=32):
        """A random number between 0 and 1, or an array of `size` of them."""
        values = bits_to_floats(self.take(precision * (1 if size is None else size)), precision)
        return float(values[0]) if size is None else values

    def randbelow(self, n):
        """A fair whole number from 0 to n - 1."""
        if n < 1:
            raise ValueError("n must be at least 1")
        length = (n - 1).bit_length()
        while True:                                 # redraw instead of wrapping, which is unfair
            value = bits_to_int(self.take(length))
            if value < n:
                return value

    def choice(self, options):
        """One random item of a list."""
        return options[self.randbelow(len(options))]

    def shuffle(self, items):
        """Shuffle a list in place."""
        for i in range(len(items) - 1, 0, -1):
            j = self.randbelow(i + 1)
            items[i], items[j] = items[j], items[i]

    # ---- file handling ----

    @contextmanager
    def _exclusive(self):
        """Let one thread, and one program, use the pool at a time."""
        with self._mutex:
            if self.path is None:
                yield
                return
            lock = f"{self.path}.lock"
            deadline = time.monotonic() + 10
            while True:
                try:
                    os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
                    break
                except (FileExistsError, PermissionError):
                    if time.monotonic() > deadline:
                        raise QRNGError(f"{self.path} is in use. If no other program is "
                                        f"running, delete {lock}") from None
                    time.sleep(0.01)
            try:
                self._read_file()
                before = [len(bits) for bits, _ in self._batches]
                yield
                if [len(bits) for bits, _ in self._batches] != before:
                    self._write_file()
            finally:
                os.remove(lock)

    def _read_file(self):
        self._batches = []
        if os.path.exists(self.path):
            with np.load(self.path) as f:
                for i, item in enumerate(json.loads(str(f["info"]))):
                    bits = np.unpackbits(f[f"bits{i}"])[:item["length"]]
                    self._batches.append([bits, item["report"]])

    def _write_file(self):
        info = [{"length": len(bits), "report": report} for bits, report in self._batches]
        packed = {f"bits{i}": np.packbits(bits) for i, (bits, _) in enumerate(self._batches)}
        temporary = f"{self.path}.tmp"
        # 0o600: only the owner may read the file, because it holds future keys
        with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f:
            np.savez(f, info=json.dumps(info), **packed)
        os.replace(temporary, self.path)


# =============================================================================
# 8. QRNG: the full pipeline and the key outputs
# =============================================================================

@dataclass
class IssuedKey:
    """A finished key. Printing it shows the report but hides the secret value."""

    kind: str
    value: object = field(repr=False)
    report: dict


class QRNG:
    """The whole pipeline on one chip.

    chip:        a name such as "ibm_marrakesh", a Chip, or None for the default
    pool_file:   keep the finished bits in this file, so that several programs can
                 issue keys from one run on the chip
    calibration: a Calibration, or the path of a saved one

    The chip is contacted only when it is needed, so a program that just issues
    keys from a pool file never connects to it.
    """

    def __init__(self, chip=None, pool_file=None, calibration=None):
        if isinstance(calibration, (str, os.PathLike)):
            calibration = Calibration.load(calibration)
        self.calibration = calibration
        self.pool = BitPool(path=pool_file)
        self.alarm = None                           # reason why key output is stopped
        self._chip = chip
        if any(report.get("backend_kind") != BACKEND_KIND for report in self.pool.reports()):
            raise QRNGError(f"{pool_file} was filled on the other branch. Simulated and "
                            "real bits must not be mixed: use another file.")

    @property
    def chip(self):
        if not isinstance(self._chip, Chip):
            name = self._chip
            if name is None and self.calibration is not None:
                name = self.calibration.chip_name
            self._chip = Chip(name)
        return self._chip

    # ---- step 1 ----

    def calibrate(self, shots=4096):
        """Measure every qubit's lean and work out its corrected angle.

        Each qubit is prepared as 0 and as 1. Preparing only 1s would miss 0s that
        are misread as 1s, and on many chips the "correction" would then add bias.
        """
        qubits = self.chip.usable_qubits()
        n = len(qubits)
        circuits = [rotation_circuit([0] * n), rotation_circuit([math.pi] * n)]
        as_zero, as_one = self.chip.run(circuits, qubits, shots)
        p1_given_0 = as_zero.mean(axis=0)
        p0_given_1 = 1 - as_one.mean(axis=0)

        good = (p1_given_0 <= MAX_READ_ERROR) & (p0_given_1 <= MAX_READ_ERROR)
        if not good.any():
            raise QualityError(f"no healthy qubits on {self.chip.name}")
        self.calibration = Calibration(
            chip_name=self.chip.name, backend_kind=BACKEND_KIND, created=_now(), shots=shots,
            qubits=[q for q, ok in zip(qubits, good) if ok],
            p0_given_1=p0_given_1[good].tolist(), p1_given_0=p1_given_0[good].tolist(),
            angles=compensation_angle(p0_given_1[good], p1_given_0[good]).tolist(),
            dropped=[q for q, ok in zip(qubits, good) if not ok])
        return self.calibration

    # ---- step 2 ----

    def measure(self, shots=4096, corrected=True):
        """Raw bits only, for simulations and plots. corrected=False: standard pulse."""
        return self._measure([corrected], shots)[0]

    def _measure(self, corrected_flags, shots):
        calibration = self._fresh_calibration()
        standard = [math.pi / 2] * len(calibration.qubits)
        circuits = [rotation_circuit(calibration.angles if corrected else standard)
                    for corrected in corrected_flags]
        results = self.chip.run(circuits, calibration.qubits, shots)
        return [Batch(bits, calibration.qubits, corrected, self.chip.name,
                      self.chip.is_quantum, _now())
                for bits, corrected in zip(results, corrected_flags)]

    def _fresh_calibration(self):
        if self.calibration is None:
            raise QRNGError("call calibrate() first")
        if self.calibration.backend_kind != BACKEND_KIND:
            raise QRNGError("the calibration was made on the other branch: call calibrate()")
        if self.calibration.chip_name != self.chip.name:
            raise QRNGError(f"the calibration belongs to {self.calibration.chip_name}, "
                            f"not {self.chip.name}: call calibrate()")
        if self.calibration.age_hours > MAX_CALIBRATION_HOURS:
            raise QRNGError("the calibration is too old: call calibrate()")
        return self.calibration

    # ---- steps 2 to 5 ----

    def generate(self, shots=4096, strict=True):
        """Generate, monitor, test and extract one batch, then add it to the pool.

        Raises HealthAlarm if the share of 0s drifted (this stops all key output) or
        QualityError if a test fails (only this batch is discarded). Returns the
        batch's quality report.

        strict=True:  the raw bits must pass the NIST tests as well.
        strict=False: only the extracted bits must pass; the raw result is reported.
        """
        batch = self.measure(shots)
        health = check_health(batch.bits)
        bits = batch.bits[:, health["keep"]]
        report = {
            "batch_id": secrets.token_hex(4),
            "created": batch.created,
            "backend": batch.chip_name,
            "backend_kind": BACKEND_KIND,
            "is_quantum": batch.is_quantum,
            "calibrated": self.calibration.created,
            "shots": shots,
            "qubits_used": len(health["keep"]),
            "qubits_drifted": [batch.qubits[i] for i in health["drifted"]],
            "share_of_zeros": health["share_of_zeros"],
            "raw_bits": int(bits.size),
        }
        if not health["ok"]:
            self.alarm = health["problem"]
            raise HealthAlarm(f"Health alarm: {self.alarm}. Key output is stopped; "
                              "recalibrate and generate again.", report)

        report["nist_raw"] = run_nist_tests(bits)
        if strict and not report["nist_raw"]["passed"]:
            failed = ", ".join(report["nist_raw"]["failed"]) or "too few bits"
            raise QualityError(f"Batch discarded: raw bits failed NIST ({failed})", report)

        output = toeplitz_extract(bits)
        report["min_entropy_per_bit"] = min_entropy(bits) / bits.size
        report["key_bits"] = len(output)
        report["nist_extracted"] = run_nist_tests(output)
        if not report["nist_extracted"]["passed"]:
            failed = ", ".join(report["nist_extracted"]["failed"]) or "too few bits"
            raise QualityError(f"Batch discarded: extracted bits failed NIST ({failed})", report)

        self.pool.add(output, report)
        self.alarm = None
        return report

    # ---- step 6 ----

    def aes_key(self, bits=256):
        """An AES key as bytes; bits is 128 or 256."""
        if bits not in (128, 256):
            raise ValueError("bits must be 128 or 256")
        return self._issue(f"AES-{bits} key", bits, bits_to_bytes)

    def otp(self, digits=6):
        """A one-time password such as "042917"."""
        return self._issue_text("OTP", string.digits, digits)

    def otp_seed(self, length=20):
        """A secret for authenticator apps, in base32. length is in bytes."""
        return self._issue("OTP seed", 8 * length, lambda bits: base64.b32encode(
            bits_to_bytes(bits)).decode().rstrip("="))

    def api_key(self, length=32, prefix="qk_"):
        """An API key: prefix + `length` random letters and digits."""
        return self._issue_text("API key", string.ascii_letters + string.digits, length, prefix)

    def random_bytes(self, n):
        """n checked random bytes, for example a nonce for AES-GCM."""
        return self._issue("bytes", 8 * n, bits_to_bytes).value

    def _issue(self, kind, n_bits, convert):
        if self.alarm:
            raise HealthAlarm(f"Key output is stopped: {self.alarm}")
        bits, report = self.pool.take_with_report(n_bits)
        return IssuedKey(kind, convert(bits), report)

    def _issue_text(self, kind, alphabet, length, prefix=""):
        # 64 spare bits make the unfairness of the division smaller than 2^-64.
        n_bits = math.ceil(length * math.log2(len(alphabet))) + 64

        def convert(bits):
            number, text = bits_to_int(bits), ""
            for _ in range(length):
                number, index = divmod(number, len(alphabet))
                text += alphabet[index]
            return prefix + text

        return self._issue(kind, n_bits, convert)

    # ---- comparison for the report and the dashboard ----

    def compare(self, shots=4096):
        """Standard against corrected pulse, each with von Neumann and with Toeplitz.

        Returns one dict per pulse. The bits are only counted, never used for keys.
        """
        rows = []
        for batch in self._measure([False, True], shots):
            rows.append({
                "pulse": "corrected" if batch.corrected else "standard",
                "raw_bits": int(batch.bits.size),
                "share_of_zeros": share_of_zeros(batch.bits),
                "mean_qubit_lean": float(np.mean(np.abs(0.5 - batch.bits.mean(axis=0)))),
                "nist_passed": run_nist_tests(batch.bits)["passed"],
                "von_neumann_bits": len(von_neumann(batch.bits)),
                "toeplitz_bits": extractable_length(batch.bits),
            })
        return rows


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main():
    """Run the whole pipeline once and show the result."""
    q = QRNG()
    print(f"Chip: {q.chip.name}  (truly quantum: {q.chip.is_quantum})")
    calibration = q.calibrate()
    print(f"Calibrated {len(calibration.qubits)} qubits, dropped {len(calibration.dropped)}. "
          f"Average lean {np.mean(np.abs(calibration.lean)):.2%}")
    report = q.generate()
    print(json.dumps(report, indent=2))
    for key in (q.aes_key(128), q.aes_key(256), q.otp(), q.otp_seed(), q.api_key()):
        value = key.value.hex() if isinstance(key.value, bytes) else key.value
        print(f"{key.kind:12} {value}")
    if not q.chip.is_quantum:
        print("These are SIMULATED values for development. Do not use them as real keys.")


if __name__ == "__main__":
    main()
