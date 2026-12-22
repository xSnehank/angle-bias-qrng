# Angle Bias Compensation for Quantum RNGs

A quantum random number generator that measures each qubit's lean towards 0 or 1 and
corrects it with a slightly different pulse *before* measurement. It checks every batch and
refuses to issue keys when quality drops.

Everything is in one module, **`qrng.py`**. Every application imports it.

| Branch | Runs on | Use it for |
|---|---|---|
| `main` | real IBM quantum chips | final keys and results |
| `simulator` | Qiskit's simulator with the measured noise of a real IBM chip | building and testing |

The functions are the same on both branches, so an application written on `simulator` runs on
`main` unchanged. The only file that differs is `qrng.py`, and in it only section 2.

## Setup

Needs Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Start on the simulator. It needs no account:

```bash
git switch simulator
python qrng.py
```

For `main`, create a free account at <https://quantum.cloud.ibm.com>, copy your API key, and
run this **once** in Python. It saves the key in your home folder. Never put the key in this
repository.

```python
from qiskit_ibm_runtime import QiskitRuntimeService
QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token="YOUR_API_KEY",
                                  set_as_default=True, overwrite=True)
```

The free plan has about 10 minutes of chip time per 28 days, so test on `simulator` first.

## Using the module

```python
from qrng import QRNG

q = QRNG("ibm_marrakesh")      # leave the name out for the default chip
q.calibrate()                  # 1. measure each qubit's lean
q.generate(shots=4096)         # 2-5. generate, monitor, test, extract

key = q.aes_key(256)           # 6. output
key.value                      # the key
key.report                     # its quality report, as a dict
```

One run of 4096 shots gives roughly 500,000 finished bits, enough for about 2,000 AES-256 keys.
To avoid running the chip for every key, keep the finished bits in a pool file:

```python
QRNG(pool_file="pool.npz")     # calibrate() and generate() once, then any program
                               # can open the same file and issue keys from it
```

### What each application needs

| Application | Functions |
|---|---|
| API keys and OTPs | `q.api_key()`, `q.otp()`, `q.otp_seed()` |
| File locker | `q.aes_key(256)`, `q.random_bytes(12)` for the nonce |
| Monte Carlo shielding | `pool.random(size)` gives numbers between 0 and 1, never exactly 0 |
| Chess engine | `pool.randbelow(n)`, `pool.choice(moves)`, `pool.shuffle(items)` |
| Zener dongle | `run_nist_tests(bits)`, `check_health(bits)`, `min_entropy(bits)`, `toeplitz_extract(bits)` |
| Dashboard | `q.compare()`, `q.generate()`, `q.alarm`, `len(q.pool)`, `q.calibration.lean` |

Experiments that compare sources only need to swap the pool:

```python
from qrng import BitPool, computer_bits

biased    = q.measure(4096, corrected=False).pool()    # standard pulse
corrected = q.measure(4096).pool()                     # corrected pulse, before extraction
finished  = q.pool                                     # after generate()
ordinary  = BitPool(computer_bits(1_000_000))          # normal computer generator
```

### Errors to handle

| Error | Meaning | What to do |
|---|---|---|
| `HealthAlarm` | the share of 0s drifted; all key output is stopped | `calibrate()`, then `generate()` |
| `QualityError` | a batch failed the NIST tests and was discarded | `generate()` again |
| `OutOfBits` | the pool is empty | `generate()` |

All three have `QRNGError` as their base class.

## Working as a team

1. Build your application on `simulator`, in its own folder, for example
   `applications/file_locker/`. Do not edit `qrng.py` for it.
2. When it works, copy just that folder to `main`:

   ```bash
   git switch main
   git checkout simulator -- applications/file_locker
   git commit -m "Add file locker"
   ```

3. Make changes to the shared parts of `qrng.py` on `main`, then bring them over with
   `git switch simulator` and `git merge main`.

**Never merge `simulator` into `main`.** That would quietly replace the real chip with the
simulator. The tests check for this mistake; run them before pushing with `python -m pytest`.

## Good to know

- **Calibration prepares both 0 and 1.** Preparing only 1 finds the decay but misses 0s that
  are misread as 1s. On many IBM chips that "correction" adds more bias than it removes.
- **Simulated keys are not secret.** Their report says `"is_quantum": false`, and `main` refuses
  a pool file that was filled on `simulator`.
- **If raw batches keep failing NIST on a real chip**, the pulses themselves are probably
  slightly off, which calibration cannot see. `generate(strict=False)` then requires only the
  extracted bits to pass, and still reports the raw result.
- **NIST tests:** nine of the fifteen SP 800-22 tests are included. The other six are meant for
  sequences of about a million bits.
- **Entropy estimate:** it assumes that qubits do not influence each other.
