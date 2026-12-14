"""
Synthesise two-sensor acoustic windows for different pipe materials.

WHAT THIS IS FOR. These are test vectors for a runtime. They exercise Ferrite
with inputs that have realistic spectra, amplitudes and inter-channel structure
instead of Gaussian noise, so that host-vs-device agreement, latency
invariance and numerical stability are measured on something signal-shaped.

WHAT THIS IS NOT. It is not a substitute for recorded leak data, and a model
trained on it should not be expected to work on real pipes. The project this
architecture comes from established that the hard way: a detector trained on
EPANET-derived synthetic acoustics scored AUROC 1.000 in-domain and 0.501 --
chance -- on real Mendeley accelerometer recordings, with a 99.7% false-alarm
rate. Retraining on simulations flow-matched to the real pipes still gave
0.5151. Generating prettier synthetic data does not fix that; recording real
data does.

THE PHYSICS, and where it is thin.

Leak noise in a water main is broadband turbulent jet noise. What reaches a
sensor some distance away is that source, filtered by how the pipe carries
sound. Two material properties dominate:

  * Wave speed, from the Korteweg relation
        c = c0 / sqrt(1 + K*D / (E*e))
    with c0 = 1481 m/s in water, K = 2.15 GPa the bulk modulus of water, D the
    bore, e the wall thickness and E the material's Young's modulus. A steel
    main carries ~1360 m/s; HDPE carries ~220 m/s. This sets the time
    difference of arrival between two sensors, which is the cue a
    cross-correlation leak locator uses.

  * Attenuation, which rises with frequency and is far higher in plastics.
    Modelled here as exp(-alpha * f * d), alpha per material. This is why a
    leak on a cast-iron main is audible for hundreds of metres and one on a
    PE main is not, and why plastic-pipe leak spectra are low-frequency
    dominated.

Both are real effects with the right ordering and roughly the right
magnitudes. What this model does NOT capture: dispersion (wave speed varies
with frequency), the pipe's structural modes, soil loading, joints and
fittings, service connections, the distinction between fluid-borne and
structure-borne paths, and the actual spectral shape of a real orifice jet.
Those omissions are most of why synthetic acoustics do not transfer.

usage:
    python pipe_noise.py --out build/bank --n-per-class 400
    python pipe_noise.py --emit-header firmware/main/test_bank.h --bank-size 12
"""

import argparse
import json
import pathlib

import numpy as np

FS = 8000.0          # sample rate, Hz
C_WATER = 1481.0     # speed of sound in water, m/s
K_WATER = 2.15e9     # bulk modulus of water, Pa

#: Young's modulus (Pa) and a relative high-frequency attenuation coefficient
#: per material. The attenuation numbers are not measured constants -- they are
#: chosen to reproduce the well-established ordering (plastics attenuate far
#: more than metals, and attenuation rises with frequency) at magnitudes that
#: put the resulting spectra in a plausible range. Treat them as a plausible
#: shape, not as a calibration.
MATERIALS = {
    "steel":         {"E": 200e9, "alpha": 2.0e-6, "label": "Steel"},
    "ductile_iron":  {"E": 170e9, "alpha": 2.6e-6, "label": "Ductile iron"},
    "cast_iron":     {"E": 100e9, "alpha": 4.0e-6, "label": "Cast iron"},
    "asbestos_cem":  {"E":  24e9, "alpha": 1.1e-5, "label": "Asbestos cement"},
    "pvc":           {"E":   3e9, "alpha": 3.5e-5, "label": "PVC"},
    "hdpe":          {"E": 0.8e9, "alpha": 7.0e-5, "label": "HDPE / PE"},
}


def wave_speed(E, bore=0.100, wall=0.006):
    """Korteweg wave speed for a thin-walled liquid-filled pipe, m/s."""
    return C_WATER / np.sqrt(1.0 + (K_WATER * bore) / (E * wall))


def _rfft_freqs(n):
    return np.fft.rfftfreq(n, d=1.0 / FS)


def _shape_noise(rng, n, freqs, response):
    """White noise in, `response`-shaped noise out, unit RMS."""
    spec = np.fft.rfft(rng.standard_normal(n))
    out = np.fft.irfft(spec * response, n=n)
    rms = np.sqrt(np.mean(out ** 2))
    return out / rms if rms > 0 else out


def leak_source_response(freqs, f_peak):
    """Turbulent-jet-like source: flat to f_peak, then rolling off.

    Real orifice-jet spectra are broadband with a peak set by the jet velocity
    and orifice size; -6 dB/octave above the peak is a common first-order fit.
    """
    r = np.ones_like(freqs)
    above = freqs > f_peak
    r[above] = (f_peak / np.maximum(freqs[above], 1e-9))
    return r


def ambient_response(freqs):
    """Background: pipe flow plus traffic/ground noise, roughly pink."""
    return 1.0 / np.sqrt(np.maximum(freqs, 1.0))


#: Sensor spacing, metres. Kept small deliberately. The delay is applied as a
#: phase ramp on the spectrum, which is a CIRCULAR shift: if the inter-sensor
#: delay exceeds the window it wraps around and stops being a delay at all. At
#: 8 kHz a 512-sample window is 64 ms, and HDPE carries sound at 219 m/s, so a
#: 60 m span would put the delay at 274 ms -- four windows deep. 10 m keeps the
#: worst case (HDPE, leak at one end) near 32 ms, inside the window.
#:
#: This is also what real practice does: plastic mains need closely spaced
#: sensors precisely because they attenuate so heavily.
DEFAULT_SENSOR_SPAN = 10.0


def synthesise(rng, material, leak, n=512, sensor_span=DEFAULT_SENSOR_SPAN):
    """One two-channel window.

    The leak sits somewhere between two sensors `sensor_span` metres apart.
    Each channel sees the source attenuated by its own propagation distance
    and delayed by distance / wave speed. `leak=False` gives ambient only.

    Returns (x, meta) with x of shape (2, n), float32, and meta carrying the
    ground truth a trained model would be asked to recover.
    """
    m = MATERIALS[material]
    c = wave_speed(m["E"])
    freqs = _rfft_freqs(n)

    # Where the leak is, as a fraction of the span between the two sensors.
    pos = rng.uniform(0.15, 0.85)
    d1 = pos * sensor_span
    d2 = (1.0 - pos) * sensor_span

    # Severity as an orifice flow rate; louder leaks also peak higher.
    severity = float(rng.uniform(0.2, 3.0)) if leak else 0.0
    f_peak = 200.0 + 260.0 * severity

    amb_r = ambient_response(freqs)
    ch = []

    if leak:
        src_r = leak_source_response(freqs, f_peak)
        # One source realisation, seen twice with different paths.
        src_spec = np.fft.rfft(rng.standard_normal(n)) * src_r
        for d in (d1, d2):
            atten = np.exp(-m["alpha"] * freqs * d)
            phase = np.exp(-2j * np.pi * freqs * (d / c))
            sig = np.fft.irfft(src_spec * atten * phase, n=n)
            rms = np.sqrt(np.mean(sig ** 2))
            sig = sig / rms if rms > 0 else sig
            # Leak level grows with severity; ambient is the fixed reference.
            ch.append(0.55 * severity * sig
                      + _shape_noise(rng, n, freqs, amb_r))
    else:
        for _ in range(2):
            ch.append(_shape_noise(rng, n, freqs, amb_r))

    x = np.stack(ch).astype(np.float32)
    # Joint normalisation -- one scale for both channels. Normalising each
    # channel independently destroys the amplitude ratio between sensors,
    # which is half of what distinguishes a near leak from a far one. The
    # reference project hit exactly this bug and recorded the fix.
    s = float(np.max(np.abs(x)))
    if s > 0:
        x = x / s

    tdoa_samples = (d1 - d2) / c * FS
    if leak and abs(tdoa_samples) > n / 2:
        raise ValueError(
            f"{material}: inter-sensor delay is {abs(tdoa_samples):.0f} "
            f"samples against a {n}-sample window. The phase ramp would wrap "
            f"instead of delaying. Reduce sensor_span below "
            f"{0.5 * n / FS * c / 0.7:.1f} m for this material.")

    return x, {
        "material": material,
        "leak": bool(leak),
        "position": float(pos),
        "severity": severity,
        "wave_speed_m_s": float(c),
        "tdoa_samples": float(tdoa_samples),
    }


def build_bank(seed=0, n_per_class=400, n=512):
    """A balanced set across materials and both conditions."""
    rng = np.random.default_rng(seed)
    X, meta = [], []
    for material in MATERIALS:
        for leak in (True, False):
            for _ in range(n_per_class):
                x, m = synthesise(rng, material, leak, n=n)
                X.append(x)
                meta.append(m)
    X = np.stack(X)
    order = rng.permutation(len(X))
    return X[order], [meta[i] for i in order]


def emit_header(path, X, meta, symbol="test_bank"):
    """Write the bank as a flash-resident const array for the firmware."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_win, ch, n = X.shape

    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("/* generated by acousticferrite/pipe_noise.py -- "
                "do not edit */\n")
        f.write("/* Synthetic pipe acoustics. NOT recorded data; see the\n"
                " * module docstring for why that distinction matters. */\n")
        f.write(f"#define TEST_BANK_WINDOWS  {n_win}\n")
        f.write(f"#define TEST_BANK_CHANNELS {ch}\n")
        f.write(f"#define TEST_BANK_LENGTH   {n}\n\n")

        f.write(f"static const char *{symbol}_labels[TEST_BANK_WINDOWS] = {{\n")
        for m in meta:
            f.write(f'  "{m["material"]}/{"leak" if m["leak"] else "none"}",\n')
        f.write("};\n\n")

        f.write(f"static const float {symbol}_truth[TEST_BANK_WINDOWS][3] = {{\n")
        for m in meta:
            f.write(f'  {{ {1.0 if m["leak"] else 0.0:.1f}f, '
                    f'{m["position"]:.6f}f, {m["severity"]:.6f}f }},\n')
        f.write("};\n\n")

        f.write(f"static const float {symbol}[TEST_BANK_WINDOWS]"
                f"[TEST_BANK_CHANNELS * TEST_BANK_LENGTH] = {{\n")
        for w in range(n_win):
            flat = X[w].reshape(-1)
            f.write("  {\n")
            for i in range(0, len(flat), 8):
                row = ",".join(f"{v:+.7e}f" for v in flat[i:i + 8])
                f.write("    " + row + ",\n")
            f.write("  },\n")
        f.write("};\n")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="build/bank")
    ap.add_argument("--n-per-class", type=int, default=400)
    ap.add_argument("--length", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--emit-header")
    ap.add_argument("--bank-size", type=int, default=12,
                    help="windows to embed in the firmware header")
    args = ap.parse_args()

    print(f"{'material':<16} {'E (GPa)':>8} {'wave speed':>11} "
          f"{'max TDOA':>12} {'of window':>10}")
    win_ms = args.length / FS * 1000.0
    for name, m in MATERIALS.items():
        c = wave_speed(m["E"])
        tdoa_ms = 0.7 * DEFAULT_SENSOR_SPAN / c * 1000.0
        print(f"{m['label']:<16} {m['E'] / 1e9:>8.1f} {c:>8.0f} m/s "
              f"{tdoa_ms:>9.1f} ms {100 * tdoa_ms / win_ms:>9.0f}%")
    print(f"{'':<16} {'':>8} {'':>12} window = {win_ms:.0f} ms "
          f"at {FS / 1000:.0f} kHz, sensors {DEFAULT_SENSOR_SPAN:.0f} m apart")

    X, meta = build_bank(args.seed, args.n_per_class, args.length)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out.with_suffix(".npy"), X)
    with open(out.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"\nwrote {out.with_suffix('.npy')}  {X.shape}  "
          f"({X.nbytes / 1024:.0f} KB)")

    if args.emit_header:
        # One window per material per condition, in a fixed readable order.
        pick, seen = [], set()
        for i, m in enumerate(meta):
            key = (m["material"], m["leak"])
            if key not in seen:
                seen.add(key)
                pick.append(i)
            if len(pick) >= args.bank_size:
                break
        pick.sort(key=lambda i: (meta[i]["material"], not meta[i]["leak"]))
        p = emit_header(args.emit_header, X[pick], [meta[i] for i in pick])
        print(f"wrote {p}  ({len(pick)} windows, "
              f"{p.stat().st_size / 1024:.0f} KB)")
        np.save(out.parent / "bank_embedded.npy", X[pick])
        with open(out.parent / "bank_embedded.json", "w",
                  encoding="utf-8") as f:
            json.dump([meta[i] for i in pick], f, indent=1)


if __name__ == "__main__":
    main()
