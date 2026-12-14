#!/usr/bin/env python3
"""
tools/device_bench.py - read Ferrite's on-device measurements off the UART.

The ESP32 demo (idf/demo) prints a human-readable table and then one
machine-parseable line per benchmark:

    FERRITE_JSON {"model":"mlp_64_128_64_10","mean_us":...}

This script resets the board, streams the console to stdout so a failed boot
is visible, captures every FERRITE_JSON line, and writes them as a JSON array.
That makes an on-device run usable the same way tools/bench_avx2.c --json is:
as input to a gate or a results table, not as something read off a screen.

Usage:
    python tools/device_bench.py                        # autodetect, print
    python tools/device_bench.py --port COM3
    python tools/device_bench.py --out results/esp32.json
    python tools/device_bench.py --no-reset             # already running

Requires pyserial. ESP-IDF's own virtualenv has it; otherwise
`pip install pyserial`.
"""

import argparse
import json
import sys
import time

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    sys.exit("pyserial not found - pip install pyserial")

MARKER = "FERRITE_JSON "
# Bridges used by ESP32 dev boards: CP210x, CH34x, FTDI, and the native
# USB-serial-JTAG on S3/C3.
KNOWN_VID_PID = {
    (0x10C4, 0xEA60),  # Silicon Labs CP2102/CP2102N
    (0x1A86, 0x7523),  # WCH CH340
    (0x1A86, 0x55D4),  # WCH CH9102
    (0x0403, 0x6001),  # FTDI FT232R
    (0x303A, 0x1001),  # Espressif USB-serial-JTAG
}


def autodetect():
    """Return the first port that looks like an ESP32 bridge."""
    candidates = []
    for p in list_ports.comports():
        if p.vid is not None and (p.vid, p.pid) in KNOWN_VID_PID:
            candidates.append(p)
    if not candidates:
        avail = ", ".join(f"{p.device} ({p.description})"
                          for p in list_ports.comports()) or "none"
        sys.exit(f"no ESP32-like serial port found. Available: {avail}\n"
                 f"Pass --port explicitly.")
    if len(candidates) > 1:
        names = ", ".join(p.device for p in candidates)
        print(f"note: several candidates ({names}), using {candidates[0].device}",
              file=sys.stderr)
    return candidates[0].device


def reset_board(ser):
    """Pulse DTR/RTS the way esptool does to drop the part into its app."""
    ser.setDTR(False)
    ser.setRTS(True)
    time.sleep(0.1)
    ser.setRTS(False)
    time.sleep(0.05)
    ser.reset_input_buffer()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial port (default: autodetect)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--timeout", type=float, default=30.0,
                    help="seconds to wait for the run to finish (default 30)")
    ap.add_argument("--expect", type=int, default=1,
                    help="number of FERRITE_JSON lines to wait for (default 1)")
    ap.add_argument("--out", help="write the captured JSON array here")
    ap.add_argument("--no-reset", action="store_true",
                    help="do not toggle DTR/RTS; attach to a running board")
    ap.add_argument("--quiet", action="store_true",
                    help="suppress the console passthrough")
    args = ap.parse_args()

    port = args.port or autodetect()
    print(f"# {port} @ {args.baud}", file=sys.stderr)

    results = []
    try:
        with serial.Serial(port, args.baud, timeout=0.5) as ser:
            if not args.no_reset:
                reset_board(ser)

            deadline = time.time() + args.timeout
            while time.time() < deadline and len(results) < args.expect:
                raw = ser.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if not args.quiet:
                    print(line)
                if MARKER in line:
                    payload = line[line.index(MARKER) + len(MARKER):]
                    try:
                        results.append(json.loads(payload))
                    except json.JSONDecodeError as e:
                        print(f"# malformed FERRITE_JSON: {e}", file=sys.stderr)
    except serial.SerialException as e:
        sys.exit(f"serial error: {e}\n"
                 f"Is a monitor already attached to {port}?")

    if not results:
        sys.exit(f"no FERRITE_JSON line seen in {args.timeout:.0f}s. "
                 f"Is the demo flashed and running?")

    blob = json.dumps(results, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(blob + "\n")
        print(f"# wrote {args.out} ({len(results)} result(s))", file=sys.stderr)
    else:
        print(blob)

    if len(results) < args.expect:
        sys.exit(f"expected {args.expect} results, captured {len(results)}")


if __name__ == "__main__":
    main()
