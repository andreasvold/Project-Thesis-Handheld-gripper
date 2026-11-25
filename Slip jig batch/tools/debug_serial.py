#!/usr/bin/env python3
"""
Diagnostic serial script for troubleshooting ESP32-C6 connection and boot behavior.

  python debug_serial.py COM9
  python debug_serial.py COM9 --baud 115200 --wait 5
  python debug_serial.py COM9 --no-reset-lines
"""
import argparse
import sys
import time
import serial
import serial.tools.list_ports


def list_ports():
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        print("No serial ports found.")
        return
    print("Detected serial ports:")
    for p in ports:
        print(f"  {p.device:<10} desc='{p.description}' hwid='{p.hwid}'")


def drain_for(ser: serial.Serial, seconds: float, label: str):
    print(f"\n--- Listening ({label}) for {seconds:.1f}s ---")
    deadline = time.monotonic() + seconds
    buf = bytearray()
    got_any = False
    while time.monotonic() < deadline:
        chunk = ser.read(ser.in_waiting or 1)
        if chunk:
            got_any = True
            buf.extend(chunk)
            while b"\n" in buf:
                line, rest = buf.split(b"\n", 1)
                buf = bytearray(rest)
                ts = time.monotonic()
                text = line.decode("utf-8", errors="replace").rstrip("\r")
                print(f"[{ts:8.3f}s] LINE: {text!r}")
    if buf:
        print(f"[{time.monotonic():8.3f}s] PARTIAL BUF: {bytes(buf)!r}")
    if not got_any:
        print("(no bytes received during this window)")


def main():
    ap = argparse.ArgumentParser(description="ESP32-C6 serial diagnostic tool")
    ap.add_argument("port", nargs="?", help="serial port, e.g. COM9")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--wait", type=float, default=4.0, help="listen window in seconds")
    ap.add_argument("--no-reset-lines", action="store_true",
                    help="keep DTR and RTS False on open")
    args = ap.parse_args()

    if not args.port:
        list_ports()
        sys.exit("\nPass a port, e.g.: python debug_serial.py COM9")

    print(f"Opening {args.port} @ {args.baud} baud...")
    try:
        ser = serial.Serial()
        ser.port = args.port
        ser.baudrate = args.baud
        ser.timeout = 0.1
        if args.no_reset_lines:
            ser.dtr = False
            ser.rts = False
        ser.open()
    except Exception as e:
        sys.exit(f"FAILED to open {args.port}: {e}")

    print("Port opened successfully.")
    print(f"Initial modem lines: CTS={ser.cts} DSR={ser.dsr}")

    with ser:
        drain_for(ser, args.wait, "immediately after open")

        print("\nSending 'status\\n'...")
        ser.write(b"status\n")
        ser.flush()
        drain_for(ser, 2.0, "after 'status'")

        print("\nPress RST on the ESP32-C6 now if you want to see boot output...")
        drain_for(ser, args.wait, "boot / RST window")

        print("\nSending 'status\\n' again...")
        ser.write(b"status\n")
        ser.flush()
        drain_for(ser, 2.0, "after second 'status'")

        print("\nInteractive mode: type 'status', 'capture', 'go', 'stop', or 'quit' + Enter.")
        while True:
            try:
                cmd = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not cmd:
                continue
            if cmd.lower() in ("quit", "exit"):
                break
            ser.write((cmd + "\n").encode("utf-8"))
            ser.flush()
            drain_for(ser, 2.0, f"after {cmd!r}")

    print("Done.")


if __name__ == "__main__":
    main()