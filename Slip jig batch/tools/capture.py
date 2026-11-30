#!/usr/bin/env python3
"""
Interactive debug capture for the ESP32-C6.

  python capture.py                                 auto-detect the port
  python capture.py COM9                            Windows
  python capture.py /dev/ttyACM0                    Linux
  python capture.py --aruco-tcp 127.0.0.1:5000      bridge phone TCP stream to ESP32
  python capture.py --status                        print device status instead
"""
import argparse
import os
import socket
import sys
import threading
import time
from datetime import datetime

import serial
import serial.tools.list_ports

BAUD_RATE = 115200
HERE = os.path.dirname(os.path.abspath(__file__))
CAPTURE_DIR = os.path.join(HERE, "captures")
CONDITIONS = ("wet", "dry", "ice cube")
PORT_KEYWORDS = ("usb", "jtag", "serial", "cp210", "ch340", "arduino", "espressif")


def find_port():
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        if any(k in (p.description or "").lower() for k in PORT_KEYWORDS):
            return p.device
    return ports[0].device if ports else None


def now_str():
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def enter_watcher():
    event = threading.Event()

    def wait():
        try:
            input()
        except EOFError:
            pass
        event.set()

    threading.Thread(target=wait, daemon=True).start()
    return event


def start_aruco_bridge(tcp_addr, ser, is_recording_fn, stop_event):
    """Forwards $DLT lines from the phone's TCP server to the ESP32 over USB serial."""
    host, port_s = tcp_addr.rsplit(":", 1)
    port = int(port_s)

    def bridge_worker():
        while not stop_event.is_set():
            try:
                with socket.create_connection((host, port), timeout=2.0) as sock:
                    sock.settimeout(0.5)
                    buf = b""
                    while not stop_event.is_set():
                        try:
                            chunk = sock.recv(1024)
                            if not chunk:
                                break
                            buf += chunk
                            while b"\n" in buf:
                                line, buf = buf.split(b"\n", 1)
                                if is_recording_fn() and line.startswith(b"$DLT,"):
                                    ser.write(line + b"\n")
                        except socket.timeout:
                            continue
            except OSError:
                time.sleep(0.5)

    threading.Thread(target=bridge_worker, daemon=True).start()


def main():
    ap = argparse.ArgumentParser(description="Interactive debug capture for the ESP32-C6.")
    ap.add_argument("port", nargs="?", help="serial port (default: auto-detect)")
    ap.add_argument("--baud", type=int, default=BAUD_RATE)
    ap.add_argument("--aruco-tcp", metavar="HOST:PORT",
                    help="optional TCP address of phone app (e.g. 127.0.0.1:5000) to bridge $DLT lines")
    ap.add_argument("--status", action="store_true", help="print device status instead")
    ap.add_argument("--condition", choices=CONDITIONS,
                    help="save under captures/<condition>/ (default: captures/)")
    args = ap.parse_args()

    port = args.port or find_port()
    if not port:
        sys.exit("No serial port found. Pass one explicitly, e.g. python capture.py COM9")

    print(f"Opening {port} @ {args.baud} baud ...")
    lines = []
    host_start = None
    host_stop = None
    aborted = False
    state = "waiting"          # waiting -> armed -> recording -> stopping -> dumping
    start_watch = None
    stop_watch = None
    end_marker = "#STATUS_END" if args.status else "#CAPTURE_END"
    stop_bridge = threading.Event()

    with serial.Serial(port, args.baud, timeout=0.2) as ser:
        time.sleep(1.5)
        ser.reset_input_buffer()

        if args.aruco_tcp and not args.status:
            print(f"Bridging ArUco TCP stream from {args.aruco_tcp} ...")
            start_aruco_bridge(args.aruco_tcp, ser, lambda: state == "recording", stop_bridge)

        ser.write(b"status\n" if args.status else b"capture\n")

        done = False
        while not done:
            try:
                if state == "armed" and start_watch.is_set():
                    ser.write(b"go\n")
                    state = "recording"
                    host_start = now_str()
                    print(f">>> [{host_start}] START sent. Press Enter to STOP early, or let it finish.")
                    stop_watch = enter_watcher()
                elif state == "recording" and stop_watch.is_set():
                    ser.write(b"stop\n")
                    state = "stopping"
                    print(f">>> [{now_str()}] STOP sent.")

                raw = ser.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                lines.append(line)
                print(line)

                if line.startswith(end_marker):
                    done = True
                elif line.startswith("#CAPTURE_ABORTED"):
                    aborted = True
                    done = True
                elif args.status:
                    pass
                elif line.startswith("#ARMED") and state == "waiting":
                    state = "armed"
                    start_watch = enter_watcher()
                    print(">>> Armed. Press Enter to START recording.")
                elif line.startswith("#RECORDING_END"):
                    host_stop = now_str()
                    state = "dumping"
                    print(f">>> [{host_stop}] RECORDING ENDED. Receiving data ...")

            except KeyboardInterrupt:
                if state == "recording":
                    ser.write(b"stop\n")
                    state = "stopping"
                    print("\n>>> Ctrl+C: stopping recording and saving.")
                elif state in ("waiting", "armed"):
                    ser.write(b"abort\n")
                    print("\n>>> Ctrl+C: aborting.")
                else:
                    print("\n>>> Ctrl+C: waiting for the device to finish ...")

    stop_bridge.set()

    if args.status:
        return
    if aborted:
        print("Capture aborted. Nothing saved.")
        return

    capture_dir = os.path.join(CAPTURE_DIR, args.condition) if args.condition else CAPTURE_DIR
    os.makedirs(capture_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(capture_dir, f"capture_{stamp}.txt")
    header = [f"#HOST_START {host_start or '?'}", f"#HOST_STOP {host_stop or '?'}"]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(header + lines) + "\n")
    print(f"\nSaved {out_path}")
    print(f'Plot with:  python plot_capture.py "{out_path}"')


if __name__ == "__main__":
    main()