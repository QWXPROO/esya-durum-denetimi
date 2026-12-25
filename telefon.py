"""Open the app on a phone: a temporary HTTPS address, an access code and a QR code.

Phone browsers allow the camera only over HTTPS. Closing this window closes the address.
"""

from pathlib import Path
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import Request, urlopen

import cv2 as cv

from shipments import PHONE_ADDRESS, qr_picture

FOLDER = Path(__file__).resolve().parent
QR_FILE = FOLDER / "raporlar" / "telefon-qr.png"


def find_tunnel_program() -> str:
    local = FOLDER / "araclar" / "cloudflared.exe"
    program = str(local) if local.is_file() else shutil.which("cloudflared")
    if program is None:
        sys.exit("cloudflared bulunamadı. Cloudflare sitesinden indirip araclar klasörüne koy.")
    return program


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def save_qr(address: str) -> None:
    QR_FILE.parent.mkdir(exist_ok=True)
    cv.imencode(".png", qr_picture(address))[1].tofile(QR_FILE)


def wait_until_known(host: str) -> None:
    """Ask Cloudflare itself; asking the modem too early makes it remember "no such address"."""
    question = Request(f"https://cloudflare-dns.com/dns-query?name={host}&type=A",
                       headers={"accept": "application/dns-json"})
    for _ in range(40):
        try:
            with urlopen(question, timeout=5) as answer:
                if b'"Answer"' in answer.read():
                    return
        except OSError:
            pass
        time.sleep(2)


def main() -> None:
    port, code = free_port(), secrets.token_urlsafe(9)
    tunnel = subprocess.Popen(
        [find_tunnel_program(), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    app = None
    try:
        host = None
        for line in tunnel.stderr:
            found = re.search(r"https://([a-z0-9-]+\.trycloudflare\.com)", line)
            if found:
                host = found.group(1)
            if host and "Registered tunnel connection" in line:
                break
        if host is None:
            sys.exit("Telefon adresi açılamadı. İnternet bağlantısını kontrol et.")
        app = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", "app.py", "--server.address", "127.0.0.1",
             "--server.port", str(port), "--server.headless", "true", "--browser.serverAddress", host],
            cwd=FOLDER, env=dict(os.environ, ESYA_GIRIS_KODU=code), stdout=subprocess.DEVNULL)
        address = f"https://{host}/?kod={code}"
        print("Adres hazırlanıyor, yaklaşık yarım dakika…", flush=True)
        wait_until_known(host)
        save_qr(address)
        PHONE_ADDRESS.write_text(json.dumps({"host": host, "port": port}), encoding="utf-8")
        print(f"\nTelefonun kamerasıyla QR kodu okut:\n{QR_FILE}\n\nAdres: {address}\n")
        print("Bitince bu pencereyi kapat; adres de kapanır.", flush=True)
        if "--sessiz" not in sys.argv:
            os.startfile(QR_FILE)
        for _ in tunnel.stderr:  # Keep reading so the program never blocks.
            if app.poll() is not None:
                break
        time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        PHONE_ADDRESS.unlink(missing_ok=True)
        for process in (app, tunnel):
            if process is not None:
                process.terminate()


if __name__ == "__main__":
    main()
