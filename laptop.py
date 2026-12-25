"""Open the application in this computer's browser, starting it only when needed."""

from pathlib import Path
from urllib.request import urlopen
import subprocess
import sys
import time
import webbrowser

FOLDER = Path(__file__).resolve().parent
PORT = 8510  # Its own port, so an older copy left open on 8501 is never shown instead.
ADDRESS = f"http://127.0.0.1:{PORT}"


def is_running() -> bool:
    try:
        with urlopen(f"http://127.0.0.1:{PORT}/_stcore/health", timeout=2) as answer:
            return answer.read().strip() == b"ok"
    except OSError:
        return False


def show() -> None:
    print(f"\nAdres: {ADDRESS}", flush=True)
    if "--sessiz" not in sys.argv:
        webbrowser.open(ADDRESS)


def main() -> int:
    if is_running():
        print("Uygulama zaten açık.")
        show()
        return 0
    print("Uygulama açılıyor…", flush=True)
    app = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.address", "127.0.0.1",
         "--server.port", str(PORT), "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        cwd=FOLDER,
    )
    try:
        for _ in range(60):
            if app.poll() is not None:
                print("Uygulama açılamadı. Yukarıdaki hatayı kontrol et.")
                return 1
            if is_running():
                show()
                print("Bitince bu pencereyi kapat; uygulama da kapanır.", flush=True)
                return app.wait()
            time.sleep(0.5)
        print("Uygulama 30 saniyede açılmadı. Pencereyi kapatıp yeniden dene.")
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        if app.poll() is None:
            app.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
