import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for_http(url: str, timeout_s: float = 15.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def _open_frameless_browser(url: str) -> subprocess.Popen | None:
    for browser in (
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "microsoft-edge",
        "brave-browser",
    ):
        exe = shutil.which(browser)
        if exe:
            return subprocess.Popen([exe, f"--app={url}", "--window-size=1440,900"])
    return None


def launch_desktop_gui() -> None:
    # Prevent blank white/black screen in PyQt6-WebEngine on Linux GPU/Wayland setups
    os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
    os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--disable-gpu --no-sandbox")

    port = _free_port()
    app_path = Path(__file__).resolve().parent / "app.py"
    url = f"http://127.0.0.1:{port}"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ]
    )

    try:
        if not _wait_for_http(url, timeout_s=15.0):
            raise RuntimeError(f"Streamlit server failed to start at {url}")

        try:
            import webview

            webview.create_window(
                title="soma2trace — 1P/2P Calcium Imaging Studio",
                url=url,
                width=1440,
                height=900,
                min_size=(1024, 700),
            )
            webview.start(gui="qt")
            return
        except Exception as exc:
            print(f"Qt webview unavailable ({exc}); launching frameless browser window...")

        app_proc = _open_frameless_browser(url)
        if app_proc is not None:
            app_proc.wait()
            return

        webbrowser.open(url)
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)


if __name__ == "__main__":
    launch_desktop_gui()