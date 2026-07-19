"""
download_data.py
----------------
Downloads the four real, public datasheets used by SiliconSage into
data/pdfs/.  Files that already exist are skipped, so re-running is cheap.

Texas Instruments (ti.com) blocks obvious bots, so we send a normal browser
User-Agent header.  Any individual download that fails only prints a warning;
the script keeps going so the demo can run on whatever managed to download.
"""

import os
import sys

import requests

# Directory where PDFs are stored (data/pdfs/ relative to the project root).
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_DIR = os.path.join(PROJECT_ROOT, "data", "pdfs")

# (filename, url) for each datasheet we want.
DATASHEETS = [
    ("tps62870.pdf", "https://www.ti.com/lit/ds/symlink/tps62870.pdf"),
    ("bq24195.pdf", "https://www.ti.com/lit/ds/symlink/bq24195.pdf"),
    ("rp2040.pdf", "https://datasheets.raspberrypi.com/rp2040/rp2040-datasheet.pdf"),
    (
        "esp32_trm.pdf",
        "https://www.espressif.com/sites/default/files/documentation/"
        "esp32_technical_reference_manual_en.pdf",
    ),
]

# A realistic browser User-Agent so servers (especially TI) don't reject us.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    )
}


def download_one(filename: str, url: str) -> bool:
    """Download a single PDF with a simple progress indicator.

    Returns True on success (or if the file already exists), False on failure.
    """
    dest = os.path.join(PDF_DIR, filename)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"  [skip] {filename} already exists")
        return True

    print(f"  [get ] {filename} <- {url}")
    try:
        with requests.get(url, headers=HEADERS, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            with open(dest, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=8192):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded * 100 // total
                        print(f"\r        {pct:3d}%  ({downloaded // 1024} KB)", end="")
            print(f"\r        done ({downloaded // 1024} KB)          ")
        return True
    except Exception as exc:  # noqa: BLE001 - graceful degradation is intentional
        print(f"\n  [warn] failed to download {filename}: {exc}")
        # Clean up any partial file so we retry cleanly next run.
        if os.path.exists(dest):
            try:
                os.remove(dest)
            except OSError:
                pass
        return False


def main() -> None:
    os.makedirs(PDF_DIR, exist_ok=True)
    print(f"Downloading datasheets into {PDF_DIR}")

    success = 0
    for filename, url in DATASHEETS:
        if download_one(filename, url):
            success += 1

    print(f"\nDownloaded/available: {success}/{len(DATASHEETS)} datasheets")
    if success == 0:
        print("No datasheets available — check your internet connection.")
        sys.exit(1)


if __name__ == "__main__":
    main()
