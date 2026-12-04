from pathlib import Path
import urllib.request
import zipfile

DATA_DIR = Path("data")
ARCHIVES = {
    "BelgiumTSC_Training.zip": "https://btsd.ethz.ch/shareddata/BelgiumTSC/BelgiumTSC_Training.zip",
    "BelgiumTSC_Testing.zip": "https://btsd.ethz.ch/shareddata/BelgiumTSC/BelgiumTSC_Testing.zip",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/zip,application/octet-stream,*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://btsd.ethz.ch/shareddata/",
}


def download_file(url: str, dest: Path, headers: dict[str, str], timeout: int = 60) -> None:
    request = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response, dest.open("wb") as out_file:
        while True:
            chunk = response.read(1024 * 1024)  # 1 MiB chunks
            if not chunk:
                break
            out_file.write(chunk)


def extract_and_remove(zip_path: Path, target_dir: Path) -> None:
    if not zipfile.is_zipfile(zip_path):
        raise zipfile.BadZipFile(
            f"Downloaded file is not a valid zip archive: {zip_path} "
            "(check network access or whether the server returned an HTML page)."
        )
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    zip_path.unlink()


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for filename, url in ARCHIVES.items():
        zip_path = DATA_DIR / filename
        print(f"Downloading {url} -> {zip_path}...")
        download_file(url, zip_path, headers=HEADERS)

        print(f"Extracting {zip_path} into {DATA_DIR} and removing zip...")
        extract_and_remove(zip_path, DATA_DIR)

    print("Done. Extracted contents are in:", DATA_DIR.resolve())


if __name__ == "__main__":
    main()