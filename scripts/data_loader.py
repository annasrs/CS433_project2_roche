
import os
import time
from pathlib import Path
from urllib.parse import quote, urljoin

import requests
from tqdm import tqdm

# ==================================================
# CONFIGURATION
# ==================================================

DOI = "doi:10.5061/dryad.rjdfn2zh3"

BASE_URL = "https://datadryad.org"
API_URL = BASE_URL + "/api/v2"

OUTPUT_DIR = Path("h5ad_files")
OUTPUT_DIR.mkdir(exist_ok=True)

CLIENT_ID = os.environ.get("DRYAD_CLIENT_ID")
CLIENT_SECRET = os.environ.get("DRYAD_CLIENT_SECRET")

if not CLIENT_ID or not CLIENT_SECRET:
    raise RuntimeError(
        "Please set DRYAD_CLIENT_ID and DRYAD_CLIENT_SECRET first."
    )

session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
})


# ==================================================
# AUTHENTICATION
# ==================================================

def get_token():
    print("Authenticating with Dryad...")

    response = session.post(
        BASE_URL + "/oauth/token",
        data={
            "client_id": CLIENT_ID,
            "client_secret": CLIENT_SECRET,
            "grant_type": "client_credentials",
        },
        timeout=60,
    )
    response.raise_for_status()

    token = response.json()["access_token"]
    session.headers["Authorization"] = f"Bearer {token}"

    return token


token = get_token()


# ==================================================
# API REQUESTS
# ==================================================

def api_get(url):
    """GET an authenticated Dryad API endpoint."""

    response = session.get(url, timeout=60)

    if response.status_code == 401:
        get_token()
        response = session.get(url, timeout=60)

    response.raise_for_status()
    return response.json()


# ==================================================
# GET DATASET METADATA AND VERSION
# ==================================================

print("\nRetrieving dataset metadata...")

encoded_doi = quote(DOI, safe="")

dataset_url = f"{API_URL}/datasets/{encoded_doi}"

dataset = api_get(dataset_url)

print("Dataset:", dataset.get("title", DOI))

version_link = dataset.get("_links", {}).get(
    "stash:version", {}
).get("href")

if not version_link:
    raise RuntimeError(
        "Could not find the dataset version link. "
        "Check the dataset API response."
    )

version_url = urljoin(BASE_URL, version_link)

print("Version URL:", version_url)


# ==================================================
# LIST ALL FILES IN THE VERSION
# ==================================================

print("\nRetrieving dataset files...")

files = []
files_url = version_url.rstrip("/") + "/files"

while files_url:

    result = api_get(files_url)

    embedded = result.get("_embedded", {})

    page_files = embedded.get("stash:files", [])

    files.extend(page_files)

    next_link = result.get("_links", {}).get(
        "next", {}
    ).get("href")

    files_url = urljoin(BASE_URL, next_link) if next_link else None


# Filter AnnData files
h5ad_files = [
    f for f in files
    if f.get("path", "").lower().endswith(".h5ad")
]

if not h5ad_files:
    raise RuntimeError(
        "No .h5ad files found. "
        f"API returned {len(files)} files."
    )

total_size = sum(f.get("size", 0) for f in h5ad_files)

print(f"\nFound {len(h5ad_files)} .h5ad files.")

print(
    f"Total size: {total_size / (1024**3):.2f} GB"
)

for f in h5ad_files:
    print(
        f"  {f['path']} "
        f"({f.get('size', 0) / (1024**3):.2f} GB)"
    )


# ==================================================
# DOWNLOAD FILES
# ==================================================

def download_file(file_info):

    filename = Path(file_info["path"]).name
    expected_size = file_info.get("size", 0)

    download_link = file_info.get(
        "_links", {}
    ).get("stash:download", {}).get("href")

    if not download_link:
        print(f"Missing download link for {filename}")
        return False

    download_url = urljoin(BASE_URL, download_link)

    output_path = OUTPUT_DIR / filename
    partial_path = OUTPUT_DIR / (filename + ".part")

    # Skip already completed files
    if output_path.exists():
        if expected_size and output_path.stat().st_size == expected_size:
            print(f"\nAlready downloaded: {filename}")
            return True

    # Resume an incomplete download
    downloaded = (
        partial_path.stat().st_size
        if partial_path.exists()
        else 0
    )

    if expected_size and downloaded >= expected_size:
        if downloaded == expected_size:
            partial_path.rename(output_path)
            return True
        partial_path.unlink()
        downloaded = 0

    headers = {}

    if downloaded:
        headers["Range"] = f"bytes={downloaded}-"

    print(f"\nDownloading: {filename}")

    response = session.get(
        download_url,
        headers=headers,
        stream=True,
        timeout=(30, 300),
    )

    # Refresh token if it expired
    if response.status_code == 401:
        response.close()
        get_token()

        response = session.get(
            download_url,
            headers=headers,
            stream=True,
            timeout=(30, 300),
        )

    response.raise_for_status()

    # Server must return 206 to resume.
    # If it returns 200, restart from the beginning.
    if downloaded and response.status_code != 206:
        downloaded = 0

    mode = "ab" if downloaded else "wb"

    content_length = response.headers.get("Content-Length")

    if expected_size:
        progress_total = expected_size
    elif content_length:
        progress_total = downloaded + int(content_length)
    else:
        progress_total = None

    try:
        with open(partial_path, mode) as output:

            with tqdm(
                total=progress_total,
                initial=downloaded,
                unit="B",
                unit_scale=True,
                desc=filename,
            ) as progress:

                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):
                    if chunk:
                        output.write(chunk)
                        progress.update(len(chunk))

    finally:
        response.close()

    # Verify file size before marking download complete
    actual_size = partial_path.stat().st_size

    if expected_size and actual_size != expected_size:
        print(
            f"WARNING: Size mismatch for {filename}. "
            f"Expected {expected_size}, got {actual_size}."
        )
        return False

    partial_path.rename(output_path)

    print(f"Successfully downloaded: {filename}")

    return True


# ==================================================
# MAIN DOWNLOAD LOOP
# ==================================================

print("\nStarting downloads...")

successful = 0
failed = 0

for i, file_info in enumerate(h5ad_files, start=1):

    print(f"\nFile {i}/{len(h5ad_files)}")

    try:
        if download_file(file_info):
            successful += 1
        else:
            failed += 1

    except Exception as error:
        failed += 1
        print(f"ERROR: {error}")

print("\n===================================")
print("DOWNLOAD SUMMARY")
print("===================================")

print(f"Successful: {successful}")
print(f"Failed: {failed}")

print(f"Output directory: {OUTPUT_DIR.resolve()}")

print("\nFinished!")
