"""Download the public files required by the reproduction notebook.

The LSTM result is intentionally excluded: provide it yourself as
data/raw/lstm/test_results.p.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path


CAMELS_RECORD = "https://zenodo.org/records/15529996/files"
OBSERVED_FLOW_URL = f"{CAMELS_RECORD}/basin_timeseries_v1p2_metForcing_obsFlow.zip?download=1"
TOPO_URL = f"{CAMELS_RECORD}/camels_topo.txt?download=1"
STATES_URL = (
    "https://raw.githubusercontent.com/PublicaMundi/MappingAPI/"
    "master/data/geojson/us-states.json"
)
FLOW_PREFIX = "basin_dataset_public_v1p2/usgs_streamflow/"


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        print(f"Keeping existing file: {destination}")
        return
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading: {url}\n        to: {destination}")
    request = urllib.request.Request(url, headers={"User-Agent": "kirchner-camels-recession"})
    with urllib.request.urlopen(request) as response, temporary.open("wb") as output:
        shutil.copyfileobj(response, output)
    temporary.replace(destination)


def extract_observed_flow(archive: Path, destination: Path) -> None:
    if destination.exists() and any(destination.rglob("*_streamflow_qc.txt")):
        print(f"Keeping existing observed-flow directory: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary_directory:
        temporary_root = Path(temporary_directory)
        with zipfile.ZipFile(archive) as zipped:
            members = [member for member in zipped.infolist() if member.filename.startswith(FLOW_PREFIX)]
            if not members:
                raise RuntimeError("CAMELS archive does not contain the expected usgs_streamflow directory.")
            print(f"Extracting {len(members)} observed-flow entries to: {destination}")
            zipped.extractall(temporary_root, members=members)
        extracted = temporary_root / FLOW_PREFIX
        if destination.exists():
            shutil.rmtree(destination)
        shutil.move(str(extracted), str(destination))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--keep-archive", action="store_true")
    parser.add_argument("--skip-observed-flow", action="store_true")
    arguments = parser.parse_args()
    data_dir = arguments.data_dir.resolve()

    topo_file = data_dir / "camels_us/camels_attributes_v2.0/camels_topo.txt"
    states_file = data_dir / "boundaries/us-states.json"
    download(TOPO_URL, topo_file)
    download(STATES_URL, states_file)

    if not arguments.skip_observed_flow:
        archive = data_dir / "downloads/basin_timeseries_v1p2_metForcing_obsFlow.zip"
        observed_flow = data_dir / "camels_us/usgs_streamflow"
        download(OBSERVED_FLOW_URL, archive)
        extract_observed_flow(archive, observed_flow)
        if not arguments.keep_archive:
            archive.unlink(missing_ok=True)

    print("\nPublic inputs are ready.")
    print(f"Upload your LSTM results to: {data_dir / 'lstm/test_results.p'}")


if __name__ == "__main__":
    main()
