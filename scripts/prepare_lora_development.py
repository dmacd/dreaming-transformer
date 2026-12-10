"""Build and verify the independent 355M calibration stream from the pinned sources."""

import json
from pathlib import Path
import tomllib

from dreaming_transformer.data import DataBundle, Stream, build_bundle, core_stream
from dreaming_transformer.schedule import Protocol


if __name__ == "__main__":
    original = DataBundle.load(Path("/original"))
    reference = json.loads(Path("/dream/manifest.json").read_text())
    inputs = json.loads(Path("/original/manifest.json").read_text())["tensors"]
    if reference["data_hashes"] != {name: entry["sha256"] for name, entry in inputs.items()}:
        raise ValueError("Archived 355M data changed")
    config = tomllib.loads(Path("/work/configs/colab31_sources.toml").read_text())
    protocol = Protocol(**reference["protocol"])
    destination = Path("/study/development-data")
    if not destination.exists():
        data = build_bundle(config, reference["model"], reference["revision"], protocol, colab=True, after=original)
        Stream(protocol, data, core_stream())
        data.save(destination)
    data = DataBundle.load(destination)
    if len(data.provenance["development_after_original"]) != 5:
        raise ValueError("Missing source-prefix verification")
    print(f"Verified {sum(map(len, data.train.values())):,} development windows in {destination}", flush=True)
