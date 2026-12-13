"""Read back all retained 355M milestone weights against their evaluation-time hashes."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from verify_delivery import file_digest


def verify(root):
    seen = set()
    receipts = {}
    for group, count in (("core", 16), ("dated", 60)):
        index = root / f"results/{group}/{group}-checkpoint-index.csv"
        with index.open() as file:
            entries = list(csv.DictReader(file))
        if len(entries) != count:
            raise ValueError(f"Expected {count} {group} checkpoints, found {len(entries)}")
        total = 0
        for r in entries:
            weight = root / r["path_from_study_root"]
            if weight in seen or weight.stat().st_size != int(r["bytes"]):
                raise ValueError(f"Duplicate retained path or size mismatch at {weight}")
            if file_digest(weight) != r["sha256_at_evaluation"]:
                raise ValueError(f"Retained weights differ from their evaluated version at {weight}")
            seen.add(weight)
            total += weight.stat().st_size
        receipts[group] = {"verified_weights": count, "bytes": total, "index_sha256": file_digest(index)}
    receipt = {"verified_at_utc": datetime.now(timezone.utc).isoformat(), "groups": receipts}
    (root / "results/retained-weights.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
