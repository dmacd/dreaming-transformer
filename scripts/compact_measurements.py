"""Keep the daily measurements and lossless item scores from one native run."""

import argparse
import gzip
import json
import tarfile
from pathlib import Path

import pyarrow as pa
import pyarrow.json as paj
import pyarrow.parquet as pq


def compact(source: Path) -> None:
    """Write beside the source. Never unpack arbitrary paths from an archive."""
    stem = source.name.removesuffix(".tar.gz")
    records = None
    scores = []
    seen = set()
    with tarfile.open(source, "r|gz") as archive:
        for member in archive:
            name = Path(member.name)
            if not member.isfile():
                continue
            if name.name == "records.json":
                if records is not None:
                    raise ValueError(f"Multiple runs in {source}")
                records = archive.extractfile(member).read()
            elif name.parent.name == "facts" and name.name.endswith(".jsonl.gz"):
                if name.name in seen:
                    raise ValueError(f"Duplicate measurement {name}")
                seen.add(name.name)
                raw = gzip.decompress(archive.extractfile(member).read())
                table = paj.read_json(pa.BufferReader(raw), read_options=paj.ReadOptions(use_threads=False))
                if set(table.column_names) != {"id", "ll", "correct", "gold_logp"}:
                    raise ValueError(f"Unexpected score fields in {name}")
                scores.append(table.append_column("file", pa.repeat(name.name, len(table))))

    if records is None:
        raise ValueError(f"No records.json in {source}")
    json.loads(records)
    dest = source.with_name(stem + ".records.json.gz")
    dest.write_bytes(gzip.compress(records, mtime=0))
    if gzip.decompress(dest.read_bytes()) != records:
        raise ValueError(f"Daily record mismatch for {source}")

    if scores:
        dest = source.with_name(stem + ".parquet")
        table = pa.concat_tables(scores)
        pq.write_table(table, dest, compression="zstd", compression_level=6,
                       use_dictionary=["id", "file", "correct"], use_byte_stream_split=True)
        if not pq.read_table(dest).equals(table):
            raise ValueError(f"Item score mismatch for {source}")
        print(f"{dest}: {len(table):,} scores", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    for path in parser.parse_args().archives:
        compact(path)
