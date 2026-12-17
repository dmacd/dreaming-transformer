# Experiment storage policy

Keep a normal checkout useful for reading reports and comparing results. Preserve
the inputs and measurements needed to audit a claim without publishing the
entire working directory of a training job.

| Location | What belongs there |
| --- | --- |
| Ordinary Git | Source, configuration, reports, figures, manifests, checksums and compact summary tables. |
| Git LFS | Reviewed, redistributable frozen inputs and irreplaceable measurements that other researchers need. Examples include the exact probe bank, item scores and daily measurements. |
| External storage | Checkpoints and optimizer state, raw collection dumps, batch and step traces, working logs, caches, failed attempts, draft probes, intermediate files and large tables that can be regenerated. |

A file's size alone never qualifies it for LFS. Check whether a smaller
selection preserves the scientific result, whether the data may be shared,
and whether an existing artifact already contains it. Compression or splitting
a dump into small files does not change where it belongs.

## Adding a result

1. Run jobs under ignored `runs/` or `data/` directories or on the cluster.
   Copy only the selected results into the study's report directory. Keep
   frozen source revisions, licenses, hashes and regeneration instructions.
2. For retained external material, verify a durable copy before untracking it.
   Record the location, relative paths and SHA-256 hashes. Never force-add a
   run directory or put credentials in an archive or manifest.
3. Install Git LFS and run `git lfs install --local` in the checkout. For an
   approved payload, add a narrowly scoped rule in [.gitattributes](.gitattributes)
   before staging the file. For an already tracked file, use
   `git add --renormalize -- path/to/file`. Check that `git lfs ls-files`
   includes it.
4. Run `python3 scripts/check_artifacts.py` on the staged index before
   committing. The guard flags ordinary blobs over 1 MiB, allows reports and
   figures up to 5 MiB, and checks archive types, raw paths and LFS pointers.
   Review the whole diff as well. After committing, run `git lfs fsck` before
   pushing. Removing a file in a later commit still publishes the earlier blob.

## Reading results

For a lightweight checkout, set `GIT_LFS_SKIP_SMUDGE=1` when cloning. Reports,
figures, manifests and compact tables are available immediately. Use
`git lfs pull --include="docs/experiment345-355m/evidence/dated/*"` for a
single study group or `git lfs pull` for all distributed data.

For the historical 355M runs, the Parquet files under each study's
`evidence/dated/` and `evidence/pilot/` keep the original item order and fields.
The `file` column identifies the original base, pre-lesson, nightly or pooled
evaluation. Join `id` to the frozen probes. The four values in `ll` are the
option log likelihoods. `gold_logp` and `correct` are the reported answer
measurements. The accompanying `*.records.json.gz` files preserve the native
daily records. The [extractor](scripts/compact_measurements.py) reads one run
per archive and checks the saved values without unpacking the training traces.
For example, use `pyarrow.parquet.read_table(path)` to read a score file.

## Restoring the original audit files

The [external file inventory](reproduction/external.sha256) records the original
checkout paths and digests for the migration from `babffee2d97a`. The project
archive disk holds these files under
`dreaming-transformer/git-artifacts/babffee2d97a/files/`. Its parent directory
also holds a verified Git bundle of the original master branch. These files
require access to the archive disk or a copy from its custodian. Git LFS
does not download them.

For full historical verification or rebuilding a report that reads raw files,
run the following from the repository root with `ARCHIVE` set to that absolute
`files/` directory. This checks the source, leaves existing files in place and
detects any conflicting local content.

```sh
set -eu
git lfs pull
manifest="$PWD/reproduction/external.sha256"
(cd "$ARCHIVE" && sha256sum --quiet --check "$manifest")
cut -c 67- "$manifest" | rsync -r --ignore-existing --files-from=- "$ARCHIVE/" ./
sha256sum --quiet --check "$manifest"
```

The historical `archives.json` files describe the original deliveries, including
the archived tar files. Use them for a full audit after restoration. They are
separate from the Git LFS inventory. Published history through `a51d3179e783`
still contains the old Git blobs. A shallow clone avoids fetching that history.
