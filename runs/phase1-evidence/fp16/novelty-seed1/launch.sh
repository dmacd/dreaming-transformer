#!/usr/bin/env bash
set -Eeuo pipefail
root="$HOME/dreaming-transformer-phase1"
pilot="$root/pilot"
release="$root/releases/fp16-dream-2"
out="$pilot/novelty-seed1"
image=sha256:1c00ab0a587ae528d0258a6664952876249f29dfe4c06d45810d21951ea90111
exec 9>"$pilot/.pilot-lock"
flock -n 9
exec >>"$out/launch.log" 2>&1
status() {
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" > "$out/.status.tmp"
    mv -- "$out/.status.tmp" "$out/status"
}
trap 'status "STOPPED at line $LINENO"' ERR
for domain in code dutch pubmed french; do
    remaining=$(python3 - "$pilot" <<'PYTHON'
from pathlib import Path
import json, sys
p=Path(sys.argv[1])
cap=json.loads((p/"budget.json").read_text())["node_hours"]*3600
used=sum(row["seconds"] for row in json.loads((p/"usage.json").read_text()))
print(max(0,int(cap-used-30)))
PYTHON
)
    if (( remaining <= 0 )); then status STOPPED_BUDGET; exit 1; fi
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    status "RUNNING $domain"
    mkdir -- "$out/$domain"
    SECONDS=0
    code=0
    docker run --rm --network none --gpus all --shm-size=16g --user "$(id -u):$(id -g)" \
        -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e NCCL_P2P_DISABLE=1 -e NCCL_SOCKET_IFNAME=lo \
        -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false -e HF_HOME=/cache -e HF_HUB_OFFLINE=1 \
        -e PYTHONPATH=/release/src -e PYTHONDONTWRITEBYTECODE=1 -e "DREAMING_IMAGE_ID=$image" \
        -v "$root/cache:/cache:ro" -v "$root/data:/data:ro" -v "$release:/release:ro" -v "$out:/results" \
        "$image" timeout --signal=TERM --kill-after=30s "${remaining}s" \
        torchrun --nnodes=1 --nproc-per-node=8 --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29500 \
        -m dreaming_transformer run --profile pdf --device cuda --fp16-dream-generation \
        --model allenai/OLMo-2-1124-7B --revision 7df9a82518afdecae4e8c026b27adccc8c1f0032 \
        --arm finetune_nodream --seed 1 --days 1 --lr 3e-6 --data /data/olmo2-7b-pdf \
        --first-day-domain "$domain" --output "/results/$domain" --generation-batch 16 --checkpoint-every 6 \
        >"$out/$domain/run.log" 2>&1 || code=$?
    python3 - "$pilot/usage.json" "$domain" "$SECONDS" "$code" <<'PYTHON'
from pathlib import Path
import json,os,sys
path=Path(sys.argv[1])
usage=json.loads(path.read_text())
usage.append({"run":f"novelty-seed1/{sys.argv[2]}", "seconds":float(sys.argv[3]), "exit_code":int(sys.argv[4])})
partial=path.with_suffix(".tmp")
with partial.open("w") as file:
    json.dump(usage,file,indent=2)
    file.write("\n")
    file.flush()
    os.fsync(file.fileno())
partial.replace(path)
PYTHON
    if (( code != 0 )); then status "STOPPED $domain exit $code"; exit "$code"; fi
done
python3 - "$pilot" <<'PYTHON'
from pathlib import Path
import json,os,sys
p=Path(sys.argv[1])
out=p/"novelty-seed1"
pilot=json.loads((p/"summary.json").read_text())
result={}
for domain in ("code","dutch","pubmed","french"):
    arm=out/domain
    records=json.loads((arm/"records.json").read_text())
    manifest=json.loads((arm/"manifest.json").read_text())
    assert [row["night"] for row in records]==[0,1]
    assert manifest["options"]["seed"]==1 and manifest["options"]["fp16_dreams"]
    result[domain]={"seed0":pilot["novelty"][domain],
                    "seed1":records[0]["eval"][domain]["ce"]-records[1]["eval"][domain]["ce"]}
usage=json.loads((p/"usage.json").read_text())
report={"criterion":0.05,"ce_drop":result,"total_node_hours":sum(row["seconds"] for row in usage)/3600}
partial=out/".results.json.tmp"
with partial.open("w") as file:
    json.dump(report,file,indent=2)
    file.write("\n")
    file.flush()
    os.fsync(file.fileno())
partial.replace(out/"results.json")
print(report)
PYTHON
status COMPLETED
