"""Stage checksum-verified public inputs in the economics root without writing to earlier study caches."""

from hashlib import sha256
from pathlib import Path
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

from .protocol import CODE_REV,DATA_REV,DATA_SHA,MODELS,save_json

WHEEL="peft-0.22.0-py3-none-any.whl"
PEFT_SHA="397f09710e3e1b6ad730211468839aa271732b51a50e99d4f44f2a6e8d9a9f0b"
WHEEL_URL="https://files.pythonhosted.org/packages/60/f2/107e752b64f5636ff92aed4010bad2448d9dd15d9fcf6c1c01b1075dfd76/"+WHEEL
GPT2_HASHES={
    "config.json": "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "model.safetensors": "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    "tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    "vocab.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783"
}
QWEN_HASHES={"config.json":"18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
             "generation_config.json":"e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
             "model.safetensors":"fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
             "tokenizer.json":"c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
             "tokenizer_config.json":"5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
             "vocab.json":"ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
             "merges.txt":"599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
             "LICENSE":"832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"}


def file_hash(path):
    h=sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda:src.read(4*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url,path,expected=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists() or (expected and file_hash(path)!=expected):
        part=path.with_suffix(path.suffix+".partial")
        with urlopen(url,timeout=120) as src,part.open("wb") as dest:
            shutil.copyfileobj(src,dest)
        if expected and file_hash(part)!=expected:
            raise ValueError(f"Checksum failure for {path.name}")
        part.replace(path)
    return file_hash(path)


def prepare(project: Path):
    inputs=project/"inputs"
    hashes={}
    hashes["oaks-babi.json"]=fetch(f"https://raw.githubusercontent.com/adobe-research/OAKS/{DATA_REV}/data/oaks-babi/oaks-b.128k_split_2k.json",inputs/"oaks-babi.json",DATA_SHA)
    hashes["oaks-evaluate.py"]=fetch(f"https://raw.githubusercontent.com/kaistAI/OAKS/{CODE_REV}/src/evaluate.py",inputs/"oaks-evaluate.py","b3eac540056df231babf22a048841ebbd82081fa7e89b9aa1cd6f73a5ce3893b")
    hashes[WHEEL]=fetch(WHEEL_URL,inputs/WHEEL,PEFT_SHA)
    with ZipFile(inputs/WHEEL) as archive:
        archive.extractall(inputs/"packages")
    identifier,rev=MODELS["qwen"]
    for file,expected in QWEN_HASHES.items():
        hashes["qwen/"+file]=fetch(f"https://huggingface.co/{identifier}/resolve/{rev}/{file}",inputs/"qwen"/file,expected)
    identifier,rev=MODELS["gpt2"]
    old=Path.home()/"dreaming-transformer-phase0/cache/hub/models--openai-community--gpt2/snapshots"/rev
    files=tuple(GPT2_HASHES)
    staged=all((old/name).is_file() for name in files)
    for file in files:
        src=old/file
        hashes["gpt2/"+file]=file_hash(src) if staged else fetch(f"https://huggingface.co/{identifier}/resolve/{rev}/{file}",inputs/"gpt2"/file,GPT2_HASHES[file])
        if hashes["gpt2/"+file]!=GPT2_HASHES[file]:
            raise ValueError(f"Pinned GPT-2 file changed: {file}")
    save_json(inputs/"provenance.json",hashes)
