"""Create a separate pinned CUDA environment without changing CPU reproduction."""
import json
import os
import subprocess

from human_fly.runtime import ROOT, SCRATCH

environment = SCRATCH.parent / "venv-cuda"
cache = SCRATCH.parent / "cache/uv"
env = {**os.environ, "UV_CACHE_DIR":str(cache), "UV_LINK_MODE":"copy",
       "UV_CONCURRENT_DOWNLOADS":"2", "UV_CONCURRENT_INSTALLS":"1"}

def run(*args):
    subprocess.run(list(map(str,args)),env=env,check=True)

if not environment.exists():
    run("uv","venv",environment,"--python","/usr/bin/python3.12")
python = environment / "bin/python"
run("uv","pip","install","--python",python,"--index-url","https://download.pytorch.org/whl/cu128",
    "torch==2.10.0+cu128")
dependencies = SCRATCH / "cuda-nontorch-requirements.txt"
dependencies.write_text("\n".join(line for line in (ROOT/"requirements-graph.lock").read_text().splitlines()
                                   if not line.startswith("torch=="))+"\n")
run("uv","pip","install","--python",python,"-r",dependencies)
run("uv","pip","install","--python",python,"--no-deps","-e",
    SCRATCH.parent / "sources/msgym")
run("uv","pip","check","--python",python)
frozen = subprocess.check_output(["uv","pip","freeze","--python",str(python)],env=env,text=True)
(ROOT/"requirements-cuda.lock").write_text("# Isolated CUDA 12.8 environment; PyTorch wheel from official cu128 index.\n"+frozen)
print(json.dumps({"python":str(python),"cpu_environment":"unchanged","gpu_used_for_install":False}),flush=True)
