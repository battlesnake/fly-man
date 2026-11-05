"""Sequential saved-data audit and software-rendered physical comparison."""
import json
from pathlib import Path
import subprocess


def main():
    root=Path('artifacts/repertoire/intrinsic-graph-fit-20261105')
    subprocess.run(['.venv/bin/python','-m','scripts.audit_intrinsic_fit','--training',str(root/'training-recovered-1')],check=True)
    viewer=root/'viewer'
    subprocess.run(['.venv/bin/python','-m','scripts.build_feedback_distillation_preview','--intrinsic','--output',str(viewer)],check=True)
    count=json.loads((viewer/'build.json').read_text())['clips']
    subprocess.run(['node','scripts/check_mocap_preview.mjs',str(viewer),str(count),'physical'],check=True)
    # All previous groups precede the new eight calm trials. The 6s screen
    # failed, so no conditional trial groups are present for this endpoint.
    assert count==44
    subprocess.run(['node','scripts/check_mocap_preview.mjs',str(viewer),str(count),'physical','33,34,36,38','end'],check=True)


if __name__=='__main__':main()
