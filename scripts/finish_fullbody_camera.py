"""Refresh only presentation code and verify long-run fixed-camera visibility."""
import subprocess
import sys

subprocess.run([sys.executable, '-u', '-B', '-m', 'scripts.refresh_three_viewer',
                '--output', 'artifacts/three-viewer-fullbody-v2'], check=True)
subprocess.run(['node', 'scripts/check_fullbody_viewer.mjs',
                'artifacts/three-viewer-fullbody-v2'], check=True)
subprocess.run(['node', 'scripts/check_fullbody_review.mjs'], check=True)
