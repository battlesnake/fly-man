"""Verify the final camera correction, video timing, and runtime guard changes."""
import subprocess
import sys

subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], check=True)
subprocess.run(['node', 'scripts/check_three_viewer.mjs'], check=True)
subprocess.run(['node', 'scripts/check_review.mjs', 'artifacts/inspector-walking-candidate'], check=True)
