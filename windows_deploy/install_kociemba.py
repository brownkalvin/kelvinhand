"""Build a pure-Python wheel from the official kociemba source package."""
from pathlib import Path
import re
import subprocess
import sys
import tarfile

root = Path(__file__).resolve().parent
build = root / "logs" / "kociemba_build"
build.mkdir(exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "-d", str(build),
                "kociemba==1.2.1"], cwd=root, check=True)
archive = build / "kociemba-1.2.1.tar.gz"
with tarfile.open(archive) as source:
    source.extractall(build, filter="data")
src = build / "kociemba-1.2.1"
setup = src / "setup.py"
text = setup.read_text(encoding="utf-8")
text, count = re.subn(r"(?m)^\s*cffi_modules\s*=\s*\[[^\]]*\],\s*$", "", text)
if count != 1:
    raise RuntimeError("The package setup does not have the expected CFFI extension declaration")
setup.write_text(text, encoding="utf-8")
subprocess.run([sys.executable, "-m", "pip", "install", str(src)], cwd=root, check=True)
