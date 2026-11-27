import json
import shutil
import subprocess
from pathlib import Path

import pytest

NB = Path(__file__).resolve().parent.parent / "notebooks" / "eval_all_versions.ipynb"


@pytest.mark.skipif(shutil.which("bash") is None or not NB.exists(), reason="needs bash and the notebook")
def test_every_cell_parses(tmp_path):
    for i, c in enumerate(json.loads(NB.read_text())["cells"]):
        src = "".join(c["source"])
        if c["cell_type"] != "code":
            continue
        if src.startswith("%%bash"):
            f = tmp_path / f"c{i}.sh"
            f.write_text("\n".join(src.splitlines()[1:]) + "\n")
            r = subprocess.run(["bash", "-n", str(f)], capture_output=True, text=True)
            assert r.returncode == 0, (i, r.stderr)
        else:
            compile(src, f"cell{i}", "exec")
