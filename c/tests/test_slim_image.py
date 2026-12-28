"""The slim container image (docker/Dockerfile.slim) carries the launcher and only the modules serving needs: coli
must start from exactly those files, without colibri launch, connect or update, which it leaves out."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

C_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(C_DIR)


class SlimImage(unittest.TestCase):
    def test_coli_starts_from_the_slim_image_s_files(self):
        with open(os.path.join(REPO, "docker", "Dockerfile.slim"), encoding="utf-8") as f:
            docker = f.read()
        line = re.search(r"(?m)^COPY (c/coli [^\n]*) \./$", docker)
        self.assertIsNotNone(line, "the slim image's COPY of the launcher and its modules")
        with tempfile.TemporaryDirectory() as app:
            for path in line.group(1).split():
                shutil.copy(os.path.join(REPO, path), app)
            shutil.copytree(os.path.join(C_DIR, "tools"), os.path.join(app, "tools"))
            r = subprocess.run([sys.executable, "-I", os.path.join(app, "coli"), "--help"],
                               capture_output=True, text=True, timeout=120, cwd=app)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertIn("serve", r.stdout)
        self.assertNotIn("ModuleNotFoundError", r.stderr)


if __name__ == "__main__":
    unittest.main()
