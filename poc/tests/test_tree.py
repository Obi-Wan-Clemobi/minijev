"""tree.py is torch only, and its masks are the ones the packed mode needs."""

import subprocess
import sys

from minijev import tree


def test_tree_does_not_import_transformers():
    code = "import sys, minijev.tree; sys.exit('transformers' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_pack_tree_without_heads_equals_pack():
    a = tree.pack(3, [2, 1])
    b = tree.pack_tree(3, [(0, [2, 1])])
    assert all((x == y).all() for x, y in zip(a, b))


def test_contract_modules_do_not_import_transformers():
    code = "import sys, minijev.engine_api, minijev.prompt, minijev.tree; sys.exit('transformers' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
