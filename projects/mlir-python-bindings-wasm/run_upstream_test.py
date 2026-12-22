#  Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
#  See https://llvm.org/LICENSE.txt for license information.
#  SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#  Copyright (c) 2026.

"""Run an upstream MLIR python test file, dropping named top-level tests.

    python run_upstream_test.py <test.py> [<test_name> ...]

Upstream test files run every test at import time through a `@run` decorator,
so a single test can't be deselected from outside. This removes the named
top-level functions from the AST and runs the rest as `__main__`.

Only use this for tests that cannot work under Pyodide (e.g. ones that start
threads); anything else should be fixed, not skipped.
"""

import ast
import os
import sys


def main():
    path, *skip = sys.argv[1:]
    with open(path) as f:
        tree = ast.parse(f.read(), filename=path)

    kept = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in skip:
            print(f"SKIPPED: {node.name}", flush=True)
            skip.remove(node.name)
            continue
        kept.append(node)
    if skip:
        sys.exit(f"error: no top-level test(s) {skip} in {path}")
    tree.body = kept

    # Mirror `python <path>`: the test's own directory comes first on sys.path.
    sys.path[0] = os.path.dirname(os.path.abspath(path))
    sys.argv = [path]
    exec(
        compile(tree, path, "exec"), {"__name__": "__main__", "__file__": path}
    )


if __name__ == "__main__":
    main()
