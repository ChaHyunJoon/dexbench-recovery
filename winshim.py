"""Windows compatibility shim for manifold-sdk.

manifold-sdk imports the Unix-only `resource` module at import time, inside its
Isaac Sim simulator code (manifold/benchmark/simulators/isaacsim.py). Serving a
policy never runs that code, so on Windows we register a stub module before
`manifold` is imported. Import this module first: `import winshim` must come
before `import manifold`.
"""

from __future__ import annotations

import sys
import types

if sys.platform == "win32" and "resource" not in sys.modules:
    _stub = types.ModuleType("resource")
    _stub.RLIMIT_NOFILE = 7
    _stub.RLIMIT_CORE = 4
    _stub.RLIM_INFINITY = -1
    _stub.getrlimit = lambda _which: (-1, -1)
    _stub.setrlimit = lambda _which, _limits: None
    sys.modules["resource"] = _stub
