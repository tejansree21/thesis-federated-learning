import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))   # the thesis repo root, so `import fedplug` works
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
