#!/usr/bin/env bash
# Runs every test_* function of tests/test_opd.py directly (pytest is not required).
cd "$(dirname "$0")/.."
python - <<'PY'
import importlib.util, sys, traceback
spec = importlib.util.spec_from_file_location("test_opd", "tests/test_opd.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
failed = 0
for name in [n for n in dir(mod) if n.startswith("test_")]:
    try:
        getattr(mod, name)(); print("PASS", name)
    except Exception:
        failed += 1; print("FAIL", name); traceback.print_exc()
print(f"{failed} failed"); sys.exit(1 if failed else 0)
PY
