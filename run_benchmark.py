from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
results = []

for name in ("run-1", "run-2", "run-3"):
    script = root / name / "line_counter.py"
    loc = len(script.read_text().splitlines())
    start = time.perf_counter()
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    elapsed_ms = (time.perf_counter() - start) * 1000
    results.append((name, loc, elapsed_ms, result.returncode, result.stderr))

print("| Run | LOC | Time (ms) | Status |")
print("|---|---:|---:|---|")
for name, loc, elapsed, code, _ in results:
    print(f"| {name} | {loc} | {elapsed:.2f} | {'PASS' if code == 0 else f'FAIL ({code})'} |")

for name, _, _, code, stderr in results:
    if code != 0 and stderr:
        print(f"\n{ name } stderr:\n{stderr}", file=sys.stderr)

sys.exit(any(code != 0 for _, _, _, code, _ in results))