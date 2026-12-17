import json
import pathlib
import re
import sys

log_path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\Jacob\.polystrata_bench\parity_long_ours.log")
poly_path = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else r"C:\Users\Jacob\.polystrata_bench\parity_long_poly.json")
log = log_path.read_text(encoding="utf-8", errors="replace")
ours = [[int(x) for x in m.split(",") if x] for m in re.findall(r"ALL_DFLASH2_IDS:([0-9,]+)", log)]
if not ours:
    ours = [[int(x) for x in m.split(",") if x] for m in re.findall(r"ALL_NOSPEC_IDS:([0-9,]+)", log)]
poly = json.load(open(poly_path, encoding="utf-8"))
print("ours prompt count/lens:", len(ours), [len(x) for x in ours])
print("poly prompt count/lens:", len(poly["results"]), [len(r["tokens"]) for r in poly["results"]])
ok = True
for i, (a, r) in enumerate(zip(ours, poly["results"])):
    b = r["tokens"]
    n = min(len(a), len(b))
    diff = next((k for k in range(n) if a[k] != b[k]), None)
    same = a == b
    if not same:
        ok = False
    print(f"prompt{i} in={r['prompt_tokens']} len ours={len(a)} poly={len(b)} match={same} first_diff={diff}")
    if diff is not None:
        print("  ours:", a[max(0, diff - 3):diff + 5])
        print("  poly:", b[max(0, diff - 3):diff + 5])
    print("  first16 equal:", a[:16] == b[:16], "last8 ours:", a[-8:], "poly:", b[-8:])
print("ALL_1TO1:", ok and len(ours) == len(poly["results"]))
