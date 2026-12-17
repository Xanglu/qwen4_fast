import pathlib
from tokenizers import Tokenizer

ROOT = pathlib.Path(r"C:\Users\Jacob\Projects\qwen4-3070")
FILLER = (
    "def process_turn(records, window_ms=250):\n"
    "    total = 0.0\n"
    "    for r in records:\n"
    "        total += float(r.get('latency_ms') or 0.0)\n"
    "    return total / max(1, len(records))\n\n"
    "Long-context agent turns reuse a large cached prompt prefix and append a "
    "fresh suffix of tool output or conversation tokens.\n\n"
)
tok = Tokenizer.from_file(str(pathlib.Path.home() / ".qwen4_fast" / "models" / "tokenizer-compat" / "tokenizer.json"))
unit = tok.encode(FILLER * 200, add_special_tokens=False).ids
lengths = [28048, 57048, 102048]
lines = []
for n in lengths:
    ids = (unit * ((n + len(unit) - 1) // len(unit)))[:n]
    lines.append(",".join(map(str, ids)))
path = ROOT / "build-win" / "longctx_longout_ids.txt"
path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote", path, "lengths", [len(l.split(",")) for l in lines])
