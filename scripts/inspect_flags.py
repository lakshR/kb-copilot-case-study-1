import sys
sys.path.insert(0, "src")
from kbcopilot.pipeline import Copilot
from kbcopilot.evaluation import load_golden
cp = Copilot(gen="llm", log=False)
n = 0
for g in load_golden("all"):
    if not g["answerable"]: continue
    r = cp.answer(g["query"], g["role"], version="v2")
    for f in r["validation"].get("flagged_unsupported", []):
        n += 1
        cid = f["line"].split("[")[-1].rstrip("]. ")
        print(f"\n{g['qid']} support={f['support']}\n LINE: {f['line'][:230]}")
        c = next((c for c in cp.index.chunks if c["chunk_id"] == cid), None)
        print(" CITED CHUNK:", (c["text"][:230].replace("\n", " | ") if c else "??"))
print("\nflagged lines:", n)
