"""Inline core.js and data.json into template.html -> index.html (one self-contained page)."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
t = open(os.path.join(H, "template.html"), encoding="utf-8").read()
core = open(os.path.join(H, "core.js"), encoding="utf-8").read()
data = json.dumps(json.load(open(os.path.join(H, "data.json"))), separators=(",", ":"))
t = t.replace("/*CORE*/", core).replace("/*DATA*/", data)
open(os.path.join(H, "index.html"), "w", encoding="utf-8").write(t)
print("index.html", len(t) // 1024, "kB")
