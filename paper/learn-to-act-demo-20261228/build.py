"""Build the standalone offline page from the packaged data. No raw archives needed."""
from pathlib import Path
import hashlib
import json

DIR = Path(__file__).resolve().parent


def build():
    raw = (DIR / "data.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "2878aadfdaa7ec7760d216ae832da8886f882287b908bb2f18c9b73b74fde782":
        raise ValueError("Data snapshot differs from the reviewed release")
    data = json.dumps(json.loads(raw),ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    template = (DIR / "page.in").read_text(encoding="utf-8")
    template = template.replace("@@GRAPH@@", (DIR / "decision.svg").read_text(encoding="utf-8"))
    script = (DIR / "app.js").read_text(encoding="utf-8")
    html = template.replace("@@DATA@@",data) + script + "\n</script>\n</html>\n"
    (DIR / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    build()
