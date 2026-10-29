#!/usr/bin/env python3
"""Build the proposal variants and refresh a local PDF preview when sources change."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "paper" / "proposal"
BUILD = ROOT / "build" / "proposal"
PDF_DIR = ROOT / "paper" / "pdf"
DOCUMENTS = {"jeonghoon": "jeonghoon.tex", "jihye": "main.tex", "jihye_review": "jihye_review.tex"}
STATUS = {"building": False, "documents": {}}
LOCK = threading.Lock()
STOP = threading.Event()

PREVIEW = """<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DynaLite · Proposal preview</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#e8edf2;color:#142337;font:15px system-ui,sans-serif}
header{min-height:70px;display:flex;align-items:center;flex-wrap:wrap;gap:14px;padding:14px 22px;background:#fff;border-bottom:1px solid #d6dfe9}
strong{margin-right:12px}button,a{font:inherit}button{border:1px solid #c8d3df;border-radius:7px;padding:7px 12px;background:#fff;cursor:pointer}
button[aria-pressed=true]{background:#142337;color:#fff}a{color:#285b87;text-decoration:none}#status{color:#4b6075;font-size:13px}
#review-legend{font-size:13px;color:#4b6075}.deleted{color:#bd2424;text-decoration:line-through}.added{color:#205cc5}
iframe{display:block;width:100%;height:calc(100vh - 105px);border:0}#error{margin:0;background:#fff0eb;color:#8c2f16;padding:10px 22px;white-space:pre-wrap;max-height:180px;overflow:auto}
footer{height:35px;padding:8px 22px;font-size:12px;color:#506476}a:focus-visible,button:focus-visible{outline:3px solid #d98c21;outline-offset:3px}
</style>
<header><strong>DynaLite / 제출본</strong><button data-person="jeonghoon" aria-pressed="true">정훈 제출본</button><button data-person="jihye" aria-pressed="false">지혜님 수정 추천본</button><button data-person="jihye_review" aria-pressed="false">지혜님 변경 표시본</button><a id="pdf-link" href="/pdf?person=jeonghoon" target="_blank" rel="noopener">PDF 열기 ↗</a><a href="/plan" target="_blank" rel="noopener">연구 계획 ↗</a><span id="status" role="status">컴파일 상태 확인 중</span><span id="review-legend" hidden>삭제: <span class="deleted">빨간 취소선</span> · 추가: <span class="added">파란색</span> · 이름/학과 정정은 변경 표시 제외</span></header>
<pre id="error" hidden></pre><iframe id="pdf" title="제출본 PDF"></iframe>
<footer>paper/proposal/의 TeX·Bib 파일 저장 → 자동 컴파일 → PDF 갱신</footer>
<script>
let person='jeonghoon',shown='',latest=null;
const pdf=document.querySelector('#pdf'),status=document.querySelector('#status'),error=document.querySelector('#error');
function render(){
 document.querySelector('#review-legend').hidden=person!=='jihye_review';
 if(!latest)return;
 const doc=latest.documents[person]||{};
 document.querySelector('#pdf-link').href='/pdf?person='+person;
 status.textContent=latest.building?'컴파일 중…':doc.error?'컴파일 오류 · 마지막 정상 PDF 유지':doc.version?'최신 PDF · 저장 시 자동 갱신':'첫 컴파일 대기 중';
 error.hidden=!doc.error;error.textContent=doc.error||'';
 const key=person+':'+doc.version;
 if(doc.version&&shown!==key){pdf.src='/pdf?person='+person+'&v='+doc.version+'#view=FitH';shown=key;}
 if(!doc.version){pdf.removeAttribute('src');shown='';}
}
document.querySelectorAll('button[data-person]').forEach(button=>button.onclick=()=>{
 person=button.dataset.person;
 document.querySelectorAll('button[data-person]').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
 render();
});
async function poll(){try{const response=await fetch('/status',{cache:'no-store'});if(!response.ok)throw new Error();latest=await response.json();render();}catch(e){status.textContent='미리보기 서버 연결 끊김';}finally{setTimeout(poll,2000);}}
poll();
</script></html>"""


def find_compiler():
    configured = os.environ.get("TECTONIC")
    candidates = [configured] if configured else [shutil.which("tectonic"), ROOT / ".tools" / "tectonic"]
    for candidate in candidates:
        if candidate:
            executable = Path(candidate).expanduser().resolve()
            if executable.is_file() and os.access(executable, os.X_OK):
                return executable
    raise SystemExit("Tectonic을 찾지 못했습니다. PATH에 설치하거나 TECTONIC=/path/to/tectonic을 지정하세요.")


def fingerprint():
    digest = hashlib.sha256()
    for path in sorted(SOURCE.rglob("*")):
        if path.is_file() and path.suffix in {".tex", ".bib", ".sty", ".bst", ".cls"}:
            digest.update(str(path.relative_to(SOURCE)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def build(compiler):
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    with LOCK:
        STATUS["building"] = True
    success = True
    try:
        for person, filename in DOCUMENTS.items():
            target = BUILD / person
            target.mkdir(parents=True, exist_ok=True)
            pdf = PDF_DIR / f"{person}.pdf"
            stem = Path(filename).stem
            error = ""
            with tempfile.TemporaryDirectory(prefix=".compile-", dir=BUILD) as temporary:
                try:
                    result = subprocess.run(
                        [str(compiler), filename, "--outdir", temporary, "--keep-logs"],
                        cwd=SOURCE, capture_output=True, text=True, timeout=180,
                    )
                    output = result.stdout + result.stderr
                    (target / "compile.log").write_text(output)
                    generated = Path(temporary) / f"{stem}.pdf"
                    if result.returncode != 0 or not generated.exists() or "BibTeX issued errors" in output:
                        error = output[-5000:] or f"Compiler exited with code {result.returncode}"
                    else:
                        os.replace(generated, pdf)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    error = str(exc)
                    (target / "compile.log").write_text(error)
            with LOCK:
                STATUS["documents"][person] = {
                    "version": str(pdf.stat().st_mtime_ns) if pdf.exists() else None,
                    "error": error,
                }
            success = success and not error
            print(f"{person}: {'ERROR (see build/proposal/' + person + '/compile.log)' if error else 'PDF updated'}", flush=True)
    finally:
        with LOCK:
            STATUS["building"] = False
    return success


def watch(compiler):
    previous = None
    while not STOP.is_set():
        try:
            current = fingerprint()
            if current != previous:
                # Wait for saves to settle; edits during a build trigger the next build.
                if STOP.wait(0.4):
                    return
                if fingerprint() != current:
                    continue
                build(compiler)
                previous = current
        except OSError as exc:
            # Editors may replace a file atomically between discovery and reading.
            print(f"Source read/build retry: {exc}", flush=True)
        STOP.wait(0.8)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            self.send_payload(PREVIEW.encode(), "text/html; charset=utf-8")
        elif url.path == "/status":
            with LOCK:
                payload = json.dumps(STATUS, ensure_ascii=False).encode()
            self.send_payload(payload, "application/json; charset=utf-8")
        elif url.path == "/plan":
            self.send_file(ROOT / "docs" / "research-plan.html", "text/html; charset=utf-8")
        elif url.path == "/research-plan.md":
            self.send_file(ROOT / "docs" / "research-plan.md", "text/plain; charset=utf-8")
        elif url.path == "/pdf":
            person = parse_qs(url.query).get("person", ["jeonghoon"])[0]
            if person not in DOCUMENTS:
                self.send_error(404)
                return
            self.send_file(PDF_DIR / f"{person}.pdf", "application/pdf")
        else:
            self.send_error(404)

    def send_file(self, path, mime):
        if not path.is_file():
            self.send_error(404, "File is not ready")
            return
        self.send_payload(path.read_bytes(), mime, path.name if mime == "application/pdf" else None)

    def send_payload(self, payload, mime, filename=None):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        if filename:
            self.send_header("Content-Disposition", f'inline; filename="{filename}"')
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Build all PDF variants once and exit")
    parser.add_argument("--port", type=int, default=8765, help="Loopback preview port (default: 8765)")
    args = parser.parse_args()
    compiler = find_compiler()
    if args.once:
        raise SystemExit(0 if build(compiler) else 1)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"DynaLite preview: http://127.0.0.1:{server.server_port}", flush=True)
    threading.Thread(target=watch, args=(compiler,), daemon=True).start()
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        STOP.set()
        server.server_close()


if __name__ == "__main__":
    main()
