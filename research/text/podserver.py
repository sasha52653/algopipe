"""Tiny token-guarded file server for a rented pod: PUT /name saves to /w/name, GET /name returns it."""
import hmac, http.server, os, re
T = os.environ["FILE_TOKEN"]


class H(http.server.BaseHTTPRequestHandler):
    def ok(s): return hmac.compare_digest(s.headers.get("X-Token", ""), T) and re.fullmatch(r"/[A-Za-z0-9_.-]+", s.path)
    def end(s, c, b=b""): s.send_response(c); s.send_header("Content-Length", str(len(b))); s.end_headers(); s.wfile.write(b)
    def do_PUT(s):
        if not s.ok(): return s.end(403)
        open("/w" + s.path, "wb").write(s.rfile.read(int(s.headers["Content-Length"]))); s.end(200, b"saved\n")
    def do_GET(s):
        if not s.ok(): return s.end(403)
        p = "/w" + s.path; s.end(200, open(p, "rb").read()) if os.path.isfile(p) else s.end(404)


http.server.ThreadingHTTPServer(("0.0.0.0", 8000), H).serve_forever()
