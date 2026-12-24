"""Read-only, per-tunnel gallery on server loopback. Exit on SSH stdin EOF."""

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, unquote
from functools import partial
import sys, threading, re
from sorbonne.paths import ROOT

BASE = (ROOT / "viewer/public").resolve()


class Static(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def list_directory(self, path):
        self.send_error(404)

    def end_headers(self):
        self.send_header(
            "Cache-Control",
            "private, max-age=3600" if self.path.endswith((".webp", ".jpg", ".png")) else "no-store",
        )
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def send_head(self):
        path = unquote(urlsplit(self.path).path)
        if not path.startswith(self.server.prefix):
            self.send_error(404)
            return
        file = path[len(self.server.prefix) :] or "index.html"
        if not re.fullmatch("[a-zA-Z0-9._/-]+", file) or ".." in file or file.startswith("/"):
            self.send_error(404)
            return
        item = (BASE / file).resolve()
        if (
            BASE not in item.parents
            or not item.is_file()
            or item.suffix
            not in (".html", ".css", ".js", ".webp", ".jpg", ".png", ".csv", ".json", ".svg", ".ico")
        ):
            self.send_error(404)
            return
        self.path = "/" + file
        return super().send_head()

    def copyfile(self, *args):
        try:
            return super().copyfile(*args)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    key = sys.stdin.readline().strip()
    if not re.fullmatch("[0-9a-f]{40}", key):
        raise SystemExit("Missing session key")
    if not (BASE / "atlas.json").is_file():
        raise SystemExit("Gallery needs tools.site")
    server = ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), partial(Static, directory=str(BASE)))
    server.prefix = "/" + key + "/"
    print("SORBONNE_READY", flush=True)

    def life():
        try:
            sys.stdin.buffer.read()
        finally:
            server.shutdown()

    threading.Thread(target=life, daemon=True).start()
    try:
        server.serve_forever(poll_interval=0.33)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
