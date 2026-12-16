import argparse
import http.server
import os
import webbrowser

PORT = 8080
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_DIR = os.path.join(PROJECT_ROOT, "web")


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)


class ReusableThreadingServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Yerel web onizleme sunucusu (web/)")
    parser.add_argument("--port", type=int, default=PORT, help="Dinlenecek port (varsayilan: 8080)")
    parser.add_argument("--no-browser", action="store_true", help="Tarayiciyi otomatik acma")
    args = parser.parse_args()

    with ReusableThreadingServer(("127.0.0.1", args.port), Handler) as httpd:
        url = f"http://localhost:{args.port}"
        print(f"Web onizleme sunucusu calisiyor ({WEB_DIR}): {url}", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        httpd.serve_forever()
