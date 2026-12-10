# Dev server for proto-webgpu with Cache-Control: no-store (Chrome otherwise keeps stale ES modules).
# Usage: python3 proto-webgpu/serve.py 8766 proto-webgpu
import http.server, sys, functools
class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()
    def log_message(self, *a): pass
port, d = int(sys.argv[1]), sys.argv[2]
http.server.ThreadingHTTPServer(('', port), functools.partial(H, directory=d)).serve_forever()
