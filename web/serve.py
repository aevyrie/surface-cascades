#!/usr/bin/env python3
"""Serve the repository root (cwd) on 127.0.0.1:<port> with Cache-Control: no-cache, so a rebuilt page/pkg is always revalidated
(plain http.server lets the browser reuse stale files heuristically)."""
import functools, http.server, sys

class NoCache(http.server.SimpleHTTPRequestHandler):
    # web/index.html reads scene files relative to itself (data-asset-base="."), as in the staged site, where assets/
    # sits beside the page; here they are the repository's assets/
    def translate_path(self, path):
        if path.startswith("/web/assets/"):
            path = path[len("/web"):]
        return super().translate_path(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(NoCache, directory=".")).serve_forever()
