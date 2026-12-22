"""Least-busy HTTP proxy for data parallel serving: lb.py <listen_port> <backend_port> [...].

Each request goes to the backend with the fewest requests in flight. Streams pass through.
Needs aiohttp (installed with evalscope).
"""
import sys

import aiohttp
from aiohttp import web

PORTS = [int(p) for p in sys.argv[2:]]
inflight = {p: 0 for p in PORTS}
session = None


async def handle(request):
    port = min(PORTS, key=lambda p: inflight[p])
    inflight[port] += 1
    try:
        body = await request.read()
        headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}
        async with session.request(request.method, f"http://127.0.0.1:{port}{request.path_qs}",
                                   data=body, headers=headers) as up:
            resp = web.StreamResponse(status=up.status, headers={
                k: v for k, v in up.headers.items()
                if k.lower() not in ("content-length", "transfer-encoding", "content-encoding")})
            await resp.prepare(request)
            async for chunk in up.content.iter_any():
                await resp.write(chunk)
            await resp.write_eof()
            return resp
    finally:
        inflight[port] -= 1


async def start(app):
    global session
    session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None),
                                    connector=aiohttp.TCPConnector(limit=0))


app = web.Application(client_max_size=64 * 1024 * 1024)
app.on_startup.append(start)
app.router.add_route("*", "/{tail:.*}", handle)
web.run_app(app, host="127.0.0.1", port=int(sys.argv[1]), access_log=None)
