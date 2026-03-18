#!/usr/bin/env python3
"""Simple TCP proxy: localhost:8001 -> 10.0.0.17:8001"""
import asyncio
import signal
import sys

REMOTE_HOST = "10.0.0.17"
REMOTE_PORT = 8001
LOCAL_PORT = 8001

async def pipe(reader, writer):
    try:
        while not reader.at_eof():
            data = await reader.read(65536)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except Exception:
        pass
    finally:
        writer.close()

async def handle(local_r, local_w):
    try:
        remote_r, remote_w = await asyncio.open_connection(REMOTE_HOST, REMOTE_PORT)
    except Exception as e:
        print(f"Cannot connect to {REMOTE_HOST}:{REMOTE_PORT}: {e}")
        local_w.close()
        return
    await asyncio.gather(pipe(local_r, remote_w), pipe(remote_r, local_w))

async def main():
    server = await asyncio.start_server(handle, "0.0.0.0", LOCAL_PORT)
    print(f"Proxying 0.0.0.0:{LOCAL_PORT} -> {REMOTE_HOST}:{REMOTE_PORT}")
    async with server:
        await server.serve_forever()

if __name__ == "__main__":
    asyncio.run(main())
