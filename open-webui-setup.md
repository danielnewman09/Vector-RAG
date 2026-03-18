# Open WebUI Setup

Connect Open WebUI to an OpenAI-compatible API server on the LAN (e.g. llama.cpp, vLLM, Ollama in OpenAI mode).

## Prerequisites

- Docker Desktop for macOS installed and running
- Python 3 (ships with macOS)
- A running OpenAI-compatible API server on the LAN

## Configuration

| Variable | Value | Description |
|----------|-------|-------------|
| `REMOTE_HOST` | `10.0.0.17` | LAN IP of the model server |
| `REMOTE_PORT` | `8001` | Port the model server listens on |
| `LOCAL_PORT` | `8001` | Local proxy port (must match what Docker container uses) |
| `WEBUI_PORT` | `3000` | Port to access Open WebUI in the browser |

Update these values as needed in the steps below.

## Why a proxy is needed

Docker Desktop on macOS runs containers inside a Linux VM that cannot directly access LAN addresses. The workaround is a lightweight TCP proxy on the host that the container reaches via `host.docker.internal`.

```
Browser → localhost:3000 → Open WebUI container → host.docker.internal:8001 → proxy → 10.0.0.17:8001
```

## Step 1: Start the TCP proxy

The proxy script is at `proxy_8001.py` in this directory. Run it in the background:

```bash
python3 proxy_8001.py &>/tmp/proxy_8001.log &
echo "Proxy PID: $!"
```

Verify it works:

```bash
curl -s http://localhost:8001/v1/models
```

You should see the model list from your server.

### Making the proxy persistent (optional)

The background process won't survive a reboot. To make it persistent, create a launchd plist:

```bash
cat > ~/Library/LaunchAgents/com.local.proxy8001.plist << 'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.local.proxy8001</string>
    <key>ProgramArguments</key>
    <array>
        <string>/usr/bin/python3</string>
        <string>/Users/danielnewman/dev/UCI/proxy_8001.py</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>/tmp/proxy_8001.log</string>
    <key>StandardErrorPath</key>
    <string>/tmp/proxy_8001.log</string>
</dict>
</plist>
EOF

launchctl load ~/Library/LaunchAgents/com.local.proxy8001.plist
```

To remove it later:

```bash
launchctl unload ~/Library/LaunchAgents/com.local.proxy8001.plist
rm ~/Library/LaunchAgents/com.local.proxy8001.plist
```

## Step 2: Start Open WebUI

```bash
docker run -d \
  --name open-webui \
  --restart always \
  --add-host=host.docker.internal:host-gateway \
  -p 3000:8080 \
  -e OPENAI_API_BASE_URL=http://host.docker.internal:8001/v1 \
  -e OPENAI_API_KEY=sk-unused \
  -e WEBUI_AUTH=false \
  -v open-webui:/app/backend/data \
  ghcr.io/open-webui/open-webui:main
```

Open http://localhost:3000 in your browser. Models should appear automatically.

## Teardown

```bash
# Stop and remove the container
docker stop open-webui && docker rm open-webui

# Remove persisted data (optional — deletes chat history)
docker volume rm open-webui

# Kill the proxy
kill $(pgrep -f proxy_8001.py)
```

## Troubleshooting

**Models don't appear in the UI:**
1. Check proxy is running: `curl http://localhost:8001/v1/models`
2. Check container can reach proxy: `docker exec open-webui curl http://host.docker.internal:8001/v1/models`
3. Check container logs: `docker logs open-webui`
4. Verify connection settings in the UI under Settings → Connections

**Container starts but UI won't load:**
- Give it ~30 seconds on first boot — it initializes a SQLite database.
- Check `docker ps` to confirm the container is healthy.

**Proxy can't reach the model server:**
- Confirm the server is running: `curl http://10.0.0.17:8001/v1/models` from the host
- Check firewall rules on the server machine
