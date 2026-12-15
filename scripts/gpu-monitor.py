#!/usr/bin/env python3
"""gpu-monitor: minimal web UI for NVIDIA GPU, CPU and RAM stats (no dependencies)."""
import json
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8090
QUERY = "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit"

HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>llm-server status</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body { background:#111; color:#ddd; font-family:system-ui,sans-serif; margin:2rem; }
 h1 { font-size:1.2rem; color:#fff; } h2 { font-size:1rem; color:#ccc; margin-top:2rem; }
 table { border-collapse:collapse; width:100%; max-width:900px; table-layout:fixed; }
 th,td { padding:.5rem .75rem; text-align:left; border-bottom:1px solid #333; overflow:hidden; white-space:nowrap; }
 th { color:#888; font-weight:600; font-size:.8rem; text-transform:uppercase; }
 td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; }
 .val { display:inline-block; min-width:9ch; text-align:right; font-variant-numeric:tabular-nums; }
 .bar { background:#333; border-radius:4px; height:10px; width:120px; overflow:hidden; display:inline-block; vertical-align:middle;}
 .bar>div { height:100%; background:#4a9eff; }
 .bar.ram>div { background:#b07aff; }
 .bar.cpu>div { background:#4ec9a3; }
 .temp-ok { color:#6f6; } .temp-warn { color:#fc3; } .temp-hot { color:#f55; font-weight:bold; }
 #err { color:#f55; }
</style></head>
<body><h1>llm-server status</h1><div id="err"></div>

<h2>CPU / RAM</h2>
<table><colgroup><col style="width:9rem"><col style="width:16rem"><col><col style="width:9rem"></colgroup>
<thead><tr><th>Resource</th><th>Usage</th><th></th><th class="num">Detail</th></tr></thead>
<tbody id="hostrows"></tbody></table>

<h2>GPUs</h2>
<table><colgroup><col style="width:3.5rem"><col style="width:11rem"><col><col><col style="width:5.5rem"><col style="width:9rem"></colgroup>
<thead><tr><th>GPU</th><th>Name</th><th>Util</th><th>VRAM</th><th class="num">Temp</th><th class="num">Power</th></tr></thead>
<tbody id="rows"></tbody></table>

<script>
const bar = (cls, pct) => `<span class="bar ${cls}"><div style="width:${Math.max(0, Math.min(100, pct)).toFixed(1)}%"></div></span>`;
async function tick() {
  try {
    const r = await fetch('/stats');
    const j = await r.json();
    if (j.error) throw new Error(j.error);
    document.getElementById('err').textContent = '';
    document.getElementById('hostrows').innerHTML = `
      <tr><td>CPU</td>
          <td>${bar('cpu', j.cpu.usage)}<span class="val">${j.cpu.usage.toFixed(1)}%</span></td>
          <td></td><td class="num">load ${j.cpu.load1.toFixed(2)}</td></tr>
      <tr><td>RAM</td>
          <td>${bar('ram', 100 * j.ram.used_kb / j.ram.total_kb)}<span class="val">${(100 * j.ram.used_kb / j.ram.total_kb).toFixed(1)}%</span></td>
          <td></td><td class="num">${(j.ram.used_kb / 1048576).toFixed(1)} / ${(j.ram.total_kb / 1048576).toFixed(1)} GiB</td></tr>`;
    document.getElementById('rows').innerHTML = j.gpus.map(g => {
      const util = parseInt(g['utilization.gpu']) || 0;
      const memU = parseInt(g['memory.used']) || 0, memT = parseInt(g['memory.total']) || 1;
      const temp = parseInt(g['temperature.gpu']);
      const cls = isNaN(temp) ? '' : temp >= 85 ? 'temp-hot' : temp >= 70 ? 'temp-warn' : 'temp-ok';
      return `<tr>
        <td>${g.index}</td><td>${g.name}</td>
        <td>${bar('', util)}<span class="val">${util}%</span></td>
        <td>${bar('', 100 * memU / memT)}<span class="val">${(memU / 1024).toFixed(2)} / ${(memT / 1024).toFixed(2)} GiB</span></td>
        <td class="num ${cls}"><span class="val">${isNaN(temp) ? 'n/a' : temp + ' ?C'}</span></td>
        <td class="num"><span class="val">${g['power.draw']} / ${g['power.limit']} W</span></td>
      </tr>`;
    }).join('');
  } catch (e) {
    document.getElementById('err').textContent = 'Error: ' + e.message;
  }
}
tick(); setInterval(tick, 1000);
</script></body></html>"""


def _cpu_times():
    with open("/proc/stat") as f:
        vals = [int(x) for x in f.readline().split()[1:]]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    return sum(vals), idle


def _cpu_usage():
    t1, i1 = _cpu_times()
    time.sleep(0.2)
    t2, i2 = _cpu_times()
    dt, di = t2 - t1, i2 - i1
    return 100.0 * (1.0 - di / dt) if dt > 0 else 0.0


def _ram():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            info[k] = int(v.split()[0])
    total = info.get("MemTotal", 0)
    avail = info.get("MemAvailable", info.get("MemFree", 0))
    return {"total_kb": total, "used_kb": total - avail}


def _load1():
    try:
        with open("/proc/loadavg") as f:
            return float(f.read().split()[0])
    except (OSError, ValueError, IndexError):
        return 0.0


def get_stats():
    out = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
        text=True, timeout=5)
    fields = QUERY.split(",")
    gpus = [dict(zip(fields, (v.strip() for v in line.split(","))))
            for line in out.strip().splitlines()]
    return {
        "gpus": gpus,
        "cpu": {"usage": _cpu_usage(), "load1": _load1()},
        "ram": _ram(),
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/stats":
            try:
                body, ctype = json.dumps(get_stats()).encode(), "application/json"
            except Exception as e:  # noqa: BLE001
                body, ctype = json.dumps({"error": str(e)}).encode(), "application/json"
        elif self.path in ("/", "/index.html"):
            body, ctype = HTML.encode(), "text/html; charset=utf-8"
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # keep the journal quiet
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()

