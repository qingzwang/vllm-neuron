#!/bin/bash
# Two chips, data parallel: one server per chip (logical cores 0-3 and 4-7, ports 8001/8002)
# and a least-busy proxy on port 8000. Usage: serve_dp2.sh <model dir>
# Logs: serve_8001.log, serve_8002.log, lb.log in the current directory.
set -e
MODEL=${1:?usage: serve_dp2.sh <model dir>}
DIR=$(cd "$(dirname "$0")" && pwd)
NEURON_VISIBLE_DEVICES=0-3 setsid nohup "$DIR/serve.sh" "$MODEL" 8001 > serve_8001.log 2>&1 &
NEURON_VISIBLE_DEVICES=4-7 setsid nohup "$DIR/serve.sh" "$MODEL" 8002 > serve_8002.log 2>&1 &
for port in 8001 8002; do
  until curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null; do sleep 30; done
  echo "server $port ready"
done
exec python "$DIR/lb.py" 8000 8001 8002 > lb.log 2>&1
