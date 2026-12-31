#!/usr/bin/env bash
# Linux tc/netem shaper for the 3-container vant-bench drop-in testbed.
#
# Profiles (env VANT_BENCH_PROFILE or first argument):
#   clean, rand_10, burst_240ms, cap_32kbps, shared_pfifo,
#   handover_1200ms, two_hop_peering
#
# The shaper sits on both isolated bridge networks (net_sender and
# net_receiver). It forwards JSON frame datagrams from the sender side to the
# receiver side and shapes the egress interface facing the receiver with
# wall-clock timing for burst, handover, and peering schedules.
set -euo pipefail

PROFILE="${VANT_BENCH_PROFILE:-${1:-burst_240ms}}"
FRAME_MS="${VANT_BENCH_FRAME_MS:-20}"
RECEIVER_HOST="${VANT_BENCH_RECEIVER_HOST:-receiver}"
RECEIVER_PORT="${VANT_BENCH_RECEIVER_PORT:-9000}"
LISTEN_PORT="${VANT_BENCH_LISTEN_PORT:-9000}"
SHAPE_SUBNET="${VANT_BENCH_SHAPE_SUBNET:-172.28.1.}"
BURST_MS="${VANT_BENCH_BURST_MS:-240}"
CYCLE_MS="${VANT_BENCH_CYCLE_MS:-2400}"

log() { echo "[shaper] $*" >&2; }

if ! command -v tc >/dev/null 2>&1; then
  log "tc (iproute2) is required; this image must be Linux with NET_ADMIN"
  exit 127
fi

# Pick the interface on the net_receiver bridge subnet.
IFACE="$(ip -o -4 addr show | awk -v net="$SHAPE_SUBNET" '$4 ~ ("^" net) {print $2; exit}')"
if [ -z "${IFACE}" ]; then
  IFACE="${VANT_BENCH_IFACE:-eth1}"
fi
log "profile=${PROFILE} iface=${IFACE} subnet=${SHAPE_SUBNET}"
log "schedule: burst=${BURST_MS}ms cycle=${CYCLE_MS}ms handover=1200ms every 40s (wall clock)"

LOOP_PID=""
RELAY_PID=""

clear_qdisc() {
  tc qdisc del dev "${IFACE}" root 2>/dev/null || true
}

set_netem() {
  # set_netem "<delay>" "<loss>" [limit]
  local delay="$1" loss="$2" limit="${3:-1000}"
  clear_qdisc
  tc qdisc add dev "${IFACE}" root netem delay "${delay}" loss "${loss}" limit "${limit}" 2>/dev/null \
    || tc qdisc replace dev "${IFACE}" root netem delay "${delay}" loss "${loss}" limit "${limit}"
}

burst_loop() {
  # wall-clock 240 ms outage every 2.4 s (10% duty) with a 16 ms path delay.
  local on_s off_s
  on_s="$(awk -v ms="$BURST_MS" 'BEGIN { printf "%.3f", ms/1000.0 }')"
  off_s="$(awk -v c="$CYCLE_MS" -v b="$BURST_MS" 'BEGIN { d=(c-b)/1000.0; if (d < 0) d=0; printf "%.3f", d }')"
  while true; do
    set_netem 16ms 0% || true
    sleep "${off_s}"
    set_netem 16ms 100% || true
    sleep "${on_s}"
  done
}

handover_loop() {
  # 1.2 s blackout at t=40 s, then a 50 ms path delay step; repeat every 40 s.
  set_netem 16ms 0% || true
  while true; do
    sleep 38.8
    log "handover blackout start (wall clock)"
    set_netem 16ms 100% || true
    sleep 1.2
    log "handover blackout end: delay step to 50 ms"
    set_netem 50ms 0% || true
    sleep 38.8
    log "handover second blackout start"
    set_netem 50ms 100% || true
    sleep 1.2
    set_netem 33ms 0% || true
  done
}

apply_profile() {
  clear_qdisc
  case "${PROFILE}" in
    clean)
      log "clean: no qdisc impairment"
      ;;
    rand_10)
      set_netem 16ms "random 10%"
      log "rand_10: netem delay 16ms loss random 10%"
      ;;
    burst_240ms)
      burst_loop &
      LOOP_PID=$!
      log "burst_240ms: wall-clock ${BURST_MS}ms loss-100% bursts every ${CYCLE_MS}ms"
      ;;
    cap_32kbps)
      tc qdisc add dev "${IFACE}" root tbf rate 32kbit burst 1600 latency 400ms 2>/dev/null \
        || tc qdisc replace dev "${IFACE}" root tbf rate 32kbit burst 1600 latency 400ms
      log "cap_32kbps: tbf rate 32kbit burst 1600 latency 400ms"
      ;;
    shared_pfifo)
      # 1500 kbit/s shared uplink with a 23-packet pfifo limit plus queueing delay.
      tc qdisc add dev "${IFACE}" root handle 1: prio bands 3 2>/dev/null || true
      tc qdisc add dev "${IFACE}" parent 1:3 handle 30: netem delay 100ms limit 23 2>/dev/null || true
      tc filter add dev "${IFACE}" protocol ip parent 1:0 prio 3 u32 match u32 0 0 flowid 1:3 2>/dev/null || true
      tc qdisc add dev "${IFACE}" handle 40: tbf rate 1500kbit burst 15000 latency 50ms 2>/dev/null || true
      log "shared_pfifo: 1500 kbit/s tbf + 23-packet pfifo queue with 100ms delay"
      ;;
    handover_1200ms)
      handover_loop &
      LOOP_PID=$!
      log "handover_1200ms: wall-clock 1200ms blackout every 40s with delay step"
      ;;
    two_hop_peering)
      # Combined edge+core hop budget: 8ms edge + 42ms core = 50ms with 10% loss.
      set_netem 50ms "random 10%"
      log "two_hop_peering: 50ms two-hop budget (8ms edge + 42ms core) with 10% loss"
      ;;
    *)
      log "unknown profile '${PROFILE}'; choose clean, rand_10, burst_240ms, cap_32kbps, shared_pfifo, handover_1200ms, two_hop_peering"
      exit 2
      ;;
  esac
}

cleanup() {
  if [ -n "${LOOP_PID}" ]; then
    kill "${LOOP_PID}" 2>/dev/null || true
  fi
  if [ -n "${RELAY_PID}" ]; then
    kill "${RELAY_PID}" 2>/dev/null || true
  fi
  clear_qdisc || true
}
trap cleanup EXIT INT TERM

apply_profile

log "starting JSON frame relay on 0.0.0.0:${LISTEN_PORT} -> ${RECEIVER_HOST}:${RECEIVER_PORT}"
python3 /testbed/frame_bridge.py relay \
  --listen-port "${LISTEN_PORT}" \
  --forward-host "${RECEIVER_HOST}" \
  --forward-port "${RECEIVER_PORT}" &
RELAY_PID=$!
wait "${RELAY_PID}"
