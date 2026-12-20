#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Preflight diagnostic for AMD Strix Halo / Gorgon Halo (gfx1151) + dual-USB4 TP=2.
#
# Usage:
#   ./scripts/strix_doctor.sh                         # check this machine
#   ./scripts/strix_doctor.sh --peer 192.168.68.67    # also test LAN reachability to peer
#   ./scripts/strix_doctor.sh --no-peer               # skip USB4 netdev ICMP echo probes
set -euo pipefail

PEER_IP=""
PROBE_USB4_PEER=1
while [ $# -gt 0 ]; do
  case "$1" in
    --peer) PEER_IP="$2"; shift 2 ;;
    --no-peer) PROBE_USB4_PEER=0; shift ;;
    -h|--help)
      sed -n '3,8p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

PASS=0; WARN=0; FAIL=0
ok()   { echo -e "\033[32m[OK]\033[0m   $*"; PASS=$((PASS + 1)); }
warn() { echo -e "\033[33m[WARN]\033[0m $*"; WARN=$((WARN + 1)); }
fail() { echo -e "\033[31m[FAIL]\033[0m $*"; FAIL=$((FAIL + 1)); }

echo "=== vllm-strix preflight check ($(hostname)) ==="

# 1. Kernel version & thunderbolt_stream
KREL=$(uname -r)
KMAJ=$(echo "$KREL" | cut -d. -f1)
KMIN=$(echo "$KREL" | cut -d. -f2 | sed 's/[^0-9].*//')
if [ "$KMAJ" -gt 7 ] || { [ "$KMAJ" -eq 7 ] && [ "$KMIN" -ge 2 ]; }; then
  ok "Kernel $KREL (>= 7.2 mainline thunderbolt_stream supported)"
else
  warn "Kernel $KREL (< 7.2): dual-USB4 TP=2 needs Linux 7.2+ (CONFIG_USB4_STREAM=m); single-node TP=1 still works"
fi

# 2. gfx1151 GPU & /dev/kfd + /dev/dri permissions
GFX=$(grep -h "^gfx_target_version " /sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null | awk '$2 != 0 {print $2; exit}' || true)
if [ "$GFX" = "110501" ]; then
  ok "ROCm KFD detected gfx1151 (Strix / Gorgon Halo)"
elif [ -n "$GFX" ]; then
  warn "ROCm KFD detected gfx_target_version=$GFX (expected 110501 for gfx1151)"
else
  fail "No ROCm KFD GPU detected (/sys/class/kfd missing or amdgpu not loaded)"
fi

if [ -r /dev/kfd ] && [ -w /dev/kfd ]; then
  ok "/dev/kfd is readable & writable by $(id -un)"
else
  fail "/dev/kfd is not accessible by $(id -un) — add user to 'render' & 'video' groups: sudo usermod -aG render,video \$USER"
fi

# 3. Unified memory (GTT / TTM limit vs total RAM)
RAM_KIB=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
RAM_GIB=$((RAM_KIB / 1048576))
GTT_BYTES=$(cat /sys/class/drm/card*/device/mem_info_gtt_total 2>/dev/null | sort -nr | head -n1 || echo 0)
GTT_GIB=$((GTT_BYTES / 1073741824))
TTM_PAGES=$(cat /sys/module/ttm/parameters/pages_limit 2>/dev/null || echo 0)
TTM_GIB=$((TTM_PAGES * 4096 / 1073741824))

# Recommend ~90% of RAM in 4K pages (176 GiB for 192 GiB, 112 GiB for 128 GiB)
REC_GIB=$((RAM_GIB - 12))
[ "$REC_GIB" -lt 64 ] && REC_GIB=$((RAM_GIB * 85 / 100))
REC_PAGES=$((REC_GIB * 262144))

if [ "$GTT_GIB" -ge $((RAM_GIB * 75 / 100)) ]; then
  ok "Unified GPU memory: ${GTT_GIB} GiB GTT usable out of ${RAM_GIB} GiB RAM (ttm.pages_limit=${TTM_PAGES} ~${TTM_GIB} GiB)"
else
  fail "Unified GPU memory capped at ${GTT_GIB} GiB / ${RAM_GIB} GiB RAM (stock Linux 50% TTM limit)!"
  echo "       Fix: add to kernel boot params (GRUB_CMDLINE_LINUX) and reboot:"
  echo "       iommu=pt ttm.pages_limit=${REC_PAGES} ttm.page_pool_size=${REC_PAGES}"
fi

# 4. USB4 /dev/tbstream* devices & permissions
shopt -s nullglob
TBDEVS=(/dev/tbstream[0-9]*)
shopt -u nullglob
if [ "${#TBDEVS[@]}" -ge 4 ]; then
  RW_OK=1
  for d in "${TBDEVS[@]}"; do
    [ -r "$d" ] && [ -w "$d" ] || RW_OK=0
  done
  if [ "$RW_OK" -eq 1 ]; then
    ok "Dual-USB4 streams ready (${#TBDEVS[@]} devices: ${TBDEVS[*]}, rw OK)"
  else
    fail "${#TBDEVS[@]} /dev/tbstream* devices exist but $(id -un) lacks rw access — run: sudo ./scripts/usb4_setup.sh --install-service"
  fi
elif [ "${#TBDEVS[@]}" -ge 2 ]; then
  warn "Only ${#TBDEVS[@]} USB4 streams found (${TBDEVS[*]}): single-cable TP=2 works; plug 2nd USB4 cable for 4-stream speed"
else
  warn "No /dev/tbstream* devices found (fine for single-node TP=1; for dual-USB4 TP=2 run: sudo ./scripts/usb4_setup.sh --install-service)"
fi

# 4a. Physical cable -> /dev/tbstream* topology from configfs (verifies both cables carry streams)
if [ -d /sys/kernel/config/thunderbolt/stream ]; then
  CABLE_SUMMARY=""
  CABLE_COUNT=0
  for cable_dir in /sys/kernel/config/thunderbolt/stream/*; do
    [ -d "$cable_dir" ] || continue
    cname=$(basename "$cable_dir")
    idxs=""
    for ch_dir in "$cable_dir"/*; do
      [ -r "$ch_dir/index" ] || continue
      idx=$(cat "$ch_dir/index" 2>/dev/null || true)
      [ -n "$idx" ] && idxs="${idxs:+$idxs,}tbstream${idx}"
    done
    if [ -n "$idxs" ]; then
      CABLE_COUNT=$((CABLE_COUNT + 1))
      CABLE_SUMMARY="${CABLE_SUMMARY:+$CABLE_SUMMARY; }${cname}=[${idxs}]"
    fi
  done
  if [ "$CABLE_COUNT" -ge 2 ]; then
    ok "USB4 stream cable topology (${CABLE_COUNT} cables): ${CABLE_SUMMARY}"
  elif [ "$CABLE_COUNT" -eq 1 ]; then
    warn "Only 1 physical USB4 cable has active streams: ${CABLE_SUMMARY}"
  fi
fi

# 4b. USB4 thunderbolt* netdev RX error rate (>0.1% WARN) & one-way-dead ARP-without-ICMP check (Kirei #1560)
shopt -s nullglob
TBNETS=(/sys/class/net/thunderbolt*)
shopt -u nullglob
for ndir in "${TBNETS[@]}"; do
  dev=$(basename "$ndir")
  carrier=$(cat "$ndir/carrier" 2>/dev/null || echo 0)
  rx_pkts=$(cat "$ndir/statistics/rx_packets" 2>/dev/null || echo 0)
  rx_errs=$(cat "$ndir/statistics/rx_errors" 2>/dev/null || echo 0)
  rx_drop=$(cat "$ndir/statistics/rx_dropped" 2>/dev/null || echo 0)
  rx_len=$(cat "$ndir/statistics/rx_length_errors" 2>/dev/null || echo 0)
  if [ "$carrier" != "1" ]; then
    warn "USB4 netdev ${dev}: no carrier"
    continue
  fi
  if [ "$rx_pkts" -eq 0 ]; then
    ok "USB4 netdev ${dev}: carrier up (0 frames received yet)"
  elif [ $((rx_errs * 1000)) -gt "$rx_pkts" ]; then
    pct=$(awk -v e="$rx_errs" -v p="$rx_pkts" 'BEGIN { printf "%.2f", (100.0 * e) / p }')
    warn "USB4 netdev ${dev}: ${rx_errs}/${rx_pkts} rx_errors (${pct}% > 0.1%, dropped=${rx_drop}, len_err=${rx_len}) — marginal cable or retimer"
  else
    pct=$(awk -v e="$rx_errs" -v p="$rx_pkts" 'BEGIN { printf "%.3f", (100.0 * e) / p }')
    ok "USB4 netdev ${dev}: ${rx_errs}/${rx_pkts} rx_errors (${pct}%, dropped=${rx_drop}, len_err=${rx_len})"
  fi
  if [ "$PROBE_USB4_PEER" -eq 1 ] && command -v ip >/dev/null 2>&1 && command -v ping >/dev/null 2>&1; then
    while read -r neigh_ip; do
      [ -n "$neigh_ip" ] || continue
      recvd=$(ping -n -q -c 3 -W 1 -I "$dev" "$neigh_ip" 2>/dev/null | awk -F',' '/packets transmitted/ { gsub(/[^0-9]/, "", $2); print $2 }' || echo 0)
      recvd=${recvd:-0}
      if [ "$recvd" -eq 0 ]; then
        fail "USB4 netdev ${dev}: ARP neighbour ${neigh_ip} returned 0/3 echo replies (one-way-dead link — re-seat/reset cable before launch)"
      else
        ok "USB4 netdev ${dev}: ARP neighbour ${neigh_ip} echo ${recvd}/3 OK"
      fi
    done < <(ip -4 neigh show dev "$dev" 2>/dev/null | awk '/\<(REACHABLE|STALE|DELAY|PROBE|PERMANENT)\>/ { print $1 }')
  fi
done

# 4c. USB4 NHI PCI runtime PM check (auto-suspend can trigger mid-run RX CRC errors on AMD v1 NHI)
nhi_auto=()
for nhi in /sys/bus/pci/drivers/thunderbolt/0000:*; do
  [ -f "$nhi/power/control" ] || continue
  pc=$(cat "$nhi/power/control" 2>/dev/null || echo "")
  [ "$pc" != "on" ] && nhi_auto+=("$(basename "$nhi")=$pc")
done
if [ "${#nhi_auto[@]}" -gt 0 ]; then
  warn "USB4 NHI runtime PM is not 'on' (${nhi_auto[*]}) — set power/control=on to avoid mid-run RX CRC errors"
elif [ -d /sys/bus/pci/drivers/thunderbolt ]; then
  ok "USB4 NHI PCI runtime PM disabled (power/control=on)"
fi

# 4d. USB4 physical link mode (usb4 vs legacy tbt) & negotiated link rate (Kirei #1498 usb4_sysfs)
if [ -d /sys/kernel/config/thunderbolt/stream ]; then
  for cable_dir in /sys/kernel/config/thunderbolt/stream/*; do
    [ -d "$cable_dir" ] || continue
    cname=$(basename "$cable_dir")
    xdom=${cname%%.*}
    dom=${xdom%%-*}
    xdir="/sys/bus/thunderbolt/devices/${xdom}"
    rdir="/sys/bus/thunderbolt/devices/${dom}-0"
    rx_spd=$(awk '{print $1}' "$xdir/rx_speed" 2>/dev/null || echo 0)
    rx_ln=$(cat "$xdir/rx_lanes" 2>/dev/null || echo 1)
    tx_spd=$(awk '{print $1}' "$xdir/tx_speed" 2>/dev/null || echo 0)
    tx_ln=$(cat "$xdir/tx_lanes" 2>/dev/null || echo 1)
    rx_g=$(awk -v s="${rx_spd:-0}" -v l="${rx_ln:-1}" 'BEGIN { printf "%.0f", s * l }')
    tx_g=$(awk -v s="${tx_spd:-0}" -v l="${tx_ln:-1}" 'BEGIN { printf "%.0f", s * l }')
    lmode="unknown"
    for up in "$rdir"/usb4_port*; do
      [ -r "$up/link" ] && { lmode=$(cat "$up/link" 2>/dev/null || echo unknown); break; }
    done
    if [ "$lmode" = "tbt" ]; then
      fail "USB4 cable ${xdom}: legacy TBT3 mode (link=tbt, no RS-FEC, rx=${rx_g}G/tx=${tx_g}G) — replug to negotiate native usb4!"
    elif [ "$rx_g" -lt 35 ] || [ "$tx_g" -lt 35 ]; then
      warn "USB4 cable ${xdom}: degraded link rate rx=${rx_g}G / tx=${tx_g}G (link=${lmode}, expected 40G)"
    else
      ok "USB4 cable ${xdom}: link=${lmode}, rx=${rx_g} Gb/s, tx=${tx_g} Gb/s"
    fi
  done
  clx=$(cat /sys/module/thunderbolt/parameters/clx 2>/dev/null || echo unknown)
  if [ "$clx" = "Y" ] || [ "$clx" = "1" ]; then
    warn "thunderbolt.clx=${clx} (USB4 low-power link states enabled; thunderbolt.clx=0 is recommended for lowest jitter)"
  elif [ "$clx" != "unknown" ]; then
    ok "thunderbolt.clx=${clx}"
  fi
fi

# 5. Host firewall status for TCP 29500-29501
if command -v firewall-cmd >/dev/null 2>&1 && systemctl is-active -q firewalld 2>/dev/null; then
  if firewall-cmd --query-port=29500-29501/tcp >/dev/null 2>&1; then
    ok "firewalld active and TCP 29500-29501 is open"
  else
    warn "firewalld active and TCP 29500-29501 may be blocked — run: sudo ./scripts/usb4_setup.sh --install-service"
  fi
elif command -v ufw >/dev/null 2>&1 && ufw status 2>/dev/null | grep -q "Status: active"; then
  if ufw status 2>/dev/null | grep -qE "29500:29501/tcp.*ALLOW"; then
    ok "ufw active and TCP 29500-29501 is open"
  else
    warn "ufw active and TCP 29500-29501 may be blocked — run: sudo ./scripts/usb4_setup.sh --install-service"
  fi
else
  ok "No active firewalld/ufw blocking TCP 29500-29501"
fi

# 6. Container runtime (Docker / Podman)
if command -v docker >/dev/null 2>&1; then
  ok "Docker found ($(docker --version 2>/dev/null | head -n1))"
elif command -v podman >/dev/null 2>&1; then
  ok "Podman found ($(podman --version 2>/dev/null | head -n1))"
else
  warn "Neither docker nor podman found (fine for native venv install; install docker or podman for Docker Compose Quick Start)"
fi

# 7. Optional peer LAN reachability check
if [ -n "$PEER_IP" ]; then
  if ping -c 1 -W 2 "$PEER_IP" >/dev/null 2>&1; then
    NIC=$(ip -o route get "$PEER_IP" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="dev") print $(i+1)}' || true)
    ok "Peer $PEER_IP reachable over LAN (interface: ${NIC:-unknown})"
  else
    fail "Peer $PEER_IP is not reachable via ping"
  fi
fi

echo "=== Summary: ${PASS} passed, ${WARN} warnings, ${FAIL} failed ==="
[ "$FAIL" -eq 0 ]
