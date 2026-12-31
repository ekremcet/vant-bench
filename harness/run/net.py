"""Topology, shaper, relays, and packet counters of one lane of the transport harness.

    user side                                      agent side
    pub ──────── sh ──────── relay ──────── sub
    10.88.1.1   .1.2|.2.1   .2.2|.3.2      10.88.3.1

- ``pub``: the client (speaker, and listener of the downlink).
- ``sh``: the shaper. It routes IP packets. All impairments are here: delay, loss, bursts,
  jitter, the rate limit, and the bottleneck queue.
- ``relay``: the MOQT relays (two processes, one port each). It also routes IP packets,
  thus the WebSocket and WebRTC arms cross the same shaper on their way to ``sub``.
- ``sub``: the server (the agent). The hop from the relay to the server has no impairment.

A role is one network namespace. ``mode="netns"``: all roles are on this host, joined by
veth pairs (one kernel clock for all time stamps). ``mode="hosts"``: each role is on the
host that the hosts file names, joined by WireGuard tunnels; a command for a role on a
different host goes through ssh. Several lanes can run at the same time: lane ``N`` has
the namespaces ``vbN-*``.

Shaper elements (all in ``sh``):
- netem on an IFB device at the ingress of each interface: the delay, the random loss, and
  the jitter of each direction. The forward direction is from ``pub`` to ``relay``.
- Burst loss: ``outage.py`` sets the loss of the two netem elements to 100 % during each
  outage of a seeded two-state schedule in time.
- TBF on the egress to the relay: the rate limit of the uplink, with a byte FIFO (tail
  drop) or fq_codel as its queue. The rate counts IP bytes.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from pathlib import Path

ROOT = Path(os.environ.get("VB_ROOT", "/opt/vant-bench"))
REPO = ROOT / "repo"
MOQ = Path("/opt/moq")  # builds of the relays; read only
MOQX = MOQ / "src/moqx/build/default/moqx"
MOQTAIL = MOQ / "src/moqtail/target/release/relay"
CERTS = MOQ / "certs"
VOICEBENCH = ROOT / "build/target/release/voicebench"

ADDR = {
    "pub": "10.88.1.1", "sh_up": "10.88.1.2", "sh_down": "10.88.2.1",
    "relay_up": "10.88.2.2", "relay_down": "10.88.3.2", "sub": "10.88.3.1",
}
IF_UP, IF_DOWN = "eth-up", "eth-down"  # eth-up is on the side of the publisher
IFB_FWD, IFB_REV = "ifb-fwd", "ifb-rev"
RELAY_PORT = {"moqx": 4433, "moqtail": 4434}
RELAY_PATH = "/moq-relay"
ROLES = ("pub", "sh", "relay", "sub")
TBF_BURST = 1600
NETEM_LIMIT = 20000
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=15",
       "-o", "ControlMaster=auto", "-o", "ControlPersist=600"]

MOQX_CONFIG = """\
listeners:
  main:
    udp:
      socket:
        address: "0.0.0.0"
        port: {port}
    tls:
      cert_file: {certs}/cert.pem
      key_file: {certs}/key.pem
      insecure: false
    endpoint: "{path}"
    quic_stack: mvfst
    moqt_versions: [22]
    quic:
      cc_algo: {cc}

service_defaults:
  cache:
    enabled: true
    max_tracks: 400
    # One group for each audio frame: the cache must hold more than the 3 groups of the example file.
    max_groups_per_track: 512
  max_subscription_buffer_kb: 51200

services:
  default:
    match:
      - authority: {{any: true}}
        path: {{exact: "{path}"}}

admin:
  port: 9669
  address: "127.0.0.1"
  plaintext: true
"""

MOQTAIL_CONFIG = """\
bind: '0.0.0.0:{port}'
cert_file: {certs}/cert.pem
key_file: {certs}/key.pem
log_folder: {log_dir}
"""


class Net:
    def __init__(self, lane: int = 0, mode: str = "netns", hosts_file: str | None = None, mtu: int = 1500):
        self.lane = lane
        self.mode = mode
        self.prefix = f"vb{lane}"
        self.mtu = mtu
        self.hosts = json.loads(Path(hosts_file).read_text()) if mode == "hosts" else None
        if self.hosts:
            self.mtu = self.hosts["tunnel_mtu"]

    # ------------------------------------------------------------------ roles
    def ns(self, role: str) -> str:
        return f"{self.prefix}-{role}"

    def host(self, role: str) -> str | None:
        """Address of the host of a role, or None if the role is on this host."""
        if not self.hosts:
            return None
        name = self.hosts["roles"][role]
        return None if name == self.hosts["control"] else self.hosts["hosts"][name]

    def on_host(self, address: str | None, command: list[str], tty: bool = False) -> list[str]:
        if address is None:
            return command
        control = ["-o", f"ControlPath=/run/vb-ssh-{self.prefix}-%r@%h"]
        return [*SSH, *control, *(["-tt"] if tty else []), f"root@{address}", shlex.join(command)]

    def argv(self, role: str, command: list[str], tty: bool = False) -> list[str]:
        return self.on_host(self.host(role), ["ip", "netns", "exec", self.ns(role), *command], tty)

    def run(self, role: str, command: list[str], check: bool = True, **kwargs) -> subprocess.CompletedProcess:
        return subprocess.run(self.argv(role, command), check=check, capture_output=True, text=True, **kwargs)

    def popen(self, role: str, command: list[str], **kwargs) -> subprocess.Popen:
        # A process on a different host runs behind an ssh terminal: it stops with the local ssh.
        return subprocess.Popen(self.argv(role, command, tty=self.host(role) is not None), **kwargs)

    def host_run(self, role: str, command: list[str], check: bool = True, **kwargs) -> subprocess.CompletedProcess:
        """Runs a command on the host of a role, in the main namespace."""
        return subprocess.run(self.on_host(self.host(role), command), check=check, capture_output=True, text=True, **kwargs)

    def write(self, role: str, path: str, text: str) -> None:
        self.host_run(role, ["mkdir", "-p", str(Path(path).parent)])
        subprocess.run(self.on_host(self.host(role), ["tee", path]), input=text, text=True, check=True,
                       stdout=subprocess.DEVNULL)

    def tc(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        return self.run("sh", ["tc", *args], check=check)

    # ------------------------------------------------------------------ topology
    def _links(self) -> list[tuple[str, str, str, str, str, str]]:
        return [
            ("pub", IF_DOWN, ADDR["pub"], "sh", IF_UP, ADDR["sh_up"]),
            ("sh", IF_DOWN, ADDR["sh_down"], "relay", IF_UP, ADDR["relay_up"]),
            ("relay", IF_DOWN, ADDR["relay_down"], "sub", IF_UP, ADDR["sub"]),
        ]

    def _end(self, role: str, temporary: str, name: str, address: str) -> None:
        ns = self.ns(role)
        script = (
            f"ip link set {temporary} netns {ns} && ip -n {ns} link set {temporary} name {name} && "
            f"ip -n {ns} addr add {address}/24 dev {name} && ip -n {ns} link set {name} mtu {self.mtu} up && "
            f"(ip netns exec {ns} ethtool -K {name} gso off tso off gro off tx-udp-segmentation off >/dev/null 2>&1 || true)"
        )
        self.host_run(role, ["bash", "-c", script])

    def up(self) -> None:
        self.down()
        for role in ROLES:
            self.host_run(role, ["bash", "-c",
                                 "modprobe -a wireguard ifb sch_netem sch_tbf sch_fq_codel act_mirred cls_matchall "
                                 f"2>/dev/null; ip netns add {self.ns(role)} && ip -n {self.ns(role)} link set lo up"])
        for index, (role_a, if_a, addr_a, role_b, if_b, addr_b) in enumerate(self._links()):
            if self.mode == "netns":
                a, b = f"{self.prefix}l{index}a", f"{self.prefix}l{index}b"
                subprocess.run(["ip", "link", "add", a, "type", "veth", "peer", "name", b], check=True)
                self._end(role_a, a, if_a, addr_a)
                self._end(role_b, b, if_b, addr_b)
            else:
                self._tunnel(index, role_a, if_a, addr_a, role_b, if_b, addr_b)
        self.run("pub", ["ip", "route", "add", "default", "via", ADDR["sh_up"]])
        self.run("sub", ["ip", "route", "add", "default", "via", ADDR["relay_down"]])
        self.run("sh", ["ip", "route", "add", "10.88.3.0/24", "via", ADDR["relay_up"]])
        self.run("relay", ["ip", "route", "add", "10.88.1.0/24", "via", ADDR["sh_down"]])
        for role in ("sh", "relay"):
            self.run(role, ["sysctl", "-q", "-w", "net.ipv4.ip_forward=1"])
        for ifb in (IFB_FWD, IFB_REV):
            self.run("sh", ["ip", "link", "add", ifb, "type", "ifb"])
            self.run("sh", ["ip", "link", "set", ifb, "up"])
        for dev, ifb in ((IF_UP, IFB_FWD), (IF_DOWN, IFB_REV)):
            self.tc("qdisc", "add", "dev", dev, "clsact")
            self.tc("filter", "add", "dev", dev, "ingress", "matchall", "action", "mirred", "egress", "redirect", "dev", ifb)
        self.set_netem("delay 0ms", "delay 0ms", replace=False)
        # Packet counters for each arm (by the port of the client), before any loss.
        for role, device, port in (("pub", IF_DOWN, "sport"), ("relay", IF_UP, "dport")):
            self.run(role, ["nft", "-f", "-"], input=(
                "table inet vb {\n"
                "  set flows { type inet_proto . inet_service; flags dynamic; size 4096; counter; }\n"
                "  chain post {\n"
                "    type filter hook postrouting priority 0;\n"
                f'    oifname "{device}" update @flows {{ meta l4proto . th {port} counter }}\n'
                "  }\n"
                "}\n"))

    def _tunnel(self, index: int, role_a: str, if_a: str, addr_a: str, role_b: str, if_b: str, addr_b: str) -> None:
        """One WireGuard tunnel between two roles. The UDP socket stays in the main namespace of each host."""
        base = self.hosts["port_base"] + 20 * self.lane + 2 * index
        ends = ((role_a, if_a, addr_a, base), (role_b, if_b, addr_b, base + 1))
        keys = []
        for role, _, _, port in ends:
            out = self.host_run(role, ["bash", "-c", f"umask 077; mkdir -p /run/vb-wg; wg genkey > /run/vb-wg/{port}.key; "
                                                     f"wg pubkey < /run/vb-wg/{port}.key"])
            keys.append(out.stdout.strip())
        names = self.hosts["hosts"]
        for (role, ifname, address, port), peer_key, (peer_role, _, _, peer_port) in zip(ends, keys[::-1], ends[::-1]):
            peer_host = names[self.hosts["roles"][peer_role]]
            temporary = f"vbwg{port}"
            self.host_run(role, ["bash", "-c",
                                 f"ip link add {temporary} type wireguard && wg set {temporary} private-key /run/vb-wg/{port}.key "
                                 f"listen-port {port} peer '{peer_key}' allowed-ips 0.0.0.0/0 endpoint {peer_host}:{peer_port}"])
            self._end(role, temporary, ifname, address)

    def down(self) -> None:
        for role in ROLES:
            ns = self.ns(role)
            self.host_run(role, ["bash", "-c",
                                 f"ip netns pids {ns} 2>/dev/null | xargs -r kill 2>/dev/null; sleep 0.2; "
                                 f"ip netns pids {ns} 2>/dev/null | xargs -r kill -9 2>/dev/null; "
                                 f"ip netns del {ns} 2>/dev/null; true"], check=False)

    # ------------------------------------------------------------------ shaper
    def set_netem(self, forward: str, reverse: str, replace: bool = True) -> None:
        verb = "replace" if replace else "add"
        for ifb, spec in ((IFB_FWD, forward), (IFB_REV, reverse)):
            self.tc("qdisc", verb, "dev", ifb, "root", "netem", *spec.split(), "limit", str(NETEM_LIMIT))

    def set_rate(self, rate_kbit: int | None, queue: str = "fifo", queue_ms: int = 150) -> str:
        """Rate limit of the forward direction. ``queue``: ``fifo`` (bytes, tail drop), ``pfifo`` (packets,
        tail drop), or ``fq_codel``."""
        self.tc("qdisc", "del", "dev", IF_DOWN, "root", check=False)
        if not rate_kbit:
            return "no rate limit"
        limit = rate_kbit * 1000 // 8 * queue_ms // 1000 if queue.startswith("fifo") else 1_000_000
        if queue == "fifo_mtu":
            # The queue of `tbf ... latency 150ms`: the bytes of the queue time and one burst (a full-size packet).
            limit += TBF_BURST
        # A veth frame has an Ethernet header of 14 bytes; the size table removes it, thus the rate counts IP bytes.
        stab = ["stab", "overhead", "-14", "linklayer", "ethernet"] if self.mode == "netns" else []
        self.tc("qdisc", "add", "dev", IF_DOWN, "root", "handle", "1:", *stab, "tbf", "rate", f"{rate_kbit}kbit",
                "burst", str(TBF_BURST), "limit", str(limit))
        if queue == "fq_codel":
            self.tc("qdisc", "add", "dev", IF_DOWN, "parent", "1:1", "handle", "10:", "fq_codel")
        if queue == "pfifo":
            # A FIFO that counts packets: the queue time of full-size packets (1228 bytes of IP) at the rate.
            packets = max(2, round(rate_kbit * 1000 / 8 * queue_ms / 1000 / 1228))
            self.tc("qdisc", "add", "dev", IF_DOWN, "parent", "1:1", "handle", "10:", "pfifo", "limit", str(packets))
            return f"{rate_kbit} kbit/s, pfifo of {packets} packets ({queue_ms} ms of full-size packets)"
        if queue == "fifo_mtu":
            return f"{rate_kbit} kbit/s, fifo of {limit} bytes ({queue_ms} ms and one full-size packet)"
        return f"{rate_kbit} kbit/s, {queue}" + (f" of {limit} bytes ({queue_ms} ms)" if queue == "fifo" else "")

    def qdisc_stats(self) -> list[dict]:
        out = []
        for dev in (IFB_FWD, IFB_REV, IF_DOWN):
            text = self.tc("-s", "-j", "qdisc", "show", "dev", dev, check=False).stdout
            try:
                out += [dict(q, dev=dev) for q in json.loads(text)]
            except json.JSONDecodeError:
                pass
        return out

    # ------------------------------------------------------------------ counters
    def counters_reset(self) -> None:
        for role in ("pub", "relay"):
            self.run(role, ["nft", "flush", "set", "inet", "vb", "flows"], check=False)

    def counters(self) -> dict[str, dict[str, dict[str, int]]]:
        """IP bytes and packets for each client port: ``up`` = sent by the client, ``down`` = sent to the client."""
        result: dict[str, dict[str, dict[str, int]]] = {"up": {}, "down": {}}
        for role, key in (("pub", "up"), ("relay", "down")):
            text = self.run(role, ["nft", "-j", "list", "set", "inet", "vb", "flows"], check=False).stdout
            try:
                listing = json.loads(text)["nftables"]
            except (json.JSONDecodeError, KeyError):
                continue
            for entry in listing:
                for element in entry.get("set", {}).get("elem", []):
                    item = element.get("elem", {})
                    proto, port = item.get("val", {}).get("concat", [None, None])
                    counter = item.get("counter", {})
                    result[key][f"{proto}:{port}"] = {"packets": counter.get("packets", 0), "bytes": counter.get("bytes", 0)}
        return result

    # ------------------------------------------------------------------ relays
    def run_dir(self, role: str, local: Path) -> str:
        return str(local) if self.host(role) is None else f"{ROOT}/run/{self.prefix}-{role}"

    def start_relays(self, out: Path, names: tuple[str, ...] = ("moqx", "moqtail"),
                     cc: str = "bbr") -> dict[str, subprocess.Popen]:
        directory = self.run_dir("relay", out)
        processes = {}
        for name in names:
            port = RELAY_PORT[name]
            if name == "moqx":
                config = MOQX_CONFIG.format(port=port, certs=CERTS, path=RELAY_PATH, cc=cc)
                command = [str(MOQX), "--config", f"{directory}/moqx.yaml", "--logtostderr"]
            else:
                config = MOQTAIL_CONFIG.format(port=port, certs=CERTS, log_dir=directory)
                command = [str(MOQTAIL), "--config", f"{directory}/moqtail.yaml"]
            self.write("relay", f"{directory}/{name}.yaml", config)
            log = open(out / f"relay-{name}.log", "w")
            processes[name] = self.popen("relay", command, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 15
        waiting = set(names)
        while waiting and time.monotonic() < deadline:
            sockets = self.run("relay", ["ss", "-Huln"], check=False).stdout
            waiting = {n for n in waiting if f":{RELAY_PORT[n]} " not in sockets}
            for name in names:
                if processes[name].poll() is not None:
                    raise RuntimeError(f"relay {name} stopped at start; see {out}/relay-{name}.log")
            time.sleep(0.1)
        if waiting:
            raise RuntimeError(f"relays did not open their ports: {sorted(waiting)}")
        time.sleep(0.3)
        return processes

    @staticmethod
    def stop(process: subprocess.Popen | None) -> None:
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def relay_url(address: str, relay: str) -> str:
    return f"moqt://{address}:{RELAY_PORT[relay]}{RELAY_PATH}"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Lane topology: up, down, status")
    parser.add_argument("action", choices=("up", "down", "status"))
    parser.add_argument("--lanes", type=int, nargs="*", default=[0])
    parser.add_argument("--mode", default="netns")
    parser.add_argument("--hosts", default=str(REPO / "harness/topo/hosts.json"))
    args = parser.parse_args()
    for lane in args.lanes:
        net = Net(lane, args.mode, args.hosts)
        if args.action == "up":
            net.up()
            print(f"lane {lane}: up")
        elif args.action == "down":
            net.down()
            print(f"lane {lane}: down")
        else:
            for role in ROLES:
                print(f"== {net.ns(role)}")
                print(net.run(role, ["ip", "-br", "addr"], check=False).stdout, end="")
