# Adding a transport

You have a transport, a relay, or a media server (LiveKit, Pipecat, a WebTransport service, your own MOQT relay),
and you want to know what it does to a voice agent. The benchmark needs one thing from you: **a trace**. A trace
says, for each audio frame, how late it arrived or that it did not arrive. When your trace validates, the same
evaluators that made the results of the paper can score it.

You do not need the Rust harness of the paper, and you do not need a model, for steps 1 to 4.

## The contract

For each arm and each run, on one clock:

- the scheduled capture time of each frame at the sender, and
- the receive time of each frame at the receiver, or "not received".

This is all. The trace stores the difference (the latency) and a `NaN` for a lost frame.
[Architecture](architecture.md#the-trace-schema) has the full schema.

## Step 1: select the cells

A *cell* is one network condition: RTT, profile, and seed. To compare with the paper, use its profiles:

| Profile | How to make it |
|---|---|
| `clean` | Delay only (RTT 20, 66, or 120 ms) |
| `rand_5`, `rand_10` | `tc netem loss random 5%` or `10%`, each direction |
| `burst_10_240ms` | The outage driver `harness/run/outage.py` (a schedule in time). Do not use `tc netem loss gemodel` if your arms have different packet rates; [Architecture](architecture.md#why-tc-netem-loss-gemodel-is-wrong-for-this-comparison) gives the reason. |
| `cap_32kbps` | A rate limit of 32 kbit/s on the uplink |
| `shared_1500kbps_pfifo` | A 1.5 Mbit/s uplink with a competing flow behind a packet FIFO |

Run all arms of a loss cell at the same time on the same path, so that they see the same outages. Run each arm
alone in a rate-limit cell.

## Step 2: log each frame

Send the benchmark audio so scores are comparable across transports: `scripts/download_data.py` fetches the
clips, and `harness/prep/export_payloads.py` and `harness/run/packs.py` build the Opus packets, Mimi tokens, and Haru
latents with their send times.

At the sender, keep the scheduled capture time of each frame (not the time of the socket call: a late sender is
part of the result). At the receiver, log the time at which the frame is available to the application. Use one
clock for the two ends, or correct the offset; the validator gives a warning for a negative latency.

For a codec with a jitter buffer, also log the decision of your buffer for each frame if you can: decoded,
repaired, concealed, or decoded after a hold. This is the `status_<policy>` array.

## Step 3: write the archive

```python
import numpy as np
from vant_bench.schema import FrameTrace, write_manifest, write_run

# One value for each frame: send time, receive time (NaN = not received), clip index.
trace = FrameTrace.from_send_recv(send_ms, recv_ms, clip)

# Optional: the decision of your jitter buffer for each frame (0 decoded ... 4 concealed, 5 decoded after a hold).
late = np.nan_to_num(trace.latency[0], nan=np.inf) - trace.base_ms
trace.status["strict60"] = np.where(late <= 60, 0, 4)

write_run("my_traces", "uplink_loss", "uplink-rtt66-burst_10_240ms-s0",
          rtt_ms=66, profile="burst_10_240ms", seed=0, seconds=672.86,
          traces={"casc.livekit_opus": trace},
          extra_meta={"software": "my-sfu 1.2.3", "counters": {}})
write_manifest("my_traces")
```

Names:

- An arm is `<session>.<arm>` or `<session>.<arm>@<relay>`. Use the session names of the paper when you send its
  audio: `casc` (40 clips for cascaded agents), `casc_short` (8 clips), `fd` and `fd_short` (interruption turns).
- A run of a loss cell is `uplink-rtt<RTT>-<profile>-s<seed>`. A run of a rate-limit cell adds `-<session>.<arm>`.
  With these names, the evaluators of the paper find your runs.
- Put the IP byte counters of each arm in `meta.json` (`counters`) so wire rates include both media and control/feedback traffic.

`examples/custom_transport_trace.py` is a complete example of 50 lines. Run it:

```sh
python examples/custom_transport_trace.py my_traces
```

## Step 4: validate

```sh
vant-bench validate-trace my_traces
```

```
trace archive: my_traces
  runs: 1 (uplink 1)
  sets: uplink_loss 1
  arm names: 2; arms in the largest run: 2
  trace files checked: 2 (2,000 frames)
  errors: 0; warnings: 0
  result: PASS
```

The exit code is 1 if the archive has an error. `--json` gives the report as JSON for a CI job.
Typical errors: `base_ms` is not the smallest latency, an array has another length than `latency_0`, a status value
is outside 0 to 5, a lost frame is `inf` and not `NaN`, or the manifest and `meta.json` do not agree.

## Step 5: score

**Transport metrics** need the trace only:

```python
from vant_bench.schema import FrameTrace
trace = FrameTrace.load("my_traces/runs/uplink_loss/uplink-rtt66-burst_10_240ms-s0/traces/casc.livekit_opus.npz")
trace.delivered()                         # share of the frames that arrived
trace.lost(deadline_ms=240).mean()        # share that a full-duplex consumer with a 240 ms deadline does not get
```

**A first task score** needs no model. The mock recognizer turns the lost frames of each clip into deleted words,
and the mock tool-call model drops each argument whose value is not in the transcript:

```sh
vant-bench score-cascaded --traces my_traces --run uplink_loss/uplink-rtt66-burst_10_240ms-s0 \
    --arm casc.livekit_opus --policy strict60
```

This needs `packs/casc.session.json` in your archive (the clips of the session: index, name, length). The mock
shows the direction of the effect; its numbers are not results.

**Full model scoring** needs the rendered received signals:

1. Put the packs of your arms in `packs/` so `harness/analysis/render.py` can rebuild the received audio,
   tokens, or latents from your trace and payload bytes (Opus arms need `libopus 1.6.1`).
2. Score with your ASR, tool-call LLM, or full-duplex adapter via `vant-bench score-cascaded`,
   `score-fullduplex`, or `score-interruption`.

## What to report

- The delivered share and latency percentiles of each arm in each cell.
- The wire rate in both directions, including control and feedback traffic.
- The receiver jitter-buffer policy alongside transport and codec parameters.
- The task scores, with the number of clips and seeds.
