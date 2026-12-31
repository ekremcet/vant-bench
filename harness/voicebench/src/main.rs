//! voicebench: voice payloads on real network carriers, with one record for each frame.
//!
//!   voicebench run JOB.json
//!       Runs all arms of one endpoint (the client or the server of a run). Each arm has
//!       its own thread, its own event loop, and its own sockets. The process prints one
//!       JSON line for each arm.
//!   voicebench probe-send BIND TO PPS START_NS DURATION_S [BYTES]
//!   voicebench probe-recv BIND OUT END_NS
//!       UDP probe for the calibration of the network profiles.
//!
//! Carriers: WebSocket on TCP (`ws.rs`), WebRTC DTLS-SRTP (`rtc.rs`), MOQT draft-22
//! through a relay (`moq.rs`). The payloads come from a pack file (`util.rs`).

mod arm;
mod carrier;
mod moq;
mod probe;
mod rtc;
mod util;
mod ws;

use anyhow::{Context, Result, bail};
use std::sync::Arc;

fn run(job_path: &str) -> Result<bool> {
  let text = std::fs::read_to_string(job_path).with_context(|| format!("read {job_path}"))?;
  let job: Arc<util::Job> = Arc::new(serde_json::from_str(&text).context("job file")?);
  std::fs::create_dir_all(&job.out_dir)?;
  let mut threads = Vec::new();
  for spec in job.arms.iter().cloned() {
    let job = job.clone();
    threads.push(
      std::thread::Builder::new()
        .name(spec.name.clone())
        .spawn(move || {
          let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
          runtime.block_on(arm::run_arm(&job, &spec))
        })?,
    );
  }
  let mut ok = true;
  for thread in threads {
    match thread.join() {
      Ok(summary) => {
        ok &= summary.error.is_none();
        println!("{}", serde_json::to_string(&summary)?);
      }
      Err(_) => {
        ok = false;
        println!("{{\"error\":\"an arm thread stopped with a panic\"}}");
      }
    }
  }
  Ok(ok)
}

fn main() -> Result<()> {
  let args: Vec<String> = std::env::args().collect();
  match args.get(1).map(String::as_str) {
    Some("run") if args.len() == 3 => {
      if !run(&args[2])? {
        std::process::exit(1);
      }
      Ok(())
    }
    Some("probe-send") if args.len() >= 7 => probe::send(
      &args[2],
      &args[3],
      args[4].parse()?,
      args[5].parse()?,
      args[6].parse()?,
      args.get(7).map_or(Ok(32), |s| s.parse())?,
    ),
    Some("probe-recv") if args.len() == 5 => probe::recv(&args[2], &args[3], args[4].parse()?),
    Some("check-config") if args.len() == 3 => {
      let text = std::fs::read_to_string(&args[2]).with_context(|| format!("read {}", args[2]))?;
      let job: util::Job = serde_json::from_str(&text).context("job file")?;
      for spec in &job.arms {
        if spec.carrier == "moq" {
          let url = util::resolve_relay_url(spec, &job.role, &job.mode)?;
          println!("{}: relay={url} hops={}", spec.name, spec.relay_chain.len().max(1));
        } else {
          println!(
            "{}: carrier={} switches={} adaptive={} steering={} dynamic_rtp={} xr_ms={} nack_ms={}",
            spec.name,
            spec.carrier,
            spec.switch_schedule.len(),
            spec.adaptive.is_some(),
            spec.steering.as_ref().map_or("none", |s| s.kind.as_str()),
            spec.dynamic_rtp,
            spec.xr_interval_ms,
            spec.nack.as_ref().map_or(0, |n| n.deadline_ms)
          );
        }
      }
      Ok(())
    }
    Some("version") => {
      println!("voicebench {}", env!("CARGO_PKG_VERSION"));
      Ok(())
    }
    _ => bail!("usage: voicebench run JOB.json | probe-send BIND TO PPS START_NS DURATION_S [BYTES] | probe-recv BIND OUT END_NS"),
  }
}
