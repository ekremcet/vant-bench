//! UDP probe for the calibration of the network profiles.
//!
//! The sender emits one packet at each tick of a fixed rate (absolute schedule,
//! `clock_nanosleep`). The receiver writes one record for each packet: seq u32, pad u32,
//! send time u64, receive time u64 (little endian). Loss, burst lengths in time, and the
//! one-way delay come from this record (`harness/analysis/probe.py`).

use crate::util::now_ns;
use anyhow::{Context, Result};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::net::UdpSocket;
use std::time::Duration;

#[cfg(not(target_os = "linux"))]
fn sleep_until(target_ns: u64) {
  // Only for a local check on a system with no `clock_nanosleep` (the harness runs on Linux).
  let now = now_ns();
  if target_ns > now {
    std::thread::sleep(Duration::from_nanos(target_ns - now));
  }
}

#[cfg(target_os = "linux")]
fn sleep_until(target_ns: u64) {
  let ts = libc::timespec {
    tv_sec: (target_ns / 1_000_000_000) as libc::time_t,
    tv_nsec: (target_ns % 1_000_000_000) as libc::c_long,
  };
  // SAFETY: `ts` is a valid timespec; an early return (EINTR) only makes one tick early.
  unsafe { libc::clock_nanosleep(libc::CLOCK_REALTIME, libc::TIMER_ABSTIME, &ts, std::ptr::null_mut()) };
}

pub fn send(bind: &str, to: &str, pps: u64, start_ns: u64, duration_s: f64, size: usize) -> Result<()> {
  let socket = UdpSocket::bind(bind).with_context(|| format!("bind {bind}"))?;
  socket.connect(to)?;
  let count = (duration_s * pps as f64) as u64;
  let mut packet = vec![0u8; size.max(12)];
  for seq in 0..count {
    sleep_until(start_ns + seq * 1_000_000_000 / pps);
    packet[..4].copy_from_slice(&(seq as u32).to_le_bytes());
    packet[4..12].copy_from_slice(&now_ns().to_le_bytes());
    let _ = socket.send(&packet);
  }
  println!("{{\"role\":\"probe-send\",\"packets\":{count}}}");
  Ok(())
}

pub fn recv(bind: &str, out: &str, end_ns: u64) -> Result<()> {
  let socket = UdpSocket::bind(bind).with_context(|| format!("bind {bind}"))?;
  socket.set_read_timeout(Some(Duration::from_millis(200)))?;
  let mut writer = BufWriter::new(File::create(out)?);
  let mut buffer = [0u8; 2048];
  let mut count = 0u64;
  while now_ns() < end_ns {
    let Ok(n) = socket.recv(&mut buffer) else {
      continue;
    };
    let recv_ns = now_ns();
    if n < 12 {
      continue;
    }
    writer.write_all(&buffer[..4])?;
    writer.write_all(&[0u8; 4])?;
    writer.write_all(&buffer[4..12])?;
    writer.write_all(&recv_ns.to_le_bytes())?;
    count += 1;
  }
  writer.flush()?;
  println!("{{\"role\":\"probe-recv\",\"packets\":{count}}}");
  Ok(())
}
