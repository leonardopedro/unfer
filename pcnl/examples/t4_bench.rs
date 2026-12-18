//! Stage 31 (T1-proxy & L0–L3 width bench): T4 residency, FP16/F32, batched-[M] sweep.
//! `AVM_PCNL_DEVICE=gpu` selects strict CUDA (`Device::new_cuda(0)`); absence is CPU
//! and refuses to claim a GPU gate (`E-GPU-3`). `--scale proxy|L0|L1|L2|L3` selects
//! hidden width `d` (`64`, `896`, `1536`, `2048`, `3584`).

use std::io::Write;
use std::time::Instant;

use candle_core::{DType, Tensor};
use pcnl::device::{stage_device, stage_device_label};
use pcnl::gpu_distill::active_compute_dtype;
use pcnl::gpu_ensemble::StackedAdapters;
use pcnl::gpu_optim::GpuAdam;
use pcnl::llm_cache::log_dir;
use serde_json::json;

fn arg(name: &str, default: &str) -> String {
    let mut it = std::env::args();
    while let Some(a) = it.next() {
        if a == name {
            return it.next().unwrap_or_else(|| default.to_string());
        }
    }
    default.to_string()
}

fn scale_dims(scale: &str) -> (usize, usize, usize, usize) {
    match scale.to_ascii_uppercase().as_str() {
        "L0" => (896, 4, 8, 64),
        "L1" => (1536, 4, 8, 64),
        "L2" => (2048, 4, 8, 64),
        "L3" => (3584, 4, 8, 32),
        _ => (64, 4, 8, 16), // "proxy" default
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dev = stage_device();
    let label = stage_device_label();
    let scale = arg("--scale", "proxy");
    let ms: Vec<usize> = arg("--m", "3,10,32,100")
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let precisions: Vec<String> = arg("--precision", "f32,f16")
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    let steps: usize = arg("--steps", "10").parse().unwrap_or(10);
    let (din, dout, rank, b) = scale_dims(&scale);
    let out = log_dir();
    std::fs::create_dir_all(&out)?;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(out.join("t4_scaling_bench.ndjson"))?;

    let mut rows: Vec<(f64, usize, String, f64)> = Vec::new();
    for prec in &precisions {
        let prefer_f16 = prec == "f16";
        let dtype = active_compute_dtype(dev, prefer_f16);
        for m in &ms {
            let model = StackedAdapters::new(*m, din, dout, rank, 0.02, dev)?;
            let mut oa = GpuAdam::new(&[*m, din, rank], dev, 1e-3)?;
            let mut ob = GpuAdam::new(&[*m, rank, dout], dev, 1e-3)?;
            let x = Tensor::randn(0f32, 1f32, (b, din), dev)?;
            let tgt = Tensor::randn(0f32, 1f32, (*m, b, dout), dev)?;
            let t0 = Instant::now();
            for step in 0..(3 + steps) {
                let y = model.forward_as(&x, dtype)?.to_dtype(DType::F32)?;
                let diff = (y - &tgt)?;
                let loss = diff
                    .sqr()?
                    .sum_all()?
                    .affine(1.0 / (*m * b * dout) as f64, 0.0)?;
                if step >= 3 {
                    let grads = loss.backward()?;
                    oa.step(&model.a, grads.get(&model.a).unwrap())?;
                    ob.step(&model.b, grads.get(&model.b).unwrap())?;
                }
            }
            dev.synchronize()?;
            let secs = t0.elapsed().as_secs_f64();
            let vram = model.delta_bytes()
                + oa.state_bytes()
                + ob.state_bytes()
                + (2 * *m * b * dout * 2) as u64;
            let row = json!({
                "kind": "T4_BENCH_ROW",
                "device": label,
                "scale": scale,
                "din": din,
                "dout": dout,
                "rank": rank,
                "precision_requested": prec,
                "compute_dtype": format!("{dtype:?}"),
                "m": m,
                "m_chunk": 1,
                "b": b,
                "t": 1,
                "seconds": secs,
                "h2d_bytes": 0,
                "d2h_bytes": 0,
                "peak_vram_estimate": vram,
                "steps": steps,
            });
            serde_json::to_writer(&mut file, &row)?;
            writeln!(&mut file)?;
            println!(
                "scale={} prec={}({:?}) m={} secs={:.3} vram~{}MB",
                scale,
                prec,
                dtype,
                m,
                secs,
                vram / (1 << 20)
            );
            rows.push((secs, *m, prec.clone(), vram as f64));
        }
    }

    let base32 = rows.iter().find(|r| r.1 == 32 && r.2 == "f32").map(|r| r.0);
    let m100 = rows
        .iter()
        .find(|r| r.1 == 100 && r.2 == "f32")
        .map(|r| r.0);
    let is_proxy = scale.eq_ignore_ascii_case("proxy");
    let verdict = json!({
        "kind": "T4_BENCH_VERDICT",
        "device": label,
        "scale": scale,
        "din": din,
        "g31a": label == "gpu",
        "g31b_ratio_m100_over_m32": m100.zip(base32).map(|(a, b)| a / b.max(1e-9)),
        "g31c_f16_over_f32_at_m32": rows.iter()
            .find(|r| r.1 == 32 && r.2 == "f16")
            .zip(base32)
            .map(|(f16v, f32b)| f32b / f16v.0.max(1e-9)),
        "g31d_peak_under_14_5gb": rows.iter().all(|r| r.3 < 14.5 * (1u64 << 30) as f64),
        "claim": if is_proxy {
            "T1-proxy only; LLM L0-L3 cells remain open"
        } else if label == "gpu" {
            "T2-T4 width bench measured on GPU"
        } else {
            "E-GPU-3: CPU run closes no GPU gate"
        }
    });
    serde_json::to_writer(&mut file, &verdict)?;
    writeln!(&mut file)?;
    println!("{verdict}");
    if label != "gpu" {
        println!("E-GPU-3: not a GPU run; no GPU gate is claimed");
    }
    Ok(())
}
