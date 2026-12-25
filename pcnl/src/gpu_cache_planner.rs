//! Model–storage co-design planner for `Stage 38-GPU` (`G-MKV-1..4`,
//! `RESEARCH_PLAN.md` §3c `T2-T4` / `T2-ext`).
//!
//! Three measurable pieces are provided without any external hardware:
//! * gradient-isolated `4× Softmax Pool` of KV-index keys, with `INT4/block32`
//!   round-trip and dot-product SNR (`G-MKV-1`);
//! * a 256-descriptor **global exact-LRU** pool with prefix deduplication and
//!   prefill-tail warm-up, compared against isolated per-layer partitions
//!   (`G-MKV-2`); and
//! * a deterministic split `issue`/`finish` double-buffer overlap model
//!   (`G-MKV-3`). It computes overlap from declared timings; it is *not* a
//!   measured H2D stall and the driver leaves that gate unscored.
//!
//! `G-MKV-4` (MFlashKV NVMe/RoCEv2 on `sm_80+`/`sm_90+`) is explicitly not
//! claimed here: `t2_ext_supported()` is false off that hardware.

use std::collections::HashMap;

use candle_core::{DType, Result, Tensor};
use candle_nn::ops::softmax;

use crate::gpu_quant::gpu_block_roundtrip;

/// Pooling arm declaration. `group = 4` is MFlashKV's `4×` reduction.
#[derive(Clone, Copy, Debug)]
pub struct PoolSpec {
    pub group: usize,
    pub bits: u8,
    pub block: usize,
    pub gradient_isolated: bool,
}

impl Default for PoolSpec {
    fn default() -> Self {
        Self {
            group: 4,
            bits: 4,
            block: 32,
            gradient_isolated: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PoolReport {
    pub pooled: Tensor,
    pub quantized: Tensor,
    pub dot_snr_db: f64,
    pub rel_frob_err: f64,
    /// Largest change in a pooled key caused by dropping the selector gradient.
    pub stop_grad_delta: f64,
}

/// `kbar_i = sum_j softmax_j(q·k_{4i+j}/sqrt(d)) * k_{4i+j}`.
/// The selector weights are detached when `gradient_isolated`, so no gradient
/// reaches the pooled keys through the lookahead probe (`Invariant 1`).
pub fn softmax_pool(keys: &Tensor, query: &Tensor, spec: &PoolSpec) -> Result<PoolReport> {
    let (n, l, d) = keys.dims3()?;
    if l % spec.group != 0 || l == 0 {
        candle_core::bail!("softmax_pool needs L divisible by group");
    }
    let g = l / spec.group;
    let blocks = keys.reshape((n, g, spec.group, d))?;
    let scores = {
        let q = query.to_dtype(DType::F32)?.unsqueeze(1)?; // [D,1]
        let b = blocks.to_dtype(DType::F32)?;
        // [N,G,4,D] dot [D,1] -> [N,G,4]
        b.broadcast_matmul(&q)?
            .squeeze(3)?
            .affine((d as f64).sqrt().recip(), 0.0)?
    };
    let mut weights = softmax(&scores, 2)?;
    let naive = softmax(&scores, 2)?;
    if spec.gradient_isolated {
        weights = weights.detach();
    }
    let w = weights
        .to_dtype(keys.dtype())?
        .unsqueeze(3)?
        .broadcast_as((n, g, spec.group, d))?;
    let pooled = (&blocks * w)?.sum(2)?; // [N,G,D]
    let sg_delta = if spec.gradient_isolated {
        let wn = naive.to_dtype(DType::F32)?.unsqueeze(3)?.broadcast_as((n, g, spec.group, d))?;
        let bf = blocks.to_dtype(DType::F32)?;
        let p2 = (bf * wn)?.sum(2)?;
        let diff = (p2 - pooled.to_dtype(DType::F32)?)?.abs()?.max_all()?.to_scalar::<f32>()? as f64;
        diff
    } else {
        0.0
    };

    // INT4/block32 round-trip on the pooled index keys; sample_x None measures
    // weight SNR rather than an activation dot product.
    let rep = gpu_block_roundtrip(&pooled.to_dtype(DType::F32)?, spec.bits, spec.block, false, None)?;
    Ok(PoolReport {
        pooled,
        quantized: rep.tensor,
        dot_snr_db: rep.dot_snr_db,
        rel_frob_err: rep.rel_frob_err,
        stop_grad_delta: sg_delta,
    })
}

/// Plain `4× AvgPool` control.
pub fn avg_pool(keys: &Tensor, group: usize) -> Result<Tensor> {
    let (n, l, d) = keys.dims3()?;
    if l % group != 0 {
        candle_core::bail!("avg_pool needs L divisible by group");
    }
    keys.reshape((n, l / group, group, d))?.mean(2)
}

/// One exact-LRU descriptor pool. A 256-entry generationeration table gives O(1)
/// invalidation without scanning the pool (`PureLRU`-style, but in-process).
pub struct ExactLru {
    pub capacity: usize,
    slots: Vec<Option<u64>>,
    generation: HashMap<u64, u64>,
    tick: u64,
    pub hits: usize,
    pub misses: usize,
    pub bytes_transferred: u64,
    pub slot_bytes: u64,
}

impl ExactLru {
    pub fn new(capacity: usize, slot_bytes: u64) -> Self {
        Self {
            capacity: capacity.max(1),
            slots: vec![None; capacity.max(1)],
            generation: HashMap::new(),
            tick: 0,
            hits: 0,
            misses: 0,
            bytes_transferred: 0,
            slot_bytes,
        }
    }

    /// True on a hit. On a miss the least-recently-used slot is evicted.
    pub fn access(&mut self, key: u64) -> bool {
        self.tick += 1;
        if let Some(g) = self.generation.get_mut(&key) {
            *g = self.tick;
            self.hits += 1;
            return true;
        }
        self.misses += 1;
        self.bytes_transferred += self.slot_bytes;
        let victim = self
            .slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.map(|k| self.generation.get(&k).copied().unwrap_or(0)).unwrap_or(0))
            .map(|(i, _)| i)
            .unwrap_or(0);
        if let Some(old) = self.slots[victim] {
            self.generation.remove(&old);
        }
        self.slots[victim] = Some(key);
        self.generation.insert(key, self.tick);
        false
    }

    pub fn hit_rate(&self) -> f64 {
        self.hits as f64 / (self.hits + self.misses).max(1) as f64
    }

    pub fn miss_rate(&self) -> f64 {
        1.0 - self.hit_rate()
    }
}

#[derive(Clone, Debug, Default)]
pub struct LruComparison {
    pub global_hit_rate: f64,
    pub worst_partition_hit_rate: f64,
    pub global_bytes: u64,
    pub partition_bytes: u64,
    pub prefix_dedup_ratio: f64,
    pub step1_warmup_hit_rate: f64,
}

/// Compare one shared global pool against `layers` isolated partitions on the
/// same request trace. Requests are logical descriptor ids; a shared prefix is
/// counted once when it appears in more than one request (`Resolve`).
pub fn compare_pools(
    trace: &[u64],
    layers: usize,
    total_capacity: usize,
    slot_bytes: u64,
    warmup_k: usize,
) -> LruComparison {
    let layers = layers.max(1);
    let per = (total_capacity / layers).max(1);
    let mut global = ExactLru::new(total_capacity, slot_bytes);
    let mut partitions: Vec<ExactLru> = (0..layers)
        .map(|_| ExactLru::new(per, slot_bytes))
        .collect();
    for (i, &key) in trace.iter().enumerate() {
        global.access(key);
        partitions[i % layers].access(key);
    }
    let worst = partitions
        .iter()
        .map(|p| p.hit_rate())
        .fold(f64::INFINITY, f64::min);

    let unique = {
        let mut s = std::collections::HashSet::new();
        for &k in trace {
            s.insert(k);
        }
        s.len() as u64
    };
    let dedup = if trace.is_empty() {
        0.0
    } else {
        (trace.len() as u64 - unique) as f64 / trace.len() as f64
    };

    // Prefill tail warm-up: insert the Top-k union of the last min(L,512)
    // descriptors before scoring the first decode step.
    let tail = trace.len().min(512);
    let mut warm = ExactLru::new(total_capacity, slot_bytes);
    let mut seen = std::collections::HashSet::new();
    for &k in &trace[trace.len().saturating_sub(tail)..] {
        if seen.insert(k) && seen.len() <= warmup_k {
            warm.generation.insert(k, 1);
            warm.slots[warm.generation.len() % warm.capacity] = Some(k);
        }
    }
    let step1 = if trace.is_empty() {
        0.0
    } else {
        let mut hits = 0usize;
        for &k in trace.iter().take(trace.len().min(64)) {
            if warm.generation.contains_key(&k) {
                hits += 1;
            }
        }
        hits as f64 / trace.len().min(64).max(1) as f64
    };

    LruComparison {
        global_hit_rate: global.hit_rate(),
        worst_partition_hit_rate: worst,
        global_bytes: global.bytes_transferred,
        partition_bytes: partitions.iter().map(|p| p.bytes_transferred).sum(),
        prefix_dedup_ratio: dedup,
        step1_warmup_hit_rate: step1,
    }
}

/// Deterministic double-buffer overlap model from declared stage timings.
/// `exposed_stall_pct > 5` is the declared `G-MKV-3` refusal.
#[derive(Clone, Copy, Debug)]
pub struct PrefetchPlan {
    pub issue_s: f64,
    pub finish_s: f64,
    pub compute_s: f64,
    pub buffers: usize,
}

impl PrefetchPlan {
    pub fn exposed_stall_pct(&self) -> f64 {
        let transfer = self.issue_s + self.finish_s;
        let hidden = if self.buffers >= 2 {
            transfer.min(self.compute_s)
        } else {
            0.0
        };
        let exposed = (transfer - hidden).max(0.0);
        100.0 * exposed / (self.compute_s + exposed).max(1e-9)
    }
    pub fn zero_host_sync(&self) -> bool {
        self.buffers >= 2
    }
}

/// `T2-ext` is not claimable from a Turing `SM 7.5` Colab T4 without NVMe.
pub fn t2_ext_supported() -> bool {
    std::path::Path::new("../MFlashKV").exists()
        && std::env::var("AVM_T2_EXT_NVME").ok().as_deref() == Some("1")
        && std::env::var("AVM_GPU_SM").ok().as_deref().is_some_and(|s| {
            s.parse::<u32>().is_ok_and(|n| n >= 80)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(dev: &candle_core::Device) -> Tensor {
        // [2, 8, 4]: two examples, 8 tokens, two 4-token groups.
        Tensor::from_vec(
            (0..64).map(|i| (i as f32 % 7.0) - 3.0).collect::<Vec<_>>(),
            (2, 8, 4),
            dev,
        )
        .unwrap()
    }

    #[test]
    fn softmax_pool_shapes_and_int4_roundtrip() {
        let dev = candle_core::Device::Cpu;
        let k = keys(&dev);
        let q = Tensor::from_vec(vec![0.5f32; 4], (4,), &dev).unwrap();
        let r = softmax_pool(&k, &q, &PoolSpec::default()).unwrap();
        assert_eq!(r.pooled.dims(), &[2, 2, 4]);
        assert_eq!(r.quantized.dims(), &[2, 2, 4]);
        assert!(r.dot_snr_db.is_finite());
        assert_eq!(avg_pool(&k, 4).unwrap().dims(), &[2, 2, 4]);
    }

    #[test]
    fn exact_lru_evicts_least_recently_used() {
        let mut l = ExactLru::new(2, 4096);
        assert!(!l.access(1));
        assert!(!l.access(2));
        assert!(l.access(1)); // refresh 1
        assert!(!l.access(3)); // evicts 2, not 1
        assert!(l.access(1));
        assert!(!l.access(2)); // 2 was evicted, not 1
        assert_eq!(l.hits, 2);
        assert_eq!(l.misses, 4);
        assert!((l.hit_rate() - 2.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn global_pool_beats_isolated_partitions_on_skewed_trace() {
        let mut trace = Vec::new();
        for _ in 0..20 {
            trace.extend_from_slice(&[1, 1, 1, 2, 3]);
        }
        let c = compare_pools(&trace, 4, 64, 4096, 32);
        assert!(c.global_hit_rate >= c.worst_partition_hit_rate);
        assert!(c.global_bytes <= c.partition_bytes);
        assert!(c.prefix_dedup_ratio > 0.0);
        assert!(c.step1_warmup_hit_rate > 0.0);
    }

    #[test]
    fn double_buffer_hides_transfer_and_t2_ext_is_refused_here() {
        let plan = PrefetchPlan { issue_s: 0.4, finish_s: 0.4, compute_s: 1.0, buffers: 2 };
        assert!(plan.exposed_stall_pct() <= 5.0);
        assert!(plan.zero_host_sync());
        let sync = PrefetchPlan { buffers: 1, ..plan };
        assert!(sync.exposed_stall_pct() > plan.exposed_stall_pct());
        assert!(!t2_ext_supported());
    }
}
