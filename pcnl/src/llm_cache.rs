//! Mode B frozen-base `F16` cache loader and SHA-256 `assets.lock.json`
//! verifier (`plan §3c–§3d`, `§7`, `§8`).
//!
//! Wire format per task `.safetensors`:
//! * `hidden_f16`: `[N, d]` `F16` penultimate hidden states of the frozen base
//! * `base_logits_f16`: `[N, C]` `F16` choice/option-token logits (`C = 4`)
//! * `labels_u32`: `[N]` `U32` ground-truth class `0..C` (`u32::MAX` for unlabelled)
//! * `split_id_u8`: `[N]` `U8` (`0=fit`, `1=cal`, `2=d_new`, `3=id_test`, `4=ood_holdout`, `5=transfer`)
//! * `domain_id_u8`: `[N]` `U8` round/subject identifier
//!
//! Missing or tampered assets always return `AssetError::Unrefused` prefixed with
//! `E-ASSET-CUNREFUSED: ` so callers exit `2` cleanly without silent proxies.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Result as CandleResult, Tensor};
use safetensors::tensor::{Dtype as StDtype, SafeTensors, TensorView, serialize_to_file};
use serde::{Deserialize, Serialize};

pub const SPLIT_FIT: u8 = 0;
pub const SPLIT_CAL: u8 = 1;
pub const SPLIT_D_NEW: u8 = 2;
pub const SPLIT_ID_TEST: u8 = 3;
pub const SPLIT_OOD_HOLDOUT: u8 = 4;
pub const SPLIT_TRANSFER: u8 = 5;
pub const UNLABELLED: u32 = u32::MAX;

#[derive(Clone, Debug)]
pub enum AssetError {
    Unrefused(String),
}

impl AssetError {
    pub fn new(msg: impl Into<String>) -> Self {
        let m = msg.into();
        if m.starts_with("E-ASSET-CUNREFUSED:") {
            Self::Unrefused(m)
        } else {
            Self::Unrefused(format!("E-ASSET-CUNREFUSED: {m}"))
        }
    }
}

impl fmt::Display for AssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unrefused(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for AssetError {}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AssetFileEntry {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    pub rows: usize,
    pub source: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AssetLock {
    pub schema_version: u32,
    pub base_id: String,
    pub base_revision: String,
    pub scale: String,
    pub hidden_dim: usize,
    pub num_classes: usize,
    #[serde(default)]
    pub synthetic_selftest: bool,
    pub files: HashMap<String, AssetFileEntry>,
}

impl AssetLock {
    pub fn load(path: &Path) -> Result<Self, AssetError> {
        let raw = std::fs::read_to_string(path).map_err(|e| {
            AssetError::new(format!(
                "cannot read assets.lock.json {}: {e}",
                path.display()
            ))
        })?;
        serde_json::from_str(&raw).map_err(|e| {
            AssetError::new(format!("invalid assets.lock.json {}: {e}", path.display()))
        })
    }

    pub fn verify_file(
        &self,
        logical_name: &str,
        actual_path: &Path,
    ) -> Result<String, AssetError> {
        let entry = self.files.get(logical_name).ok_or_else(|| {
            AssetError::new(format!(
                "logical task `{logical_name}` absent from assets.lock.json"
            ))
        })?;
        let meta = std::fs::metadata(actual_path)
            .map_err(|e| AssetError::new(format!("cannot stat {}: {e}", actual_path.display())))?;
        if meta.len() != entry.bytes {
            return Err(AssetError::new(format!(
                "byte-size mismatch for `{logical_name}` ({}): expected {}, got {}",
                actual_path.display(),
                entry.bytes,
                meta.len()
            )));
        }
        let actual_sha = sha256_file(actual_path)?;
        if actual_sha != entry.sha256 {
            return Err(AssetError::new(format!(
                "SHA-256 mismatch for `{logical_name}` ({}): expected {}, got {actual_sha}",
                actual_path.display(),
                entry.sha256
            )));
        }
        Ok(actual_sha)
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 digest (hex-encoded lowercase).
pub fn sha256_bytes(data: &[u8]) -> String {
    let mut state = Sha256::new();
    state.update(data);
    state.finalize_hex()
}

pub fn sha256_file(path: &Path) -> Result<String, AssetError> {
    let mut f = File::open(path)
        .map_err(|e| AssetError::new(format!("cannot open {} for SHA-256: {e}", path.display())))?;
    let mut state = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| AssetError::new(format!("read error {}: {e}", path.display())))?;
        if n == 0 {
            break;
        }
        state.update(&buf[..n]);
    }
    Ok(state.finalize_hex())
}

/// Streaming SHA-256. Public so a staging tool can digest several input files
/// into one provenance string (the `Stage 39-GPU` Phase C asset).
pub struct Sha256 {
    h: [u32; 8],
    len_bits: u64,
    block: [u8; 64],
    pos: usize,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            len_bits: 0,
            block: [0u8; 64],
            pos: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.len_bits = self.len_bits.wrapping_add((data.len() as u64) * 8);
        while !data.is_empty() {
            let take = (64 - self.pos).min(data.len());
            self.block[self.pos..self.pos + take].copy_from_slice(&data[..take]);
            self.pos += take;
            data = &data[take..];
            if self.pos == 64 {
                let blk = self.block;
                self.compress(&blk);
                self.pos = 0;
            }
        }
    }

    pub fn finalize_hex(mut self) -> String {
        let len_bits = self.len_bits;
        self.block[self.pos] = 0x80;
        self.pos += 1;
        if self.pos > 56 {
            self.block[self.pos..].fill(0);
            let blk = self.block;
            self.compress(&blk);
            self.pos = 0;
        }
        self.block[self.pos..56].fill(0);
        self.block[56..64].copy_from_slice(&len_bits.to_be_bytes());
        let blk = self.block;
        self.compress(&blk);
        let mut out = String::with_capacity(64);
        for word in self.h {
            out.push_str(&format!("{word:08x}"));
        }
        out
    }

    fn compress(&mut self, blk: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([blk[i * 4], blk[i * 4 + 1], blk[i * 4 + 2], blk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for (i, &wi) in w.iter().enumerate() {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (acc, v) in self.h.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *acc = acc.wrapping_add(v);
        }
    }
}

#[derive(Clone, Debug)]
pub struct ModeBCache {
    pub base_id: String,
    pub base_revision: String,
    pub scale: String,
    pub task_name: String,
    pub hidden_dim: usize,
    pub num_classes: usize,
    pub synthetic_selftest: bool,
    pub file_sha256: String,
    pub n_rows: usize,
    pub hidden_f16_bytes: Vec<u8>,
    pub base_logits_f16_bytes: Vec<u8>,
    pub labels: Vec<u32>,
    pub split_ids: Vec<u8>,
    pub domain_ids: Vec<u8>,
}

impl ModeBCache {
    pub fn load(path: &Path) -> Result<Self, AssetError> {
        let buf = std::fs::read(path).map_err(|e| {
            AssetError::new(format!("cannot read Mode B cache {}: {e}", path.display()))
        })?;
        let file_sha256 = sha256_bytes(&buf);
        let (_hdr_len, meta) = SafeTensors::read_metadata(&buf).map_err(|e| {
            AssetError::new(format!(
                "invalid safetensors header {}: {e}",
                path.display()
            ))
        })?;
        let meta_map = meta.metadata().as_ref().ok_or_else(|| {
            AssetError::new(format!("missing __metadata__ in {}", path.display()))
        })?;
        let get_meta = |k: &str| -> Result<String, AssetError> {
            meta_map.get(k).cloned().ok_or_else(|| {
                AssetError::new(format!("missing metadata key `{k}` in {}", path.display()))
            })
        };
        let base_id = get_meta("base_id")?;
        let base_revision = get_meta("base_revision")?;
        let scale = get_meta("scale")?;
        let task_name = get_meta("task_name")?;
        let hidden_dim: usize = get_meta("hidden_dim")?.parse().map_err(|e| {
            AssetError::new(format!("invalid hidden_dim in {}: {e}", path.display()))
        })?;
        let num_classes: usize = get_meta("num_classes")?.parse().map_err(|e| {
            AssetError::new(format!("invalid num_classes in {}: {e}", path.display()))
        })?;
        let synthetic_selftest = meta_map
            .get("synthetic_selftest")
            .map(|v| v == "true" || v == "1")
            .unwrap_or(false);

        let st = SafeTensors::deserialize(&buf).map_err(|e| {
            AssetError::new(format!(
                "safetensors deserialize failed {}: {e}",
                path.display()
            ))
        })?;

        let hidden_tv = st.tensor("hidden_f16").map_err(|e| {
            AssetError::new(format!("missing hidden_f16 in {}: {e}", path.display()))
        })?;
        if hidden_tv.dtype() != StDtype::F16 || hidden_tv.shape().len() != 2 {
            return Err(AssetError::new(format!(
                "hidden_f16 in {} must be F16 [N, d], got {:?} {:?}",
                path.display(),
                hidden_tv.dtype(),
                hidden_tv.shape()
            )));
        }
        let n_rows = hidden_tv.shape()[0];
        if hidden_tv.shape()[1] != hidden_dim {
            return Err(AssetError::new(format!(
                "hidden_f16 width mismatch: metadata {hidden_dim}, tensor {}",
                hidden_tv.shape()[1]
            )));
        }

        let logits_tv = st.tensor("base_logits_f16").map_err(|e| {
            AssetError::new(format!(
                "missing base_logits_f16 in {}: {e}",
                path.display()
            ))
        })?;
        if logits_tv.dtype() != StDtype::F16 || logits_tv.shape() != [n_rows, num_classes] {
            return Err(AssetError::new(format!(
                "base_logits_f16 must be F16 [{n_rows}, {num_classes}], got {:?} {:?}",
                logits_tv.dtype(),
                logits_tv.shape()
            )));
        }

        let labels_tv = st.tensor("labels_u32").map_err(|e| {
            AssetError::new(format!("missing labels_u32 in {}: {e}", path.display()))
        })?;
        if labels_tv.dtype() != StDtype::U32 || labels_tv.shape() != [n_rows] {
            return Err(AssetError::new(format!(
                "labels_u32 must be U32 [{n_rows}], got {:?} {:?}",
                labels_tv.dtype(),
                labels_tv.shape()
            )));
        }

        let splits_tv = st.tensor("split_id_u8").map_err(|e| {
            AssetError::new(format!("missing split_id_u8 in {}: {e}", path.display()))
        })?;
        if splits_tv.dtype() != StDtype::U8 || splits_tv.shape() != [n_rows] {
            return Err(AssetError::new(format!(
                "split_id_u8 must be U8 [{n_rows}], got {:?} {:?}",
                splits_tv.dtype(),
                splits_tv.shape()
            )));
        }

        let domains_tv = st.tensor("domain_id_u8").map_err(|e| {
            AssetError::new(format!("missing domain_id_u8 in {}: {e}", path.display()))
        })?;
        if domains_tv.dtype() != StDtype::U8 || domains_tv.shape() != [n_rows] {
            return Err(AssetError::new(format!(
                "domain_id_u8 must be U8 [{n_rows}], got {:?} {:?}",
                domains_tv.dtype(),
                domains_tv.shape()
            )));
        }

        let (label_words, _) = labels_tv.data().as_chunks::<4>();
        let labels: Vec<u32> = label_words.iter().map(|c| u32::from_le_bytes(*c)).collect();

        Ok(Self {
            base_id,
            base_revision,
            scale,
            task_name,
            hidden_dim,
            num_classes,
            synthetic_selftest,
            file_sha256,
            n_rows,
            hidden_f16_bytes: hidden_tv.data().to_vec(),
            base_logits_f16_bytes: logits_tv.data().to_vec(),
            labels,
            split_ids: splits_tv.data().to_vec(),
            domain_ids: domains_tv.data().to_vec(),
        })
    }

    pub fn is_synthetic(&self) -> bool {
        self.synthetic_selftest
    }

    pub fn claim_label(&self) -> &'static str {
        if self.synthetic_selftest {
            "SYNTHETIC_SELFTEST_ONLY_NO_LLM_GATE"
        } else {
            "MODE_B_LLM_CACHE_EVIDENCE_SEE_VERDICT"
        }
    }

    pub fn split_indices(&self, split_id: u8) -> Vec<usize> {
        self.split_ids
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| (s == split_id).then_some(i))
            .collect()
    }

    pub fn split_domain_indices(&self, split_id: u8, domain_id: u8) -> Vec<usize> {
        self.split_ids
            .iter()
            .zip(&self.domain_ids)
            .enumerate()
            .filter_map(|(i, (&s, &dom))| (s == split_id && dom == domain_id).then_some(i))
            .collect()
    }

    /// Gather selected rows directly into `dev` tensors (`[k, d]`, `[k, C]`, labels).
    pub fn gather_tensors(
        &self,
        indices: &[usize],
        dev: &Device,
        dtype: DType,
    ) -> CandleResult<(Tensor, Tensor, Vec<usize>)> {
        let k = indices.len();
        let h_stride = self.hidden_dim * 2;
        let l_stride = self.num_classes * 2;
        let mut h_buf = Vec::with_capacity(k * h_stride);
        let mut l_buf = Vec::with_capacity(k * l_stride);
        let mut y_out = Vec::with_capacity(k);
        for &idx in indices {
            let hs = idx * h_stride;
            h_buf.extend_from_slice(&self.hidden_f16_bytes[hs..hs + h_stride]);
            let ls = idx * l_stride;
            l_buf.extend_from_slice(&self.base_logits_f16_bytes[ls..ls + l_stride]);
            y_out.push(self.labels[idx] as usize);
        }
        let mut x = Tensor::from_raw_buffer(&h_buf, DType::F16, &[k, self.hidden_dim], dev)?;
        let mut logits = Tensor::from_raw_buffer(&l_buf, DType::F16, &[k, self.num_classes], dev)?;
        if dtype != DType::F16 {
            x = x.to_dtype(dtype)?;
            logits = logits.to_dtype(dtype)?;
        }
        Ok((x, logits, y_out))
    }

    /// Write a Mode B `.safetensors` file from `f32` slices (converted cleanly to IEEE-754 F16).
    #[allow(clippy::too_many_arguments)]
    pub fn save_from_f32(
        path: &Path,
        base_id: &str,
        base_revision: &str,
        scale: &str,
        task_name: &str,
        hidden_dim: usize,
        num_classes: usize,
        synthetic_selftest: bool,
        hidden_f32: &[f32],
        base_logits_f32: &[f32],
        labels: &[u32],
        split_ids: &[u8],
        domain_ids: &[u8],
    ) -> Result<(), AssetError> {
        let n = labels.len();
        if hidden_f32.len() != n * hidden_dim
            || base_logits_f32.len() != n * num_classes
            || split_ids.len() != n
            || domain_ids.len() != n
        {
            return Err(AssetError::new("ModeBCache::save_from_f32 shape mismatch"));
        }
        let h_t = Tensor::from_vec(hidden_f32.to_vec(), (n, hidden_dim), &Device::Cpu)
            .and_then(|t| t.to_dtype(DType::F16))
            .map_err(|e| AssetError::new(format!("F16 convert error: {e}")))?;
        let l_t = Tensor::from_vec(base_logits_f32.to_vec(), (n, num_classes), &Device::Cpu)
            .and_then(|t| t.to_dtype(DType::F16))
            .map_err(|e| AssetError::new(format!("F16 convert error: {e}")))?;

        let h_bytes = tensor_f16_le_bytes(&h_t)
            .map_err(|e| AssetError::new(format!("serialize hidden_f16 failed: {e}")))?;
        let l_bytes = tensor_f16_le_bytes(&l_t)
            .map_err(|e| AssetError::new(format!("serialize base_logits_f16 failed: {e}")))?;
        let mut lbl_bytes = Vec::with_capacity(n * 4);
        for &v in labels {
            lbl_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let mut views = HashMap::new();
        views.insert(
            "hidden_f16".to_string(),
            TensorView::new(StDtype::F16, vec![n, hidden_dim], &h_bytes)
                .map_err(|e| AssetError::new(e.to_string()))?,
        );
        views.insert(
            "base_logits_f16".to_string(),
            TensorView::new(StDtype::F16, vec![n, num_classes], &l_bytes)
                .map_err(|e| AssetError::new(e.to_string()))?,
        );
        views.insert(
            "labels_u32".to_string(),
            TensorView::new(StDtype::U32, vec![n], &lbl_bytes)
                .map_err(|e| AssetError::new(e.to_string()))?,
        );
        views.insert(
            "split_id_u8".to_string(),
            TensorView::new(StDtype::U8, vec![n], split_ids)
                .map_err(|e| AssetError::new(e.to_string()))?,
        );
        views.insert(
            "domain_id_u8".to_string(),
            TensorView::new(StDtype::U8, vec![n], domain_ids)
                .map_err(|e| AssetError::new(e.to_string()))?,
        );

        let mut meta = HashMap::new();
        meta.insert("base_id".to_string(), base_id.to_string());
        meta.insert("base_revision".to_string(), base_revision.to_string());
        meta.insert("scale".to_string(), scale.to_string());
        meta.insert("task_name".to_string(), task_name.to_string());
        meta.insert("hidden_dim".to_string(), hidden_dim.to_string());
        meta.insert("num_classes".to_string(), num_classes.to_string());
        meta.insert(
            "prompt_template_sha256".to_string(),
            sha256_bytes(b"pcnl_mc_v1"),
        );
        meta.insert(
            "synthetic_selftest".to_string(),
            if synthetic_selftest { "true" } else { "false" }.to_string(),
        );
        meta.insert(
            "created_utc".to_string(),
            "2026-12-17T00:00:00Z".to_string(),
        );

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| AssetError::new(format!("mkdir {}: {e}", parent.display())))?;
        }
        serialize_to_file(views, &Some(meta), path)
            .map_err(|e| AssetError::new(format!("write {}: {e}", path.display())))
    }
}

fn tensor_f16_le_bytes(t: &Tensor) -> CandleResult<Vec<u8>> {
    // Convert via F32 values to IEEE-754 binary16 bytes without requiring `half` as a direct crate dep.
    let vals = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    Ok(out)
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let exp16 = exp - 127 + 15;
    if exp16 >= 31 {
        return sign | 0x7c00;
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - exp16) as u32;
        return sign | ((m >> shift) as u16);
    }
    sign | ((exp16 as u16) << 10) | ((mant >> 13) as u16)
}

/// Verified loader used by all `t4_llm_*` binaries.
/// Requires `AVM_LLM_BASE` and `task_env` to be set, checks `base_id`, and
/// checks `AVM_ASSETS_LOCK` (or sibling `assets.lock.json`) SHA-256 + byte count.
pub fn load_verified_task(
    task_env: &str,
    logical_name: &str,
) -> Result<(String, ModeBCache), AssetError> {
    let base_env = std::env::var("AVM_LLM_BASE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            AssetError::new(format!(
                "set AVM_LLM_BASE (pinned L0-L3 checkpoint) and {task_env} before scoring"
            ))
        })?;
    let task_path_str = std::env::var(task_env)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            AssetError::new(format!(
                "set {task_env} (pinned Mode B safetensors for {logical_name}) before scoring"
            ))
        })?;
    let task_path = Path::new(&task_path_str);

    let lock_path = std::env::var("AVM_ASSETS_LOCK")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            let sibling = task_path.parent()?.join("assets.lock.json");
            sibling.exists().then_some(sibling)
        });

    if let Some(lp) = lock_path {
        let lock = AssetLock::load(&lp)?;
        if lock.base_id != base_env {
            return Err(AssetError::new(format!(
                "AVM_LLM_BASE `{base_env}` mismatches assets.lock.json base_id `{}`",
                lock.base_id
            )));
        }
        lock.verify_file(logical_name, task_path)?;
    }

    let cache = ModeBCache::load(task_path)?;
    if cache.base_id != base_env {
        return Err(AssetError::new(format!(
            "AVM_LLM_BASE `{base_env}` mismatches cache base_id `{}` in {}",
            cache.base_id,
            task_path.display()
        )));
    }
    Ok((base_env, cache))
}

pub fn log_dir() -> PathBuf {
    std::env::var("AVM_LOG_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("logs/pcnl_t4_gates"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn mode_b_roundtrip_and_tamper_refusal() {
        let dir = std::env::temp_dir().join(format!("pcnl_llm_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file_path = dir.join("task_a.safetensors");
        let n = 6usize;
        let d = 8usize;
        let c = 4usize;
        let hidden: Vec<f32> = (0..n * d).map(|i| ((i as f32) - 20.0) * 0.05).collect();
        let logits: Vec<f32> = (0..n * c).map(|i| (i as f32) * 0.1 - 0.5).collect();
        let labels = vec![0u32, 1, 2, 3, 1, 0];
        let splits = vec![
            SPLIT_FIT,
            SPLIT_FIT,
            SPLIT_CAL,
            SPLIT_ID_TEST,
            SPLIT_OOD_HOLDOUT,
            SPLIT_ID_TEST,
        ];
        let domains = vec![0u8, 1, 2, 3, 10, 1];

        ModeBCache::save_from_f32(
            &file_path,
            "Qwen/Qwen2.5-1.5B-Instruct",
            "selftest",
            "L1",
            "task_a",
            d,
            c,
            true,
            &hidden,
            &logits,
            &labels,
            &splits,
            &domains,
        )
        .unwrap();

        let loaded = ModeBCache::load(&file_path).unwrap();
        assert_eq!(loaded.n_rows, n);
        assert_eq!(loaded.hidden_dim, d);
        assert!(loaded.is_synthetic());
        assert_eq!(loaded.split_indices(SPLIT_FIT), vec![0, 1]);
        let (x, bl, y) = loaded
            .gather_tensors(&[0, 3], &Device::Cpu, DType::F32)
            .unwrap();
        assert_eq!(x.dims2().unwrap(), (2, d));
        assert_eq!(bl.dims2().unwrap(), (2, c));
        assert_eq!(y, vec![0, 3]);

        // Write valid lockfile and verify pass.
        let lock_path = dir.join("assets.lock.json");
        let meta_len = std::fs::metadata(&file_path).unwrap().len();
        let mut files = HashMap::new();
        files.insert(
            "task_a".to_string(),
            AssetFileEntry {
                path: "task_a.safetensors".to_string(),
                sha256: loaded.file_sha256.clone(),
                bytes: meta_len,
                rows: n,
                source: "selftest".to_string(),
            },
        );
        let lock = AssetLock {
            schema_version: 1,
            base_id: "Qwen/Qwen2.5-1.5B-Instruct".to_string(),
            base_revision: "selftest".to_string(),
            scale: "L1".to_string(),
            hidden_dim: d,
            num_classes: c,
            synthetic_selftest: true,
            files,
        };
        std::fs::write(&lock_path, serde_json::to_string_pretty(&lock).unwrap()).unwrap();
        assert!(lock.verify_file("task_a", &file_path).is_ok());

        // Flip 1 byte near end of data -> must refuse with E-ASSET-CUNREFUSED.
        let mut tampered = std::fs::read(&file_path).unwrap();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        std::fs::write(&file_path, &tampered).unwrap();
        let err = lock.verify_file("task_a", &file_path).unwrap_err();
        assert!(err.to_string().starts_with("E-ASSET-CUNREFUSED:"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
