//! R0.6 — the run manifest: the identity a table needs before anything in it
//! can be re-checked.
//!
//! Saving draws is not resumption. A `.safetensors` trajectory fixes the
//! numbers but not the run that made them: two runs at different code
//! revisions, datasets, temperatures or schedules can write the same tensor
//! names. This module writes the missing half beside the draws
//! (`{stem}.manifest.json`), in the plan's order: code revision and dirty-diff
//! identity, model/normalisation version, task and data hashes, anchor hash,
//! seeds, target and temperature, sampler and optimiser configuration, the
//! *evaluated* schedule, the metric/basis record, device/dtype, the warm-up and
//! thinning window, evaluation counts, wall time, peak memory and non-finite
//! events.
//!
//! Two things this module deliberately does **not** claim:
//!
//! * **Exact resumption.** RNG state, loader position and the adapt-warm-up
//!   state are not serialised, so a manifest plus a trajectory lets you audit a
//!   run, not continue it.
//! * **Clean-tree certainty.** A dirty hash identifies the diff that was
//!   *present*, not the binary that *ran*: `cargo` may have used a cached build
//!   from a different tree. The revision is what `git` reports from the crate
//!   directory at capture time.
//!
//! The JSON is written by hand (one flat object, stable key order) so the
//! crate keeps its dependency set and two runs of one configuration produce
//! byte-identical output apart from `created_unix`.

use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

/// FNV-1a 64, incremental — the identity function here, not a security
/// primitive. `new()`/`write()`/`finish()` so a caller can hash a sequence of
/// tensors without concatenating them.
pub struct Fnv(u64);

impl Fnv {
    pub const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    pub const PRIME: u64 = 0x0000_0100_0000_01b3;

    pub fn new() -> Self {
        Fnv(Self::OFFSET)
    }

    pub fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 ^= u64::from(*b);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    pub fn finish(&self) -> u64 {
        self.0
    }
}

impl Default for Fnv {
    fn default() -> Self {
        Self::new()
    }
}

/// One-shot FNV-1a 64.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = Fnv::new();
    h.write(bytes);
    h.finish()
}

/// Which source tree produced the numbers.
///
/// `revision` is `git rev-parse --short=12 HEAD`; `dirty_hash` hashes the
/// `git diff HEAD --binary` output **plus** `git status --porcelain`, so an
/// untracked file changes the identity even though it appears in no diff.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodeId {
    pub revision: String,
    pub dirty_hash: Option<u64>,
    pub dirty_files: usize,
}

impl CodeId {
    /// Capture from `root`. Never fails: outside a repository (or without
    /// `git`) the revision is the literal `"unknown"`, which is a recorded
    /// fact about the run rather than a silently empty field.
    pub fn from_git(root: &Path) -> Self {
        // Only the revision must be non-empty; a clean tree legitimately has an
        // empty `status --porcelain` and an empty `diff`, and those mean "no
        // dirty files", not "not a repository".
        let rev = git(root, &["rev-parse", "--short=12", "HEAD"]).filter(|rev| !rev.is_empty());
        let status = git(root, &["status", "--porcelain"]);
        let diff = git(root, &["diff", "HEAD", "--binary"]);
        match (rev, status, diff) {
            (Some(rev), Some(status), Some(diff)) => {
                let dirty_files = status.lines().filter(|l| !l.trim().is_empty()).count();
                let mut bytes = diff.into_bytes();
                bytes.extend_from_slice(status.as_bytes());
                Self {
                    revision: rev,
                    dirty_hash: (dirty_files > 0).then(|| fnv1a(&bytes)),
                    dirty_files,
                }
            }
            _ => Self {
                revision: "unknown".into(),
                dirty_hash: None,
                dirty_files: 0,
            },
        }
    }

    /// Capture for this crate's own directory — the value a run should record.
    pub fn capture() -> Self {
        Self::from_git(Path::new(env!("CARGO_MANIFEST_DIR")))
    }
}

/// Run `git -C root <args>`; `None` when the command is missing or fails.
///
/// Empty stdout is returned as an empty string: for `status --porcelain` that
/// is a clean tree, which is a fact the manifest should record. Treating it as
/// a failure made every clean checkout — CI's, and any fresh clone — capture
/// `unknown`, which is what broke the workspace test job.
fn git(root: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim_end().to_string())
}

/// The model the manifest describes.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelId {
    pub variant: String,
    pub p: usize,
    pub dtype: String,
    pub device: String,
    /// Which normalisation derivative the forward/backward used —
    /// `NormGrad::Stopped` is a labelled surrogate, not the exact map.
    pub normalization: String,
}

/// Task and data identity. `hash` is a hash of the *materialised* tensors, so
/// a change in sampler draw order shows up even when `seed` does not.
#[derive(Clone, Debug, PartialEq)]
pub struct DataId {
    pub task: String,
    pub k: usize,
    pub n_train: usize,
    pub n_test: usize,
    pub seed: u64,
    pub hash: u64,
    /// Hash of the frozen anchor `θ_A` the adaptation started from.
    pub anchor_hash: Option<u64>,
}

/// The target, stated separately from the kernel. `lambda = 1` is the
/// likelihood target; any other value is a *different* distribution.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetId {
    pub lambda: f64,
    pub prior: String,
    pub anneal_steps: usize,
}

/// Kernel configuration. `beta_floor` is [`crate::sampler::SgPcnlScheduler::BETA_FLOOR`],
/// recorded because it decides which schedule the mobility claim is about.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplerId {
    pub kernel: String,
    pub beta_0: f64,
    pub gamma: f64,
    pub kappa: f64,
    pub beta_floor: f64,
    pub sigma: f64,
    pub steps: usize,
    pub burn: usize,
    pub thin: usize,
    pub chains: usize,
    pub batch_size: usize,
    /// 0 = Robbins–Monro; > 0 = cyclical cosine period.
    pub cyclical_period: usize,
}

/// R0.5 — one stretch of a trace, with its own target and step size.
///
/// `stationary` is the flag that decides whether an ESS/R̂ computed on this
/// stretch is a stationary-chain diagnostic. It is true only when the step
/// size is *identical* at both ends and the likelihood ramp finished before the
/// stretch began; a decaying `β` over the kept window makes it false even when
/// the decay is visually flat.
#[derive(Clone, Debug, PartialEq)]
pub struct Phase {
    pub name: String,
    pub start: usize,
    pub end: usize,
    pub lambda: f64,
    pub beta_start: f64,
    pub beta_end: f64,
    pub stationary: bool,
}

/// R0.5 — where adapt-then-freeze leaves the metric, and which metric it is.
#[derive(Clone, Debug, PartialEq)]
pub struct MetricRecord {
    /// `"isotropic"`, `"diagonal-secant"`, `"installed-diagonal"`, …
    pub kind: String,
    /// Step at which adaptation stopped; `None` when it never started or has
    /// not finished (then `adapting` is true).
    pub freeze_step: Option<usize>,
    pub adapting: bool,
    pub dim: usize,
    pub hash: Option<u64>,
}

impl MetricRecord {
    /// No metric: the isotropic proposal.
    pub fn isotropic() -> Self {
        Self {
            kind: "isotropic".into(),
            freeze_step: None,
            adapting: false,
            dim: 0,
            hash: None,
        }
    }
}

/// Cost and health of the run: what a "per evaluation" or "per second" claim
/// is divided by, and whether anything went non-finite.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkId {
    pub forward_evals: u64,
    pub backward_evals: u64,
    pub wall_seconds: f64,
    /// Peak resident set size (Linux `VmHWM`); `None` where unavailable.
    pub peak_mem_mb: Option<f64>,
    pub nonfinite_events: u64,
}

impl WorkId {
    /// Peak RSS of the current process in MiB, from `/proc/self/status`.
    ///
    /// This is the *process* high-water mark, not the run's: a binary that
    /// runs several stages reports the max over all of them.
    pub fn peak_rss_mb() -> Option<f64> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
        let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kb / 1024.0)
    }
}

/// R15.0 — where a distilled student's supervision came from.
///
/// The pool kind is part of the student's identity because the same shape
/// trained on teacher responses to *train* rows and on teacher responses to
/// unlabeled or synthetic neighbours are different claims; a manifest that
/// records only "distilled" cannot tell the `0.005657`-fidelity fit from a
/// transfer-pool fit that never saw those exact inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferPool {
    /// The labeled train split only.
    Labeled,
    /// Unlabeled domain rows (no labels, target-free).
    Unlabeled,
    /// Convex combinations of train rows with a retained row's label.
    Mixup,
    /// Gaussian-jittered neighbours of train rows.
    Jitter,
    /// A declared mixture of more than one of the above.
    Mixed,
}

impl TransferPool {
    pub fn label(self) -> &'static str {
        match self {
            Self::Labeled => "labeled",
            Self::Unlabeled => "unlabeled",
            Self::Mixup => "mixup",
            Self::Jitter => "jitter",
            Self::Mixed => "mixed",
        }
    }

    pub fn from_label(s: &str) -> Option<Self> {
        match s {
            "labeled" => Some(Self::Labeled),
            "unlabeled" => Some(Self::Unlabeled),
            "mixup" => Some(Self::Mixup),
            "jitter" => Some(Self::Jitter),
            "mixed" => Some(Self::Mixed),
            _ => None,
        }
    }
}

/// R15.0 — how the student was trained. A knee-stopped or SWA student is a
/// different object from one ground to convergence, and neither is the joint
/// mean+log-variance NLL/KL head (`R15.1`); the mode is recorded so two
/// students of one shape are not silently equated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StudentMode {
    /// Fitted to convergence on the transfer pool (R14's behaviour).
    PointFit,
    /// Stopped at the dev slowdown knee.
    KneeStopped,
    /// Knee-stopped, then weight-averaged across the flat floor.
    Swa,
    /// Joint heteroscedastic Gaussian-KL mean + variance head.
    JointNllKl,
}

impl StudentMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::PointFit => "point-fit",
            Self::KneeStopped => "knee-stopped",
            Self::Swa => "swa",
            Self::JointNllKl => "joint-nll-kl",
        }
    }

    pub fn from_label(s: &str) -> Option<Self> {
        match s {
            "point-fit" => Some(Self::PointFit),
            "knee-stopped" => Some(Self::KneeStopped),
            "swa" => Some(Self::Swa),
            "joint-nll-kl" => Some(Self::JointNllKl),
            _ => None,
        }
    }
}

/// Stage 2b of `pcnl/RESEARCH_PLAN.md` — which grid the served artifact uses.
///
/// The artifact is a declared integer grid, never a floating-point format: a
/// vendor format's rounding is a property of a kernel, and a gate that closes on
/// a kernel cannot be re-checked from the record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantizer {
    /// Symmetric round-to-nearest, one scale per block (or per tensor at
    /// `block == 0`).
    BlockInt,
    /// Direction quantized per row on a fixed spherical grid, one radius per row.
    Angular,
}

impl Quantizer {
    pub fn label(self) -> &'static str {
        match self {
            Self::BlockInt => "block-int",
            Self::Angular => "angular",
        }
    }

    pub fn from_label(s: &str) -> Option<Self> {
        match s {
            "block-int" => Some(Self::BlockInt),
            "angular" => Some(Self::Angular),
            _ => None,
        }
    }
}

/// What a served artifact quantizes. Biases are a rounding-error-sized part of
/// the byte count but a first-order part of the function, so the choice is
/// recorded rather than assumed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Injection {
    /// Weight matrices only; biases stay at `f32`.
    WeightsOnly,
    /// Every parameter, weights and biases alike.
    Full,
}

impl Injection {
    pub fn label(self) -> &'static str {
        match self {
            Self::WeightsOnly => "weights-only",
            Self::Full => "full",
        }
    }

    pub fn from_label(s: &str) -> Option<Self> {
        match s {
            "weights-only" => Some(Self::WeightsOnly),
            "full" => Some(Self::Full),
            _ => None,
        }
    }
}

/// The serving block: the five fields that decide what a served number is a
/// measurement *of*.
///
/// `radial_restore` records whether the reconstruction's Frobenius norm was put
/// back to the original after dequantization. In the normalized
/// (`model::Variant::Cosine`) forward that changes the *served* artifact only
/// through the gradient scale, but it changes the artifact bytes, so a manifest
/// that omits it cannot tell the two apart.
#[derive(Clone, Debug, PartialEq)]
pub struct Serving {
    /// Bits per quantized value; `4` and `8` are the declared arms.
    pub bits: u8,
    /// Scale block size; `0` is the per-tensor control.
    pub block: usize,
    pub quantizer: Quantizer,
    pub injection: Injection,
    pub radial_restore: bool,
}

impl Serving {
    pub fn new(
        bits: u8,
        block: usize,
        quantizer: Quantizer,
        injection: Injection,
        radial_restore: bool,
    ) -> Self {
        Self {
            bits,
            block,
            quantizer,
            injection,
            radial_restore,
        }
    }

    /// Human-readable arm label, e.g. `int4/block32/block-int/weights-only/restore`.
    pub fn label(&self) -> String {
        format!(
            "int{}/block{}/{}/{}/{}",
            self.bits,
            self.block,
            self.quantizer.label(),
            self.injection.label(),
            if self.radial_restore {
                "restore"
            } else {
                "discard"
            }
        )
    }

    fn write_identity(&self, h: &mut Fnv) {
        h.write(b"serving/v1");
        h.write(&[self.bits]);
        h.write(&self.block.to_le_bytes());
        h.write(self.quantizer.label().as_bytes());
        h.write(self.injection.label().as_bytes());
        h.write(&[u8::from(self.radial_restore)]);
    }

    fn to_json(&self) -> String {
        obj(&[
            ("bits", self.bits.to_string()),
            ("block", self.block.to_string()),
            ("quantizer", q(self.quantizer.label())),
            ("injection", q(self.injection.label())),
            ("radial_restore", self.radial_restore.to_string()),
        ])
    }

    fn from_json(v: &Json) -> Result<Self, String> {
        let o = v.as_obj("serving")?;
        Ok(Self {
            bits: o.uint("bits")? as u8,
            block: o.uint("block")? as usize,
            quantizer: Quantizer::from_label(o.str("quantizer")?)
                .ok_or_else(|| format!("unknown quantizer {:?}", o.str("quantizer")))?,
            injection: Injection::from_label(o.str("injection")?)
                .ok_or_else(|| format!("unknown injection {:?}", o.str("injection")))?,
            radial_restore: o.bool("radial_restore")?,
        })
    }
}

/// R15.0 — the distillation record: transfer-pool provenance, student shape and
/// training mode, which together decide what a student's test numbers are
/// evidence about.
///
/// `identity()` is the checkable half: it changes whenever the pool kind, pool
/// size, pool seed, student shape, parameter count or training mode changes, so
/// a table entry cannot keep its identity while the experiment behind it moves.
/// It is *not* a substitute for the loss and split record — those stay in
/// [`DataId`] and the caller's own records.
#[derive(Clone, Debug, PartialEq)]
pub struct DistillManifest {
    pub version: u32,
    pub pool: TransferPool,
    pub pool_size: usize,
    /// Seed of the pool generator (mixup/jitter draws, unlabeled sampling).
    /// Labeled-only pools record the split seed rather than a fabricated one.
    pub pool_seed: u64,
    /// The student's shape, as the constructor spells it
    /// (`width-8, 2 layers, ff-16`).
    pub student_shape: String,
    pub student_params: usize,
    pub mode: StudentMode,
    /// Stage 2b serving block. `None` is a plain `f32` student — the R15 shape —
    /// and it is skipped in the JSON rather than written as a default. It *is*
    /// hashed when present (see `identity`), so a served artifact cannot keep
    /// its `f32` parent's identity.
    pub serving: Option<Serving>,
}

impl DistillManifest {
    /// Bumped when a field is added, so an old identity is never reused for a
    /// new meaning.
    pub const VERSION: u32 = 2;

    pub fn new(
        pool: TransferPool,
        pool_size: usize,
        pool_seed: u64,
        student_shape: &str,
        student_params: usize,
        mode: StudentMode,
    ) -> Self {
        Self {
            version: Self::VERSION,
            pool,
            pool_size,
            pool_seed,
            student_shape: student_shape.to_string(),
            student_params,
            mode,
            serving: None,
        }
    }

    /// Attach the serving block (Stage 2b). Consumes and returns, so a caller
    /// cannot forget that a served student's identity differs from its `f32`
    /// parent's.
    pub fn with_serving(mut self, serving: Serving) -> Self {
        self.serving = Some(serving);
        self
    }

    /// FNV-1a over the versioned provenance record.
    pub fn identity(&self) -> u64 {
        let mut h = Fnv::new();
        h.write(b"pcnl/r15/distill-manifest/v1");
        h.write(&self.version.to_le_bytes());
        h.write(self.pool.label().as_bytes());
        h.write(&self.pool_size.to_le_bytes());
        h.write(&self.pool_seed.to_le_bytes());
        h.write(self.student_shape.as_bytes());
        h.write(&self.student_params.to_le_bytes());
        h.write(self.mode.label().as_bytes());
        // Appended, never interleaved: a record without a serving block keeps
        // the pre-Stage-2b byte sequence (modulo its own version byte), so a
        // v1 record re-read from JSON reproduces its v1 identity exactly.
        if let Some(serving) = &self.serving {
            serving.write_identity(&mut h);
        }
        h.finish()
    }

    /// One flat JSON object, same writer as the run manifest.
    pub fn to_json(&self) -> String {
        let mut fields = vec![
            ("version", self.version.to_string()),
            ("pool", q(self.pool.label())),
            ("pool_size", self.pool_size.to_string()),
            ("pool_seed", self.pool_seed.to_string()),
            ("student_shape", q(&self.student_shape)),
            ("student_params", self.student_params.to_string()),
            ("mode", q(self.mode.label())),
        ];
        if let Some(serving) = &self.serving {
            fields.push(("serving", serving.to_json()));
        }
        fields.push(("identity", self.identity().to_string()));
        obj(&fields)
    }

    /// Read a record back, including a **v1** record that has no `serving` key.
    ///
    /// The reader takes `version` from the text rather than rewriting it, so a
    /// re-read v1 record reproduces its v1 identity exactly and cannot be passed
    /// off as a v2 artifact. An unknown `pool`, `mode`, `quantizer` or
    /// `injection` label is an error, not a default: a manifest that silently
    /// maps a new arm onto an old name is worse than no manifest.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let v = parse_json(text)?;
        let o = v.as_obj("manifest")?;
        let version = o.uint("version")? as u32;
        if version == 0 || version > Self::VERSION {
            return Err(format!("manifest version {version} is not readable"));
        }
        let pool_label = o.str("pool")?;
        let pool = TransferPool::from_label(pool_label)
            .ok_or_else(|| format!("unknown pool {pool_label:?}"))?;
        let mode_label = o.str("mode")?;
        let mode = StudentMode::from_label(mode_label)
            .ok_or_else(|| format!("unknown mode {mode_label:?}"))?;
        let serving = match o.get("serving") {
            None | Some(Json::Null) => None,
            Some(v) => Some(Serving::from_json(v)?),
        };
        Ok(Self {
            version,
            pool,
            pool_size: o.uint("pool_size")? as usize,
            pool_seed: o.uint("pool_seed")?,
            student_shape: o.str("student_shape")?.to_string(),
            student_params: o.uint("student_params")? as usize,
            mode,
            serving,
        })
    }
}

/// The manifest itself.
#[derive(Clone, Debug, PartialEq)]
pub struct RunManifest {
    pub tool: String,
    pub version: String,
    pub created_unix: u64,
    pub code: CodeId,
    pub model: ModelId,
    pub data: DataId,
    pub target: TargetId,
    pub sampler: SamplerId,
    pub phases: Vec<Phase>,
    pub metric: MetricRecord,
    pub work: WorkId,
    /// `R15.0` — [`crate::satisficing::target_identity`] of the satisficing
    /// potential a run sampled, when it sampled one. `None` is "not a
    /// satisficing run", not "the default potential".
    pub satisficing_target_id: Option<u64>,
    /// `R15.0` — set only on runs that produced a distilled student.
    pub distill: Option<DistillManifest>,
}

impl RunManifest {
    /// Stamp a manifest with now.
    pub fn new(code: CodeId, model: ModelId, data: DataId) -> Self {
        let created_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Self {
            tool: "pcnl".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            created_unix,
            code,
            model,
            data,
            target: TargetId {
                lambda: 1.0,
                prior: "N(0, sigma^2 I)".into(),
                anneal_steps: 0,
            },
            sampler: SamplerId {
                kernel: "sg-pcnl-unadjusted".into(),
                beta_0: 0.0,
                gamma: 0.0,
                kappa: 0.5,
                beta_floor: crate::sampler::SgPcnlScheduler::BETA_FLOOR,
                sigma: 1.0,
                steps: 0,
                burn: 0,
                thin: 1,
                chains: 0,
                batch_size: 0,
                cyclical_period: 0,
            },
            phases: Vec::new(),
            metric: MetricRecord::isotropic(),
            work: WorkId {
                forward_evals: 0,
                backward_evals: 0,
                wall_seconds: 0.0,
                peak_mem_mb: WorkId::peak_rss_mb(),
                nonfinite_events: 0,
            },
            satisficing_target_id: None,
            distill: None,
        }
    }

    /// One flat JSON object, stable key order, non-finite reals as `null`.
    pub fn to_json(&self) -> String {
        let phases: Vec<String> = self
            .phases
            .iter()
            .map(|ph| {
                obj(&[
                    ("name", q(&ph.name)),
                    ("start", ph.start.to_string()),
                    ("end", ph.end.to_string()),
                    ("lambda", num(ph.lambda)),
                    ("beta_start", num(ph.beta_start)),
                    ("beta_end", num(ph.beta_end)),
                    ("stationary", ph.stationary.to_string()),
                ])
            })
            .collect();
        obj(&[
            ("tool", q(&self.tool)),
            ("version", q(&self.version)),
            ("created_unix", self.created_unix.to_string()),
            (
                "code",
                obj(&[
                    ("revision", q(&self.code.revision)),
                    ("dirty_hash", opt_u64(self.code.dirty_hash)),
                    ("dirty_files", self.code.dirty_files.to_string()),
                ]),
            ),
            (
                "model",
                obj(&[
                    ("variant", q(&self.model.variant)),
                    ("p", self.model.p.to_string()),
                    ("dtype", q(&self.model.dtype)),
                    ("device", q(&self.model.device)),
                    ("normalization", q(&self.model.normalization)),
                ]),
            ),
            (
                "data",
                obj(&[
                    ("task", q(&self.data.task)),
                    ("k", self.data.k.to_string()),
                    ("n_train", self.data.n_train.to_string()),
                    ("n_test", self.data.n_test.to_string()),
                    ("seed", self.data.seed.to_string()),
                    ("hash", self.data.hash.to_string()),
                    ("anchor_hash", opt_u64(self.data.anchor_hash)),
                ]),
            ),
            (
                "target",
                obj(&[
                    ("lambda", num(self.target.lambda)),
                    ("prior", q(&self.target.prior)),
                    ("anneal_steps", self.target.anneal_steps.to_string()),
                ]),
            ),
            (
                "sampler",
                obj(&[
                    ("kernel", q(&self.sampler.kernel)),
                    ("beta_0", num(self.sampler.beta_0)),
                    ("gamma", num(self.sampler.gamma)),
                    ("kappa", num(self.sampler.kappa)),
                    ("beta_floor", num(self.sampler.beta_floor)),
                    ("sigma", num(self.sampler.sigma)),
                    ("steps", self.sampler.steps.to_string()),
                    ("burn", self.sampler.burn.to_string()),
                    ("thin", self.sampler.thin.to_string()),
                    ("chains", self.sampler.chains.to_string()),
                    ("batch_size", self.sampler.batch_size.to_string()),
                    ("cyclical_period", self.sampler.cyclical_period.to_string()),
                ]),
            ),
            ("phases", arr(&phases)),
            (
                "metric",
                obj(&[
                    ("kind", q(&self.metric.kind)),
                    ("freeze_step", opt_usize(self.metric.freeze_step)),
                    ("adapting", self.metric.adapting.to_string()),
                    ("dim", self.metric.dim.to_string()),
                    ("hash", opt_u64(self.metric.hash)),
                ]),
            ),
            (
                "work",
                obj(&[
                    ("forward_evals", self.work.forward_evals.to_string()),
                    ("backward_evals", self.work.backward_evals.to_string()),
                    ("wall_seconds", num(self.work.wall_seconds)),
                    ("peak_mem_mb", opt_f64(self.work.peak_mem_mb)),
                    ("nonfinite_events", self.work.nonfinite_events.to_string()),
                ]),
            ),
            // R15.0 fields are appended, so an R0–R13 reader that looks for the
            // keys above by position still finds them where they were.
            ("satisficing_target_id", opt_u64(self.satisficing_target_id)),
            (
                "distill",
                self.distill
                    .as_ref()
                    .map(DistillManifest::to_json)
                    .unwrap_or_else(|| "null".into()),
            ),
        ])
    }

    /// Write `{dir}/{stem}.manifest.json`, creating `dir`. Returns the path.
    pub fn write(&self, dir: &Path, stem: &str) -> io::Result<PathBuf> {
        std::fs::create_dir_all(dir)?;
        let path = dir.join(format!("{stem}.manifest.json"));
        std::fs::write(&path, format!("{}\n", self.to_json()))?;
        Ok(path)
    }
}

fn obj(fields: &[(&str, String)]) -> String {
    let body: Vec<String> = fields
        .iter()
        .map(|(k, v)| format!("{}: {v}", q(k)))
        .collect();
    format!("{{{}}}", body.join(", "))
}

fn arr(items: &[String]) -> String {
    format!("[{}]", items.join(", "))
}

/// A JSON string with the two escapes a path or task name can actually carry,
/// plus control characters so the output is always parseable.
fn q(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// JSON has no NaN or infinity: a diagnostic that failed is recorded as
/// `null`, never as a number a reader would average.
fn num(v: f64) -> String {
    if v.is_finite() {
        format!("{v:?}")
    } else {
        "null".into()
    }
}

fn opt_f64(v: Option<f64>) -> String {
    v.map(num).unwrap_or_else(|| "null".into())
}

fn opt_u64(v: Option<u64>) -> String {
    v.map(|x| x.to_string()).unwrap_or_else(|| "null".into())
}

fn opt_usize(v: Option<usize>) -> String {
    v.map(|x| x.to_string()).unwrap_or_else(|| "null".into())
}

/// The smallest JSON reader that can read this module's own output back.
///
/// The writer above is hand-rolled for byte-stability; this reader is its
/// mirror, existing only so a v1 `DistillManifest` record (no `serving` key)
/// can be re-read and checked against its recorded identity. It is not a
/// general JSON library: arrays and nested objects parse, numbers are kept as
/// their source text so a `u64::MAX` identity round-trips exactly, and anything
/// malformed is an error rather than a default.
#[derive(Clone, Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Number(String),
    Str(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

/// A borrowed view of a [`Json::Object`] with the three lookups the manifest
/// reader needs. A missing key is an error naming the key, never a silent `0`.
struct JsonObject<'a>(&'a [(String, Json)]);

impl Json {
    fn as_obj(&self, what: &str) -> Result<JsonObject<'_>, String> {
        match self {
            Json::Object(fields) => Ok(JsonObject(fields)),
            _ => Err(format!("{what} is not a JSON object")),
        }
    }
}

impl JsonObject<'_> {
    fn get(&self, key: &str) -> Option<&Json> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    fn uint(&self, key: &str) -> Result<u64, String> {
        match self.get(key) {
            Some(Json::Number(n)) => n
                .parse::<u64>()
                .map_err(|_| format!("{key} is not an unsigned integer: {n:?}")),
            Some(_) => Err(format!("{key} is not a number")),
            None => Err(format!("missing key {key:?}")),
        }
    }

    fn str(&self, key: &str) -> Result<&str, String> {
        match self.get(key) {
            Some(Json::Str(s)) => Ok(s),
            Some(_) => Err(format!("{key} is not a string")),
            None => Err(format!("missing key {key:?}")),
        }
    }

    fn bool(&self, key: &str) -> Result<bool, String> {
        match self.get(key) {
            Some(Json::Bool(b)) => Ok(*b),
            Some(_) => Err(format!("{key} is not a boolean")),
            None => Err(format!("missing key {key:?}")),
        }
    }
}

fn parse_json(text: &str) -> Result<Json, String> {
    let mut p = JsonParser {
        chars: text.chars().collect(),
        pos: 0,
    };
    let v = p.value()?;
    p.ws();
    if p.pos != p.chars.len() {
        return Err(format!("trailing characters at char {}", p.pos));
    }
    Ok(v)
}

struct JsonParser {
    chars: Vec<char>,
    pos: usize,
}

impl JsonParser {
    fn ws(&mut self) {
        while self.pos < self.chars.len() && self.chars[self.pos].is_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Result<char, String> {
        self.ws();
        self.chars
            .get(self.pos)
            .copied()
            .ok_or_else(|| "unexpected end of JSON".to_string())
    }

    fn eat(&mut self, want: char) -> Result<(), String> {
        let c = self.peek()?;
        if c != want {
            return Err(format!(
                "expected {want:?} at char {}, found {c:?}",
                self.pos
            ));
        }
        self.pos += 1;
        Ok(())
    }

    fn value(&mut self) -> Result<Json, String> {
        match self.peek()? {
            '{' => self.object(),
            '[' => self.array(),
            '"' => Ok(Json::Str(self.string()?)),
            't' | 'f' => self.boolean(),
            'n' => {
                self.literal("null")?;
                Ok(Json::Null)
            }
            c if c == '-' || c.is_ascii_digit() => self.number(),
            c => Err(format!("unexpected character {c:?} at char {}", self.pos)),
        }
    }

    fn literal(&mut self, want: &str) -> Result<(), String> {
        for w in want.chars() {
            if self.chars.get(self.pos) != Some(&w) {
                return Err(format!("expected {want:?} at char {}", self.pos));
            }
            self.pos += 1;
        }
        Ok(())
    }

    fn boolean(&mut self) -> Result<Json, String> {
        if self.chars.get(self.pos) == Some(&'t') {
            self.literal("true")?;
            Ok(Json::Bool(true))
        } else {
            self.literal("false")?;
            Ok(Json::Bool(false))
        }
    }

    fn number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        while self.pos < self.chars.len() {
            let c = self.chars[self.pos];
            if c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        if start == self.pos {
            return Err(format!("expected a number at char {start}"));
        }
        Ok(Json::Number(self.chars[start..self.pos].iter().collect()))
    }

    fn string(&mut self) -> Result<String, String> {
        self.eat('"')?;
        let mut out = String::new();
        loop {
            let c = *self
                .chars
                .get(self.pos)
                .ok_or_else(|| "unterminated string".to_string())?;
            self.pos += 1;
            match c {
                '"' => return Ok(out),
                '\\' => {
                    let e = *self
                        .chars
                        .get(self.pos)
                        .ok_or_else(|| "unterminated escape".to_string())?;
                    self.pos += 1;
                    match e {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'b' => out.push('\u{8}'),
                        'f' => out.push('\u{c}'),
                        'u' => {
                            let hex: String = self
                                .chars
                                .get(self.pos..self.pos + 4)
                                .ok_or_else(|| "short \\u escape".to_string())?
                                .iter()
                                .collect();
                            self.pos += 4;
                            let code = u32::from_str_radix(&hex, 16)
                                .map_err(|_| format!("bad \\u escape {hex:?}"))?;
                            out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                        }
                        other => return Err(format!("unknown escape \\{other}")),
                    }
                }
                c => out.push(c),
            }
        }
    }

    fn object(&mut self) -> Result<Json, String> {
        self.eat('{')?;
        let mut fields = Vec::new();
        if self.peek()? == '}' {
            self.pos += 1;
            return Ok(Json::Object(fields));
        }
        loop {
            let key = self.string()?;
            self.eat(':')?;
            let val = self.value()?;
            fields.push((key, val));
            match self.peek()? {
                ',' => {
                    self.pos += 1;
                }
                '}' => {
                    self.pos += 1;
                    return Ok(Json::Object(fields));
                }
                c => {
                    return Err(format!(
                        "expected ',' or '}}' at char {}, found {c:?}",
                        self.pos
                    ));
                }
            }
        }
    }

    fn array(&mut self) -> Result<Json, String> {
        self.eat('[')?;
        let mut items = Vec::new();
        if self.peek()? == ']' {
            self.pos += 1;
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.value()?);
            match self.peek()? {
                ',' => {
                    self.pos += 1;
                }
                ']' => {
                    self.pos += 1;
                    return Ok(Json::Array(items));
                }
                c => {
                    return Err(format!(
                        "expected ',' or ']' at char {}, found {c:?}",
                        self.pos
                    ));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> RunManifest {
        let mut m = RunManifest::new(
            CodeId {
                revision: "abc123def456".into(),
                dirty_hash: Some(7),
                dirty_files: 2,
            },
            ModelId {
                variant: "cosine/nGPT-lite".into(),
                p: 584,
                dtype: "f32".into(),
                device: "cpu".into(),
                normalization: "fro-stopped/v1".into(),
            },
            DataId {
                task: "modular {\"p\":8}".into(),
                k: 16,
                n_train: 1024,
                n_test: 256,
                seed: 20261020,
                hash: u64::MAX,
                anchor_hash: Some(3),
            },
        );
        m.phases = vec![
            Phase {
                name: "warmup".into(),
                start: 0,
                end: 5000,
                lambda: 1.0,
                beta_start: 0.1,
                beta_end: 0.0707,
                stationary: false,
            },
            Phase {
                name: "kept".into(),
                start: 5000,
                end: 10000,
                lambda: 1.0,
                beta_start: 0.0707,
                beta_end: 0.05,
                stationary: false,
            },
        ];
        m.metric = MetricRecord {
            kind: "diagonal-secant".into(),
            freeze_step: Some(200),
            adapting: false,
            dim: 584,
            hash: Some(9),
        };
        m.work.wall_seconds = 12.5;
        m.work.nonfinite_events = 1;
        m
    }

    #[test]
    fn fnv1a_matches_the_reference_vectors() {
        assert_eq!(fnv1a(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a(b"foobar"), 0x85944171f73967e8);
        // incremental == one-shot
        let mut h = Fnv::new();
        h.write(b"foo");
        h.write(b"bar");
        assert_eq!(h.finish(), fnv1a(b"foobar"));
    }

    #[test]
    fn json_is_one_flat_object_with_every_required_field() {
        let j = sample().to_json();
        assert!(j.starts_with('{') && j.ends_with('}'), "{j}");
        // balance: the hand writer's one structural invariant
        assert_eq!(
            j.chars().filter(|c| *c == '{').count(),
            j.chars().filter(|c| *c == '}').count()
        );
        for needle in [
            "\"code\"",
            "\"revision\"",
            "\"dirty_hash\": 7",
            "\"dirty_files\": 2",
            "\"normalization\": \"fro-stopped/v1\"",
            "\"anchor_hash\": 3",
            "\"hash\": 18446744073709551615",
            "\"phases\"",
            "\"freeze_step\": 200",
            "\"peak_mem_mb\"",
            "\"nonfinite_events\": 1",
            "\"wall_seconds\": 12.5",
        ] {
            assert!(j.contains(needle), "missing {needle} in {j}");
        }
        // key order is fixed, so a two-run diff only shows values
        let code = j.find("\"code\"").unwrap();
        let model = j.find("\"model\"").unwrap();
        let data = j.find("\"data\"").unwrap();
        let target = j.find("\"target\"").unwrap();
        let sampler = j.find("\"sampler\"").unwrap();
        let phases = j.find("\"phases\"").unwrap();
        let metric = j.find("\"metric\"").unwrap();
        let work = j.find("\"work\"").unwrap();
        assert!(code < model && model < data && data < target);
        assert!(target < sampler && sampler < phases && phases < metric && metric < work);
    }

    #[test]
    fn doubles_are_escaped_and_nonfinite_becomes_null() {
        let mut m = sample();
        m.data.task = "say \"hi\"\tnow".into();
        m.work.wall_seconds = f64::NAN;
        m.work.peak_mem_mb = Some(f64::INFINITY);
        m.code.dirty_hash = None;
        let j = m.to_json();
        assert!(j.contains(r#""task": "say \"hi\"\tnow""#), "{j}");
        assert!(j.contains("\"wall_seconds\": null"), "{j}");
        assert!(j.contains("\"peak_mem_mb\": null"), "{j}");
        assert!(j.contains("\"dirty_hash\": null"), "{j}");
        assert!(!j.contains("NaN") && !j.contains("inf"), "{j}");
    }

    #[test]
    fn write_puts_the_manifest_next_to_the_draws() {
        let dir = std::env::temp_dir().join(format!("pcnl-manifest-{}", std::process::id()));
        let m = sample();
        let path = m.write(&dir, "cosine_nGPT-lite_chain0").unwrap();
        assert_eq!(
            path.file_name().unwrap().to_str().unwrap(),
            "cosine_nGPT-lite_chain0.manifest.json"
        );
        let back = std::fs::read_to_string(&path).unwrap();
        assert_eq!(back.trim_end(), m.to_json());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn capture_degrades_to_unknown_outside_a_repository() {
        // A path that does not exist cannot be a repository and cannot be
        // walked up from, so `git` fails and the manifest records its absence.
        let id = CodeId::from_git(Path::new("/nonexistent/pcnl-manifest-probe"));
        assert_eq!(id.revision, "unknown");
        assert_eq!(id.dirty_hash, None);
        assert_eq!(id.dirty_files, 0);
    }

    #[test]
    fn a_clean_repository_is_not_unknown() {
        // The regression: `status --porcelain` is empty on a clean tree, and
        // treating that as a git failure made every fresh checkout (CI's)
        // record `unknown`. A clean tree must record the revision and no hash.
        let dir = std::env::temp_dir().join(format!("pcnl-clean-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let git = |args: &[&str]| {
            let status = Command::new("git")
                .arg("-C")
                .arg(&dir)
                .args(args)
                .status()
                .unwrap();
            assert!(status.success(), "git {args:?} failed");
        };
        git(&["init", "-q"]);
        std::fs::write(dir.join("probe.txt"), "clean\n").unwrap();
        git(&["add", "probe.txt"]);
        git(&[
            "-c",
            "user.email=test@example.com",
            "-c",
            "user.name=test",
            "commit",
            "-q",
            "-m",
            "probe",
        ]);
        let id = CodeId::from_git(&dir);
        assert_ne!(
            id.revision, "unknown",
            "a clean tree must record its revision"
        );
        assert_eq!(id.dirty_files, 0);
        assert_eq!(id.dirty_hash, None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn capture_in_this_repository_records_a_revision() {
        let id = CodeId::capture();
        assert_ne!(id.revision, "unknown", "crate dir should be a git repo");
        assert!(
            id.revision.len() >= 7 && id.revision.chars().all(|c| c.is_ascii_hexdigit()),
            "revision {} is not a short hash",
            id.revision
        );
        // A clean or dirty tree are both fine; the flag must agree with the hash.
        assert_eq!(id.dirty_hash.is_some(), id.dirty_files > 0);
    }

    fn distill(serving: Option<Serving>) -> DistillManifest {
        let m = DistillManifest::new(
            TransferPool::Labeled,
            240,
            20_261_204,
            "width-8, 2 layers, ff-16",
            25_618,
            StudentMode::PointFit,
        );
        match serving {
            Some(s) => m.with_serving(s),
            None => m,
        }
    }

    #[test]
    fn serving_block_round_trips_and_moves_the_identity() {
        let fp32 = distill(None);
        let served = distill(Some(Serving::new(
            4,
            32,
            Quantizer::BlockInt,
            Injection::WeightsOnly,
            true,
        )));
        assert_ne!(fp32.identity(), served.identity());
        assert!(served.to_json().contains("\"serving\""));
        assert!(!fp32.to_json().contains("\"serving\""));
        let back = DistillManifest::from_json(&served.to_json()).unwrap();
        assert_eq!(back, served);
        assert_eq!(back.identity(), served.identity());
        assert_eq!(
            back.serving.as_ref().unwrap().label(),
            "int4/block32/block-int/weights-only/restore"
        );
        // every field is load-bearing: flipping any one moves the identity
        let base_id = served.identity();
        for alt in [
            Serving::new(8, 32, Quantizer::BlockInt, Injection::WeightsOnly, true),
            Serving::new(4, 128, Quantizer::BlockInt, Injection::WeightsOnly, true),
            Serving::new(4, 32, Quantizer::Angular, Injection::WeightsOnly, true),
            Serving::new(4, 32, Quantizer::BlockInt, Injection::Full, true),
            Serving::new(4, 32, Quantizer::BlockInt, Injection::WeightsOnly, false),
        ] {
            assert_ne!(distill(Some(alt)).identity(), base_id);
        }
    }

    #[test]
    fn a_v1_record_without_serving_still_reads_back() {
        // The pre-Stage-2b shape: version 1, no serving key, identity present.
        let v1 = distill(None);
        let mut v1 = v1;
        v1.version = 1;
        let text = v1.to_json();
        assert!(text.contains("\"version\": 1"), "{text}");
        assert!(!text.contains("serving"), "{text}");
        let back = DistillManifest::from_json(&text).unwrap();
        assert_eq!(back.version, 1);
        assert_eq!(back.serving, None);
        assert_eq!(back.identity(), v1.identity());
        // and a fresh v2 f32 record differs from its v1 namesake by version only
        let v2 = distill(None);
        assert_eq!(v2.version, DistillManifest::VERSION);
        assert_ne!(v2.identity(), v1.identity());
        let back2 = DistillManifest::from_json(&v2.to_json()).unwrap();
        assert_eq!(back2, v2);
    }

    #[test]
    fn unknown_labels_are_errors_not_defaults() {
        let good = distill(Some(Serving::new(
            4,
            32,
            Quantizer::BlockInt,
            Injection::WeightsOnly,
            true,
        )))
        .to_json();
        for bad in [
            good.replace("block-int", "nvfp4"),
            good.replace("weights-only", "everything"),
            good.replace("\"labeled\"", "\"half-labeled\""),
            good.replace("\"point-fit\"", "\"magic\""),
        ] {
            assert!(DistillManifest::from_json(&bad).is_err(), "{bad}");
        }
        assert!(DistillManifest::from_json("{not json").is_err());
        assert!(DistillManifest::from_json("{}").is_err());
    }

    #[test]
    fn json_reader_handles_escapes_and_nesting() {
        let v = parse_json(r#"{"a": [1, true, null, "x\"y\n"], "b": {"c": 18446744073709551615}}"#)
            .unwrap();
        let o = v.as_obj("test").unwrap();
        assert_eq!(o.uint("missing"), Err("missing key \"missing\"".into()));
        assert!(o.get("a").is_some());
        let b = o.get("b").unwrap().as_obj("b").unwrap();
        assert_eq!(b.uint("c").unwrap(), u64::MAX);
    }
}
