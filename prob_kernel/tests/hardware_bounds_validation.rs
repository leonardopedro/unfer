//! UL4b acceptance corpus: SIRK/PCNL byte budgets against declared SKUs.
//!
//! The plan's acceptance check for UL4b is "hardware placement
//! negative/positive corpus passes; SIRK/PCNL buffers exceeding declared
//! `HBM`/`SMEM`/`NPU_SRAM`/`CompilerArena` fail at compile time". These are the
//! positive placements a real SIRK/PCNL run needs and the negative controls
//! that must be refused, both against the shipped `fleet_profiles/`.

use prob_kernel::hwprofile::{
    Allocation, DType, E_CAPACITY, E_PEAK, E_REGISTER, E_SEAM, E_TRANSFER, E_VISIBILITY, Footprint,
    H100_PROFILE_JSON, HOST_PROFILE_JSON, HostProfile, MachineProfile, MemSpace, NPU_PROFILE_JSON,
    RegArray, Scope, SeamHop, SyncTag,
};

fn h100() -> MachineProfile {
    MachineProfile::from_json(H100_PROFILE_JSON).unwrap()
}

fn npu() -> MachineProfile {
    MachineProfile::from_json(NPU_PROFILE_JSON).unwrap()
}

fn host() -> HostProfile {
    HostProfile::from_json(HOST_PROFILE_JSON).unwrap()
}

/// A `StateDictionary` is `m` modes of `2M` mirror amplitudes; the Gram and
/// whitened matrices are `m × m` rationals (6 significant decimals is plenty
/// for the byte budget), and a `2M`-dimensional tent tile is one column of the
/// active `±1`-commutator ladder (the `(M + 1)` sharp-ceiling tile it replaced
/// is not in `TRL-U`'s axiom profile).
#[test]
fn sirk_buffers_fit_the_declared_spaces() {
    let m: u64 = 128;
    let two_m: u64 = 256;
    let f64_bytes = 8;

    let machine = h100();
    let state_dictionary = m * two_m * f64_bytes;
    let gram = m * m * f64_bytes;

    // `StateDictionary` and the Gram matrix live in HBM.
    machine
        .check_capacity(MemSpace::Hbm, state_dictionary)
        .unwrap();
    machine.check_capacity(MemSpace::Hbm, gram).unwrap();

    // The `2M`-dimensional tent tiles are staged through shared memory.
    let tent_2m_tile = two_m * f64_bytes;
    machine
        .check_capacity(MemSpace::Smem, tent_2m_tile)
        .unwrap();

    // Host -> GPU staging is an explicit, declared transfer, then the device
    // stages it into SMEM; every hop is an edge.
    machine
        .check_transfer(MemSpace::CpuDram, MemSpace::Hbm)
        .unwrap();
    machine
        .check_transfer(MemSpace::L2, MemSpace::Smem)
        .unwrap();
    machine.check_access(MemSpace::Hbm, Scope::Device).unwrap();
}

#[test]
fn sirk_buffers_beyond_hbm_fail() {
    let machine = h100();
    let cap = machine.space(MemSpace::Hbm).unwrap().capacity;
    let err = machine.check_capacity(MemSpace::Hbm, cap + 1).unwrap_err();
    assert_eq!(err.code, E_CAPACITY, "{err}");
}

#[test]
fn tent_2m_tile_beyond_smem_fails() {
    let machine = h100();
    // M = 32768, so the `2M` tent tile is 65536 f64 values: half a MiB does
    // not fit the H100's 228 KiB of shared memory.
    let err = machine
        .check_capacity(MemSpace::Smem, (2 * 32768) * 8)
        .unwrap_err();
    assert_eq!(err.code, E_CAPACITY, "{err}");
}

/// UL3b: a `CrtFrame[k, P, S]` keeps every channel inside the carrier, so the
/// residue tile is `k` words wide instead of the `P`-wide integer nobody can
/// hold — but it is still `k` times the tent tile, and that product is what has
/// to fit. A `2M`-mode residue tile is `(2 * M) * k * sizeof(word)` bytes (one
/// centered `i64` per channel), and the `m × m × k` residue matrix is the
/// Gram-side companion of the same frame.
#[test]
fn rns_tiles_fit_the_declared_spaces() {
    let m: u64 = 128;
    let two_m: u64 = 2 * m;
    // The `[3, 5, 7]` frame of `crt_tent_m2_entry00_exact`: `k = 3`.
    let channels: u64 = 3;
    let word_bytes: u64 = 8;

    let machine = h100();
    let residue_tile = two_m * channels * word_bytes;
    machine
        .check_capacity(MemSpace::Smem, residue_tile)
        .unwrap();

    let residue_matrix = m * m * channels * word_bytes;
    machine
        .check_capacity(MemSpace::Hbm, residue_matrix)
        .unwrap();
}

/// The oversize control: `k` grows with `log P`, so the residue tile grows
/// linearly in the channel count and leaves shared memory while the untagged
/// (`k = 1`) tent tile would still fit.
#[test]
fn rns_tile_beyond_smem_fails() {
    let machine = h100();
    // M = 32768 and k = 3: `(2 * 32768) * 3 * 8` is 1.5 MiB, far past the
    // H100's 228 KiB of shared memory.
    let tile = (2 * 32768) * 3 * 8;
    let err = machine.check_capacity(MemSpace::Smem, tile).unwrap_err();
    assert_eq!(err.code, E_CAPACITY, "{err}");
}

#[test]
fn pcnl_checkpoints_fit_and_overcommit_is_refused() {
    let machine = npu();
    let checkpoint = 256 * 1024u64;
    let cap = machine.space(MemSpace::NpuSram).unwrap().capacity;

    // 16 checkpoints of 256 KiB saturate 16 MiB exactly, sequentially.
    let sequential: Vec<Allocation> = (0..cap / checkpoint)
        .map(|i| Allocation {
            name: format!("checkpoint {i}"),
            space: MemSpace::NpuSram,
            bytes: checkpoint,
            first: i,
            last: i + 1,
        })
        .collect();
    machine.check_peak_live_set(&sequential).unwrap();

    // Keeping one more checkpoint live at once exceeds the SRAM.
    let mut overlap = sequential.clone();
    let last = overlap.len() as u64;
    for a in overlap.iter_mut() {
        a.first = 0;
        a.last = last + 1;
    }
    overlap.push(Allocation {
        name: "one too many".into(),
        space: MemSpace::NpuSram,
        bytes: checkpoint,
        first: 0,
        last: last + 1,
    });
    let err = machine.check_peak_live_set(&overlap).unwrap_err();
    assert_eq!(err.code, E_PEAK, "{err}");
}

#[test]
fn student_weights_beyond_the_compiler_arena_fail() {
    let arena = host();
    // 3 GiB of student weights routed through the compiler's own allocator.
    let err = arena.check_arena(3 * 1024 * 1024 * 1024).unwrap_err();
    assert_eq!(err.code, E_CAPACITY, "{err}");
    assert!(err.what.contains("CompilerArena"), "{err}");
}

#[test]
fn host_scope_cannot_dereference_npu_sram() {
    let machine = npu();
    let err = machine
        .check_access(MemSpace::NpuSram, Scope::Host)
        .unwrap_err();
    assert_eq!(err.code, E_VISIBILITY, "{err}");
    machine
        .check_access(MemSpace::NpuSram, Scope::Device)
        .unwrap();
}

#[test]
fn unannounced_hop_between_spaces_is_refused() {
    let machine = h100();
    // There is no direct SMEM -> HBM edge: the bytes must go through L2.
    let err = machine
        .check_transfer(MemSpace::Smem, MemSpace::Hbm)
        .unwrap_err();
    assert_eq!(err.code, E_TRANSFER, "{err}");
    assert!(machine.reachable(MemSpace::Smem, MemSpace::Hbm));
}

#[test]
fn placing_scratch_on_a_space_the_sku_does_not_have_fails() {
    // N9: the NPU stick has no SMEM. The placement is refused rather than
    // silently given a made-up capacity.
    let machine = npu();
    let err = machine.check_capacity(MemSpace::Smem, 1024).unwrap_err();
    assert_eq!(err.code, E_CAPACITY, "{err}");
}

/// A SIRK batch staged host -> GPU -> SMEM is three hops, and the last one
/// crosses from device scope into SM scope; PCNL's rollouts come back off the
/// NPU through a DMA wait.
#[test]
fn sirk_and_pcnl_seams_are_synchronized() {
    let gpu = h100();
    let stage: Vec<SeamHop> = vec![
        SeamHop {
            from: MemSpace::CpuDram,
            to: MemSpace::Hbm,
            sync: SyncTag::DmaWait,
            arrives: Footprint::Const,
        },
        SeamHop {
            from: MemSpace::Hbm,
            to: MemSpace::L2,
            sync: SyncTag::Relaxed,
            arrives: Footprint::Const,
        },
        SeamHop {
            from: MemSpace::L2,
            to: MemSpace::Smem,
            sync: SyncTag::ReleaseAcquire,
            arrives: Footprint::Const,
        },
    ];
    assert_eq!(
        gpu.check_seam(&stage, Footprint::Const).unwrap(),
        Footprint::Const
    );

    let npu_return = [SeamHop {
        from: MemSpace::NpuSram,
        to: MemSpace::CpuDram,
        sync: SyncTag::DmaWait,
        arrives: Footprint::Const,
    }];
    npu().check_seam(&npu_return, Footprint::Const).unwrap();
}

/// Reading an async DMA output before the await is exactly a relaxed hop
/// across the scope boundary, and a device->host arrival without the DMA wait
/// is refused even with a fence.
#[test]
fn unawaited_dma_seam_is_refused() {
    let machine = npu();
    let early = [SeamHop {
        from: MemSpace::NpuSram,
        to: MemSpace::CpuDram,
        sync: SyncTag::Relaxed,
        arrives: Footprint::Const,
    }];
    let err = machine.check_seam(&early, Footprint::Const).unwrap_err();
    assert_eq!(err.code, E_SEAM, "{err}");

    let unknown = [SeamHop {
        from: MemSpace::NpuSram,
        to: MemSpace::CpuDram,
        sync: SyncTag::DmaWait,
        arrives: Footprint::Top,
    }];
    let err = machine.check_seam(&unknown, Footprint::Const).unwrap_err();
    assert_eq!(err.code, E_SEAM, "{err}");
}

/// A Gram diagonal tile kept in registers has static indices and a native
/// dtype; a dynamic index or an undeclared precision is refused instead of
/// being spilled or emulated.
#[test]
fn register_tiles_are_static_and_native() {
    let machine = h100();
    let tile = RegArray {
        name: "gram diagonal".into(),
        dtype: DType::F32,
        len: 256,
        indices: vec![Some(0), Some(255)],
    };
    assert_eq!(machine.check_reg_array(&tile).unwrap(), 1024);

    let dynamic = RegArray {
        indices: vec![None],
        ..tile.clone()
    };
    let err = machine.check_reg_array(&dynamic).unwrap_err();
    assert_eq!(err.code, E_REGISTER, "{err}");

    // `sm_90` has no fp4 tensor ops in this profile: refused, not emulated.
    let fp4 = RegArray {
        name: "fp4 tile".into(),
        dtype: DType::Fp4,
        len: 256,
        indices: vec![Some(0)],
    };
    let err = machine.check_reg_array(&fp4).unwrap_err();
    assert_eq!(err.code, E_REGISTER, "{err}");
}
