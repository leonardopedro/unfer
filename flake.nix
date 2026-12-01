# P9 P12: CUDA toolkit pinning for the unfer workspace (Nix shell).
#
# Pinned CUDA: 12.6 (from nixpkgs-unstable). Older toolkits are no longer
# usable: nixos-23.05's monolithic `cudaPackages_12_1.cudatoolkit` fails to
# build (auto-patchelf cannot satisfy its Qt6/gstreamer deps), and CUDA
# 12.1–12.5 have been removed from nixpkgs-unstable as unmaintained upstream.
# The unfer GPU tests were originally developed against 12.2
# (libcublas 12.2, libcudart 12.2, CUFFT 11.0, CUSOLVER 11.4), but candle-core's
# cudarc backend (cudarc 0.13.9) supports 12.6, which is what this shell
# provides. On systems with a system-installed toolkit elsewhere, the
# CUBLAS_STATUS_ARCH_MISMATCH error (AGENTS.md §5) can still occur when the
# driver and toolkit versions disagree.
#
# Use with:  nix-shell
# or:        nix develop
#
# This flake is opt-in: it's only loaded if the user has Nix
# installed and explicitly invokes nix-shell/nix develop in
# the unfer workspace. The CUDA-on-CI job
# (qfm-tomo-e2e-cuda in .github/workflows/ci.yml) does NOT
# require Nix; it runs on a self-hosted runner with the CUDA
# toolkit pre-installed.

{
  description = "unfer kernel + CUDA toolkit pinned environment (P9 P12) + reproducible-build packages (P11.23) + Haskell Egison workspace";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-23.05";
  # Separate, newer channel for the CUDA toolkit AND for `packages.*` (P11.23,
  # unfer_nixvm): the workspace's Cargo.toml pins `edition = "2024"`, which needs
  # a rustc newer than nixos-23.05 ships, and the 23.05 CUDA 12.1.1 cudatoolkit
  # derivation is broken (auto-patchelf fails). The devShell keeps the 23.05 pin
  # only for the non-CUDA tooling (gcc/make/rustup/Haskell); the CUDA toolkit now
  # comes from the unstable channel, whose `cudaPackages` build cleanly.
  inputs.nixpkgs-unstable.url = "github:NixOS/nixpkgs/nixos-unstable";

  # Why3 toolchain channel, shared with ../australVM.
  #
  # Pinned to the SAME revision australVM resolves its Why3 from, so `pkgs.why3`
  # and `pkgs.alt-ergo` are one store path in both repositories: one build, one
  # version, one ~/.why3.conf. This matters beyond disk — the two repos run the
  # same `why3 prove` / `why3 extract` over `.mlw` files, and a version skew
  # shows up as a file one engine accepts and the other refuses, with no obvious
  # cause. It is not hypothetical: lib/why3_plugin/unfer_ocaml.drv maps
  # `bool.Bool`'s `=`, which exists in why3 1.8.x and not in 1.6.0, so extraction
  # fails on the older engine *while still exiting 0*.
  #
  # This is the `nixpkgs` channel australVM already uses, so it is spelled as a
  # revision rather than a branch: a floating branch would let the two flakes
  # drift apart silently the next time nixos-unstable advances.
  #
  # unfer's own base channel stays nixos-23.05 (CUDA, haskell); only why3 and
  # alt-ergo come from here. **If you change this revision, change
  # australVM's flake to match.**
  inputs.why3-nixpkgs.url = "github:NixOS/nixpkgs/34ab99075ac4f7e40cf037eef32cb1c360bb85e9";

  outputs = { self, nixpkgs, nixpkgs-unstable, why3-nixpkgs }:
    let
      pkgs = import nixpkgs {
        system = "x86_64-linux";
        config.allowUnfree = true;  # CUDA toolkit is unfree
      };
      pkgsUnstable = import nixpkgs-unstable {
        system = "x86_64-linux";
        config.allowUnfree = true;  # CUDA toolkit is unfree
      };
      # The merged CUDA 12.6 toolkit from nixpkgs-unstable (cudarc 0.13.9
      # supports 12.6). `cudatoolkit` on the unstable channel already points at
      # the merged output, which contains bin/nvcc, include/cuda.h and the
      # libcudart/libcublas/cusolver shared libs in `lib/`.
      # Why3 + provers, from the channel shared with ../australVM. See the
      # `why3-nixpkgs` input for why the revision is pinned rather than floating.
      pkgsWhy3 = import why3-nixpkgs {
        system = "x86_64-linux";
        config.allowUnfree = true;  # alt-ergo is unfree
      };
      cudaToolkit = pkgsUnstable.cudaPackages_12_6.cudatoolkit;

      # Configure Haskell package set with targeted Egison modules from the unstable channel
      haskellEnv = pkgsUnstable.haskellPackages.ghcWithPackages (ps: [
        ps.egison-pattern-src          # Core Egison pattern AST
        ps.egison-pattern-src-th-mode # Template Haskell bindings
        ps.template-haskell           # Built-in Template Haskell library
      ]);

      # S7: pinned workerd npm version (Cloudflare ships daily builds).
      workerdVersion = "1.20260808.1";

      # ── Voice dialogue stack (parakeet ASR + piper TTS) ──────────────────
      #
      # The `voice` devShell packages the two speech models the `voice/`
      # dialogue harness needs, both pinned by sha256 so the store path is
      # content-addressed (same reproducibility doctrine as the workerd
      # tarballs below):
      #
      #   parakeet-compact  NVIDIA parakeet-tdt-0.6b-v2, int8 ONNX export
      #                     (k2-fsa/sherpa-onnx compatible; ~661 MB total,
      #                     RTF 0.029 on this host's CPU — measured).
      #   piper-voice-en    rhasspy piper en_US-lessac-medium (~63 MB) for
      #                     the speak-back half of the full/speak modes.
      #
      # Both are model *weights*, not code: the executables come from
      # nixpkgs (sherpa-onnx 1.12.x, piper-tts 1.4.x). parakeet "compact"
      # = the int8 encoder quantization, which is what makes CPU-only
      # real-time ASR possible on the Ryzen AI 5 340.
      parakeetBase = "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/resolve/main";
      parakeetFiles = {
        "encoder.int8.onnx" = "sha256-oysS0Xu7wwnQaG+7zCmHtem4Mzp9qD+msInwoqzWUas=";
        "decoder.int8.onnx" = "sha256-trtkljRXI3uQDklu6ZlLWSlFJkOfvMH+z3BbMaFca04=";
        "joiner.int8.onnx"  = "sha256-eUYWQ2eUbn+fKaEiQHwyUraA266aUTQ+skiNBXw8Q9I=";
        "tokens.txt"        = "sha256-7BgrcN1CETr/bFNyx1ysWMlSRD6yIyL1e71/U5d9SX0=";
      };
      parakeetSrcs = pkgsUnstable.lib.mapAttrs (file: sha256:
        pkgsUnstable.fetchurl { url = "${parakeetBase}/${file}"; inherit sha256; })
        parakeetFiles;
    in
    {
      # P11.23: `unfer_ffi` (the handle-based C ABI, cdylib+rlib) built as a
      # reproducible Nix derivation from the workspace's own Cargo.lock — CPU-only
      # (default features; no `cuda`), matching the workspace's CPU-default
      # convention (S1). This is the artifact `unfer_nixvm/` installs into the
      # GPU-shared VM's `/nix/store`, from which — because the store is content-
      # addressed and shared with the host over virtiofs — the exact same build is
      # usable on either side with no copy (see `../unfer_nixvm/README.md`).
      packages.x86_64-linux.unfer-ffi = pkgsUnstable.rustPlatform.buildRustPackage {
        pname = "unfer_ffi";
        version = "0.1.0";
        src = ./.;
        cargoLock.lockFile = ./Cargo.lock;
        # S29 added `nanoda_lib` as a git dependency; importCargoLock cannot
        # derive its vendor hash from Cargo.lock alone (the other ~2k crates are
        # crates.io, hashed from the lock), so it must be pinned here.
        cargoLock.outputHashes = {
          "nanoda_lib-0.4.13" = "sha256-PkC6zZ2GveKmgi6oi6EXGHAd62s+3EmHZIGj22bUCus=";
        };
        buildAndTestSubdir = "unfer_ffi";
        # The full workspace test suite (fock_sirk, qfm, etc.) is exercised by CI;
        # this derivation only needs to produce the unfer_ffi artifacts.
        doCheck = false;
      };

      # P11.23/S7: the data plane crate exposing the content-addressed blueprint store
      # (`store_cell`/`verify_cell`, AES-GCM envelope, magnet URIs, content publishing).
      # Built reproducibly like unfer-ffi.
      packages.x86_64-linux.unfer-data = pkgsUnstable.rustPlatform.buildRustPackage {
        pname = "unfer_data";
        version = "0.1.0";
        src = ./.;
        cargoLock.lockFile = ./Cargo.lock;
        cargoLock.outputHashes = {
          "nanoda_lib-0.4.13" = "sha256-PkC6zZ2GveKmgi6oi6EXGHAd62s+3EmHZIGj22bUCus=";
        };
        buildAndTestSubdir = "unfer_data";
        # unfer_data is a plain rlib (no cdylib, no bins), so the default
        # cargo-install leaves $out empty; ship the rlib explicitly so the
        # store path carries the content-plane crate itself.
        installPhase = ''
          runHook preInstall
          mkdir -p $out/lib
          rlib=$(find target -name 'libunfer_data*.rlib' -print -quit)
          if [ -n "$rlib" ]; then cp -v "$rlib" $out/lib/; fi
          runHook postInstall
        '';
        doCheck = false;
      };

      # The weights plus a `parakeet` entry point that pins every model
      # argument, so the harness never passes a path that could go stale.
      # `PARAKEET_THREADS` overrides the decode thread count (default 4).
      packages.x86_64-linux.parakeet-compact = pkgsUnstable.writeShellScriptBin "parakeet" ''
        exec ${pkgsUnstable.sherpa-onnx}/bin/sherpa-onnx-offline \
          --tokens=${parakeetSrcs."tokens.txt"} \
          --encoder=${parakeetSrcs."encoder.int8.onnx"} \
          --decoder=${parakeetSrcs."decoder.int8.onnx"} \
          --joiner=${parakeetSrcs."joiner.int8.onnx"} \
          --num-threads="''${PARAKEET_THREADS:-4}" \
          "$@"
      '';
      # piper reads the .onnx and expects the same-stem .onnx.json beside
      # it, so the two files must land in one directory.
      packages.x86_64-linux.piper-voice-en = pkgsUnstable.runCommand "piper-voice-en_US-lessac-medium" {} ''
        mkdir -p $out
        cp ${pkgsUnstable.fetchurl {
          url = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx";
          sha256 = "sha256-Xv4J5pkCGHgnr2RuGm6dJp3udp+Yd9F7FrG0buqvAZ8=";
        }} $out/en_US-lessac-medium.onnx
        cp ${pkgsUnstable.fetchurl {
          url = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json";
          sha256 = "sha256-7+GcQXvtBV8taZCCSMa6ZQ+hNbyGiw5quz2hgdq2kKA=";
        }} $out/en_US-lessac-medium.onnx.json
      '';

      # S7: the workerd runtime, packaged from Cloudflare's npm tarballs (no Bazel/clang build,
      # no node shim). The meta tarball's `bin/workerd` is a node wrapper; we overwrite it with
      # the statically-linked platform binary from `@cloudflare/workerd-linux-64` and keep the
      # `workerd.capnp` schema beside it, exactly the npm layout `ecma.rs` expects
      # (`<pkg>/bin/workerd` + `<pkg>/workerd.capnp`). Reproducible: both URLs are pinned with
      # sha256, so the store path is content-addressed and shared with the guest over virtiofs
      # just like unfer-ffi (see `unfer_nixvm/`).
      packages.x86_64-linux.unfer-workerd = pkgsUnstable.stdenv.mkDerivation {
        pname = "unfer-workerd";
        version = workerdVersion;
        src = pkgsUnstable.fetchurl {
          url = "https://registry.npmjs.org/@cloudflare/workerd-linux-64/-/workerd-linux-64-${workerdVersion}.tgz";
          sha256 = "02235d1d5e56a655b587bedc803c75d64e6b5f97cbb13e6cf289d73b1082c17d";
        };
        srcCapnp = pkgsUnstable.fetchurl {
          url = "https://registry.npmjs.org/workerd/-/workerd-${workerdVersion}.tgz";
          sha256 = "78bf07ea96b4b5d4b1f515859fa725712d05f21ab16fc0c7cb1b7b0300b78135";
        };
        dontUnpack = true;
        installPhase = ''
          runHook preInstall
          mkdir -p $out
          # Capnp first (meta tarball: bin/workerd shim + workerd.capnp)...
          tar xzf $srcCapnp -C $out --strip-components=1
          # ...so the platform's real binary overwrites the shim at the same path.
          tar xzf $src -C $out --strip-components=1
          chmod +x $out/bin/workerd
          runHook postInstall
        '';
        meta = {
          description = "Cloudflare workerd runtime (npm tarball, S7 sidecar)";
          homepage = "https://github.com/cloudflare/workerd";
          license = pkgsUnstable.lib.licenses.asl20;
          mainProgram = "workerd";
        };
      };

      # S31: the frozen MM0 toolchain (`mm0-rs` elaborator + `mm0-c` verifier).
      #
      # `logos`' mm0 cross-checks are subprocess checks — `emit::verify_mm0`
      # shells out to `mm0-rs` to compile and `mm0-c` to verify — so they are
      # only as runnable as those two binaries, and `scripts/smoke_gate` reports
      # their absence as a `[gap]` rather than a pass. Provisioning them from
      # the host profile made the gap describe the machine instead of this
      # checkout, which is the wrong signal.
      #
      # Deliberately the SAME pin (repo, rev, both hashes) as ../australVM's
      # `packages.mm0`, which also sources `nixpkgs` at nixos-unstable rev
      # 2786a2a7 — this repo's `nixpkgs-unstable`. Identical inputs mean one
      # build and one store path shared by both repos, so the two checkouts run
      # the same elaborator and cannot disagree about what a certificate proves.
      # Change the rev here and change it there.
      packages.x86_64-linux.mm0 = pkgsUnstable.rustPlatform.buildRustPackage {
        pname = "mm0";
        version = "0.1.0-unstable-2026-09-30";
        src = pkgsUnstable.fetchFromGitHub {
          owner = "digama0";
          repo = "mm0";
          rev = "0d414c0bfdaaeb7fea571895127abc1fa5a3d956";
          hash = "sha256-EIzcXTX6bqhq/IRCDRvHcuXDuKashy+a1p7taUsunBw=";
        };
        # Cargo.toml/Cargo.lock live in mm0-rs/ (a workspace root); the build
        # and the vendored deps both root there.
        cargoRoot = "mm0-rs";
        buildAndTestSubdir = "mm0-rs";
        cargoHash = "sha256-LgqCWvQHPbV/sa5F37kbi3F4DRDewN0ifdAyoBL7ig8=";
        postBuild = ''
          gcc mm0-c/main.c -O2 -o mm0-c-verifier
        '';
        postInstall = ''
          install -Dm755 mm0-c-verifier $out/bin/mm0-c
        '';
      };

      # Voice dialogue shell: parakeet ASR + piper TTS + the `voice/`
      # harness. Deliberately separate from the CUDA default shell — the
      # dialogue loop needs none of that, and `nix develop .#voice` should
      # stay instant. The Gemma side is not packaged here: the harness
      # talks to the already-configured FastFlowLM server on :8081.
      devShells.x86_64-linux.voice = pkgsUnstable.mkShell {
        name = "unfer-voice";
        packages = with pkgsUnstable; [
          sherpa-onnx
          piper-tts
          pipewire   # pw-record / pw-play (the NixOS system pipewire already
                     # provides these on PATH, but the shell must not depend
                     # on system configuration)
          curl
          jq
          python3
          self.packages.x86_64-linux.parakeet-compact
          self.packages.x86_64-linux.piper-voice-en
        ];
        shellHook = ''
          export PARAKEET=${self.packages.x86_64-linux.parakeet-compact}/bin/parakeet
          export PIPER_VOICE=${self.packages.x86_64-linux.piper-voice-en}/en_US-lessac-medium.onnx
          echo "[unfer-voice] parakeet ASR + piper TTS ready — run: ./voice/voice.sh full|speak|listen|type"
        '';
      };

      # Symbolic-CAS shell: Cadabra2 and nothing else. The default shell drags
      # in the CUDA 12.6 closure (~10 GiB of store) for tasks that only run a
      # `.cdb` module; `nix develop .#symbolic -c cadabra2-cli file.cdb` gets
      # the same pinned Cadabra2 the default shell provides (S30), plus the
      # GCC-15 libstdc++ that cadabra2 2.5.x needs at runtime (GLIBCXX_3.4.32).
      devShells.x86_64-linux.symbolic = pkgsUnstable.mkShell {
        name = "unfer-symbolic";
        packages = with pkgsUnstable; [
          cadabra2
          python3
          gcc.cc.lib
        ];
        shellHook = ''
          export LD_LIBRARY_PATH="${pkgsUnstable.gcc.cc.lib}/lib:$LD_LIBRARY_PATH"
          echo "[unfer-symbolic] $(command -v cadabra2-cli)"
        '';
      };

      devShells.x86_64-linux.default = pkgs.mkShell {
        name = "unfer-cuda-12.6";

        # The CUDA toolkit, system utilities, and Haskell tools
        packages = with pkgs; [
          cudaToolkit
          gcc
          gnumake
          pkg-config
          rustup

          # Native build deps the workspace needs to compile at all. Found by
          # running `cargo test --workspace`, not by reading the manifests: each
          # one surfaces as an opaque `-sys` build-script panic rather than as
          # anything recognisably ours.
          #
          #   zlib-ng  unfer_edge's Pingora pulls `libz-ng-sys`. Its pkg-config
          #            probe does not match the `zlib-ng.pc` nixpkgs ships, so it
          #            falls back to building the library from source via cmake.
          #   cmake    therefore load-bearing rather than optional, and it must
          #            come from the unstable channel: zlib-ng 2.3.3's CMake build
          #            fails under 23.05's cmake 3.25.3 (`libz-ng-sys` build script
          #            exits 101 with no diagnostic), which is why these are
          #            `pkgsUnstable.*` and not `pkgs.*`.
          #   pkgconf  23.05's `pkg-config` cannot see the paths above.
          #   python3  interpreter for the stdio/HTTP test fixtures.
          #
          # Lean is deliberately absent: the S29/S31 proof tests are pinned to
          # Lean 4.28.0 by githash (7e01a1bf), which no nixpkgs pin reproduces
          # exactly. Provision it with elan instead -- see docs/LOGOS.md.
          pkgsUnstable.zlib-ng
          pkgsUnstable.cmake
          pkgconf
          python3

          # S30: Cadabra2 symbolic CAS (external subprocess engine).
          pkgsUnstable.cadabra2

          # S31: `mm0-rs` + `mm0-c` for the logos mm0 cross-checks. Same pin as
          # ../australVM (see packages.mm0 above), so both checkouts replay
          # certificates through the same elaborator. Without this the checks
          # self-skip and scripts/smoke_gate reports a `[gap]`; MM0_RS/MM0_C
          # still override the lookup for a host install.
          self.packages.x86_64-linux.mm0

          # WhyML cycle (S36): Why3 proof engine + recommended provers.
          # The probability kernel emits WhyML (uk_whyml_emit) and calls `why3
          # prove`/`why3 extract` as an external subprocess, which compiles to an
          # OCaml module that extends the australVM compiler (cycle closure).
          # Like Cadabra2 (GPL), Why3 and its provers stay subprocess-only so the
          # Rust/OCaml binaries never link their code.
          #
          # The toolchain now comes from the `why3-nixpkgs` input above, which
          # australVM also resolves — one build, one version, one
          # ~/.why3.conf. It did not line up originally: this repo was on why3
          # 1.6.0 and australVM on 1.8.2, so the two ran different engines over
          # .mlw files, and unfer_ocaml.drv — which needs 1.8.x — failed on
          # this repo's own channel while still exiting 0.
          pkgsWhy3.why3
          pkgsWhy3.alt-ergo
          pkgs.z3
          pkgs.cvc5
          
          # Haskell Integration
          haskellEnv
          pkgsUnstable.cabal-install
          pkgsUnstable.haskell-language-server
        ];

        # Prepend the CUDA toolkit libraries to LD_LIBRARY_PATH so
        # the linker picks them up first (the load-bearing Stage 2
        # Gram eigendecomp uses cuSOLVER; the Stage 6 reconstruction
        # uses cuBLAS for the per-row renormalization).
        shellHook = ''
          # gcc-15 libstdc++ (from the unstable channel) FIRST: cadabra2-2.5.14
          # is built against a GCC-15 toolchain and needs GLIBCXX_3.4.32 /
          # CXXABI_1.3.15, which the 23.05 stdenv's gcc-12 libstdc++ lacks
          # (runtime failure: "GLIBCXX_3.4.32 not found"). Prepend it so the
          # symbolic-CAS subprocess (prob_kernel::symbolic) loads a compatible
          # libstdc++ instead of the older one from stdenv.cc.cc. It is ABI-
          # backward-compatible, so all other tools keep working.
          export LD_LIBRARY_PATH="${cudaToolkit}/lib:${pkgsUnstable.gcc.cc.lib}/lib:${pkgs.stdenv.cc.cc.lib}/lib:$LD_LIBRARY_PATH"
          export CUDA_HOME="${cudaToolkit}"
          # cudarc's build.rs (candle-core's CUDA backend) locates the toolkit
          # via CUDA_ROOT/CUDA_PATH/CUDA_TOOLKIT_ROOT_DIR — NOT CUDA_HOME — plus
          # nvcc on PATH. Without these, `--all-features` fails at compile time
          # with "Unable to find `include/cuda.h` under any of: [...]".
          export CUDA_ROOT="${cudaToolkit}"
          export CUDA_PATH="${cudaToolkit}"
          export CUDA_TOOLKIT_ROOT_DIR="${cudaToolkit}"
          # bindgen_cuda (candle's CUDA-kernel codegen) queries `nvidia-smi` for
          # the compute capability unless CUDA_COMPUTE_CAP is set. Machines
          # without an NVIDIA GPU (e.g. AMD-only hosts) have no nvidia-smi, so
          # pin a capability to keep `--features cuda` builds working; 75
          # (Turing) is safe because nvcc 12.6 supports sm_75..sm_120.
          export CUDA_COMPUTE_CAP="75"
          export PATH="${cudaToolkit}/bin:$PATH"

          # ── H11 subprocess tool roots (docs/LOGOS_MM0.md) ──────────────────
          # mm0, Why3 and Cadabra2 are subprocess-only, so nothing in the built
          # binaries references their store paths and `nix store gc` can delete
          # them out from under the gates. scripts/nix-tool-roots pins them as
          # indirect roots under .nix-roots/; put those first on PATH so the
          # shell runs exactly the pinned tools (the same store paths this
          # closure carries until a collection, the rooted ones after). The
          # lookup is by git toplevel, so it still works from a subdirectory.
          unfer_repo=$(git rev-parse --show-toplevel 2>/dev/null || echo "$PWD")
          unfer_roots="$unfer_repo/.nix-roots"
          if [ -d "$unfer_roots/mm0/bin" ] || [ -d "$unfer_roots/why3/bin" ] \
              || [ -d "$unfer_roots/cadabra/bin" ]; then
            for unfer_tool in mm0 why3 cadabra; do
              if [ -d "$unfer_roots/$unfer_tool/bin" ]; then
                PATH="$unfer_roots/$unfer_tool/bin:$PATH"
              fi
            done
            export PATH
            if [ -x "$unfer_roots/cadabra/bin/cadabra2-cli" ]; then
              export CADABRA_CLI="$unfer_roots/cadabra/bin/cadabra2-cli"
            fi
            echo "[unfer-cuda-shell] H11 tool roots on PATH (mm0, why3, cadabra2) from $unfer_roots"
          else
            echo "[unfer-cuda-shell] no $unfer_roots — run ./scripts/nix-tool-roots so nix store gc cannot delete mm0/why3/cadabra2"
          fi

          # Why3 reads its prover table from $WHY3CONFIG. A user-level
          # ~/.why3.conf names the prover paths of whatever generation was
          # current when it was detected, so a collection leaves `why3 prove`
          # answering `No prover in ~/.why3.conf corresponds to "alt-ergo"` and
          # the whyml tests failing for a reason unrelated to the change under
          # test. Keep the table project-local, and regenerate it whenever a
          # prover binary it names has gone away or was detected from some other
          # PATH than the rooted toolchain.
          # An explicit WHY3CONFIG from the caller wins; only an unset one is
          # pointed at the project-local table.
          if [ -n "$WHY3CONFIG" ]; then
            unfer_why3_managed=0
            echo "[unfer-cuda-shell] WHY3CONFIG=$WHY3CONFIG (kept as given)"
          else
            unfer_why3_managed=1
            export WHY3CONFIG="$unfer_repo/target/tmp/why3.conf"
            mkdir -p "$unfer_repo/target/tmp"
          fi
          if [ "$unfer_why3_managed" = 1 ] && command -v why3 >/dev/null 2>&1; then
            unfer_provers=$(sed -n 's|^path = "\(.*\)"$|\1|p' "$WHY3CONFIG" 2>/dev/null)
            unfer_why3_stale=0
            if [ -z "$unfer_provers" ]; then
              unfer_why3_stale=1
            else
              while IFS= read -r unfer_prover; do
                if [ ! -x "$unfer_prover" ]; then
                  # The generation it was detected in is gone (or moved).
                  unfer_why3_stale=1
                elif [ -d "$unfer_roots/why3/bin" ]; then
                  # Detected from some other PATH (a stray `result-why3`
                  # out-link, ~/.why3.conf-era paths): rebuild it from the
                  # rooted toolchain, whose prover paths are the durable ones.
                  case "$unfer_prover" in
                    "$unfer_roots/why3/bin/"*) ;;
                    *) unfer_why3_stale=1 ;;
                  esac
                fi
              done < <(printf '%s\n' "$unfer_provers")
            fi
            if [ "$unfer_why3_stale" = 1 ]; then
              if why3 config detect >/dev/null 2>&1; then
                echo "[unfer-cuda-shell] regenerated $WHY3CONFIG (why3 prover table)"
              else
                echo "[unfer-cuda-shell] why3 config detect failed; $WHY3CONFIG may be stale" >&2
              fi
            fi
          fi
          echo "[unfer-cuda-shell] CUDA ${cudaToolkit.version or "12.6"} on LD_LIBRARY_PATH"
          echo "[unfer-cuda-shell] CUDA_ROOT/CUDA_PATH set for cudarc/candle-core build-time detection"
          echo "[unfer-cuda-shell] Haskell environment with Egison loaded"
        '';

        # NO RUSTUP_TOOLCHAIN here on purpose (same rule as velysterm's
        # flake): it used to be "stable", which *overrides* rust-toolchain.toml
        # (the env var beats the toolchain file), so `nix develop` silently ran
        # stable while CI ran the pinned compiler — two toolchains, two clippy
        # lint sets. rustup resolves rust-toolchain.toml from the cwd, so the
        # shell and CI agree by construction.
      };
    };
}