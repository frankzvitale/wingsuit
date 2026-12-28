{
  description = "Wingsuit — low-latency open-source desktop control and overlay daemon for Wayland Linux";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    crane.url = "github:ipetkov/crane";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      crane,
      rust-overlay,
    }:
    let
      inherit (nixpkgs) lib;
      systems = [ "x86_64-linux" ];
      forAllSystems = lib.genAttrs systems;
      workspaceVersion = (lib.importTOML ./Cargo.toml).workspace.package.version;

      mkPkgs =
        {
          system,
          allowUnfree ? false,
        }:
        import nixpkgs {
          inherit system;
          overlays = [ rust-overlay.overlays.default ];
          config = lib.optionalAttrs allowUnfree { allowUnfree = true; };
        };

      mkCrane =
        pkgs:
        let
          rustToolchain = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;
          craneLib = (crane.mkLib pkgs).overrideToolchain (_: rustToolchain);
          src = lib.fileset.toSource {
            root = ./.;
            fileset = lib.fileset.unions [
              ./.config
              ./Cargo.toml
              ./Cargo.lock
              ./clippy.toml
              ./deny.toml
              ./crates
            ];
          };
          clangResourceInclude = "${pkgs.llvmPackages.clang-unwrapped.lib}/lib/clang/${lib.versions.major pkgs.llvmPackages.clang-unwrapped.version}/include";
        in
        {
          inherit craneLib;
          commonArgs = {
            inherit src;
            version = workspaceVersion;
            strictDeps = true;
            # Explicit deterministic bindgen environment instead of `bindgenHook` (which appends
            # per-derivation `$NIX_CFLAGS_COMPILE`), preventing `bindgen`, `libspa-sys`, and
            # `pipewire-sys` from recompiling in every downstream Crane check.
            LIBCLANG_PATH = "${pkgs.llvmPackages.libclang.lib}/lib";
            BINDGEN_EXTRA_CLANG_ARGS = "-isystem ${clangResourceInclude} -isystem ${pkgs.glibc.dev}/include";
            nativeBuildInputs = [
              pkgs.pkg-config
            ];
            buildInputs = [
              pkgs.pipewire
              pkgs.libxkbcommon
              pkgs.libglvnd
            ];
          };
        };

      mkPackageSet =
        {
          pkgs,
          cudaSupport ? false,
        }:
        let
          craneCtx = mkCrane pkgs;
          pname = if cudaSupport then "wingsuit-cuda" else "wingsuit";
          featureFlags = lib.optionalString cudaSupport " --features cuda";
          onnxruntime =
            if cudaSupport then pkgs.onnxruntime.override { cudaSupport = true; } else pkgs.onnxruntime;
          args = craneCtx.commonArgs // {
            inherit pname;
            cargoExtraArgs = if cudaSupport then "--locked -p wingsuit --features cuda" else "--locked";
          };
          cargoArtifacts = craneCtx.craneLib.buildDepsOnly args;
          package = craneCtx.craneLib.buildPackage (
            args
            // {
              inherit cargoArtifacts;
              cargoExtraArgs = "--locked -p wingsuit${featureFlags}";
              doCheck = false;
              nativeBuildInputs =
                args.nativeBuildInputs
                ++ [ pkgs.makeWrapper ]
                ++ lib.optionals cudaSupport [ pkgs.autoAddDriverRunpath ];
              postInstall = ''
                wrapProgram "$out/bin/wingsuit" \
                  --set-default ORT_DYLIB_PATH "${onnxruntime}/lib/libonnxruntime.so" \
                  --prefix LD_LIBRARY_PATH : "${onnxruntime}/lib"
              '';
              meta = {
                description = "Low-latency desktop control and overlay daemon for Wayland Linux";
                license = lib.licenses.mit;
                mainProgram = "wingsuit";
                platforms = lib.platforms.linux;
              };
            }
          );
        in
        {
          inherit (craneCtx) craneLib commonArgs;
          inherit cargoArtifacts package;
        };
    in
    {
      packages = forAllSystems (
        system:
        let
          cpu = mkPackageSet {
            pkgs = mkPkgs { inherit system; };
            cudaSupport = false;
          };
          cuda = mkPackageSet {
            pkgs = mkPkgs {
              inherit system;
              allowUnfree = true;
            };
            cudaSupport = true;
          };
        in
        {
          default = cpu.package;
          wingsuit = cpu.package;
          wingsuit-cuda = cuda.package;
        }
      );

      # Every check must be cheap or cached: docs/gate.md.
      # Keep the default Gate 100% free and CPU-only; build wingsuit-cuda explicitly.
      checks = forAllSystems (
        system:
        let
          pkgs = mkPkgs { inherit system; };
          cpu = mkPackageSet {
            inherit pkgs;
            cudaSupport = false;
          };
          workspaceArgs = cpu.commonArgs // {
            pname = "wingsuit-workspace";
            inherit (cpu) cargoArtifacts;
          };
        in
        {
          wingsuit = cpu.package;
          wingsuit-clippy = cpu.craneLib.cargoClippy (
            workspaceArgs
            // {
              cargoClippyExtraArgs = "--workspace --all-targets -- -D warnings";
            }
          );
          wingsuit-clippy-cuda = cpu.craneLib.cargoClippy (
            workspaceArgs
            // {
              pname = "wingsuit-workspace-cuda";
              cargoClippyExtraArgs = "--workspace --all-targets --features cuda -- -D warnings";
            }
          );
          wingsuit-nextest = cpu.craneLib.cargoNextest (
            workspaceArgs
            // {
              SSL_CERT_FILE = "${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt";
              cargoNextestExtraArgs = "--workspace --profile ci";
            }
          );
          wingsuit-doctest = cpu.craneLib.cargoDocTest workspaceArgs;
          wingsuit-deny = cpu.craneLib.cargoDeny {
            inherit (workspaceArgs)
              src
              version
              pname
              strictDeps
              ;
            cargoDenyExtraArgs = "--locked";
          };
        }
      );

      # One installable for `nix-checks`; inside `checks` it would contain itself.
      lib.gate = forAllSystems (
        system:
        let
          checks = lib.mapAttrs (
            name: check:
            if lib.isDerivation check then check else throw "checks.${system}.${name} is not a derivation."
          ) self.checks.${system};
        in
        nixpkgs.legacyPackages.${system}.linkFarm "gate" checks
      );
    };
}
