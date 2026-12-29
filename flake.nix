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
      homeManagerModules.default = import ./nix/home-manager.nix self;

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
          hmMockModule = {
            options = {
              home.packages = lib.mkOption {
                type = lib.types.listOf lib.types.package;
                default = [ ];
              };
              systemd.user.services = lib.mkOption {
                type = lib.types.attrsOf (
                  lib.types.submodule {
                    options = {
                      Unit = lib.mkOption {
                        type = lib.types.attrsOf lib.types.anything;
                        default = { };
                      };
                      Service = lib.mkOption {
                        type = lib.types.attrsOf lib.types.anything;
                        default = { };
                      };
                      Install = lib.mkOption {
                        type = lib.types.attrsOf lib.types.anything;
                        default = { };
                      };
                    };
                  }
                );
                default = { };
              };
              xdg.configFile = lib.mkOption {
                type = lib.types.attrsOf (
                  lib.types.submodule {
                    options.text = lib.mkOption {
                      type = lib.types.nullOr lib.types.str;
                      default = null;
                    };
                  }
                );
                default = { };
              };
            };
            config._module.args = {
              inherit pkgs;
            };
          };
          evalHm =
            extraConfig:
            lib.evalModules {
              modules = [
                hmMockModule
                self.homeManagerModules.default
                extraConfig
              ];
            };
          mockWingsuitPkg = pkgs.writeShellScriptBin "wingsuit" "";
          hmMinimal = evalHm {
            services.wingsuit.enable = true;
          };
          hmFull = evalHm {
            services.wingsuit = {
              enable = true;
              package = mockWingsuitPkg;
              mode = "armed";
              provider = "openai-compat";
              model = "qwen3-vl:2b-instruct";
              baseUrl = "http://127.0.0.1:11434/v1";
              output = "DP-1";
              takeoverProfile = "assistive";
              decisionMonitor = true;
              voice = {
                enable = true;
                modelDir = "/var/lib/wingsuit/models";
              };
              geminiApiKeyFile = "/run/secrets/gemini-api-key";
              extraArgs = [ "--no-overlay" ];
              niri.enable = true;
              hyprland.enable = true;
            };
          };
          hmMinimalService = hmMinimal.config.systemd.user.services.wingsuit;
          hmFullService = hmFull.config.systemd.user.services.wingsuit;
          hmNiriText = hmFull.config.xdg.configFile."wingsuit/niri.kdl".text;
          hmHyprlandText = hmFull.config.xdg.configFile."wingsuit/hyprland.conf".text;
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
          wingsuit-hm-module =
            assert hmMinimal.config.services.wingsuit.package == self.packages.${system}.default;
            assert !(hmMinimalService.Service ? Environment);
            assert hmMinimalService.Unit.ConditionEnvironment == "WAYLAND_DISPLAY";
            assert hmMinimalService.Unit.PartOf == [ "graphical-session.target" ];
            assert hmMinimalService.Unit.After == [ "graphical-session.target" ];
            assert hmMinimalService.Install.WantedBy == [ "graphical-session.target" ];
            assert lib.hasInfix "run --dry-run --provider gemini --takeover-profile standard"
              hmMinimalService.Service.ExecStart;
            assert !(hmMinimal.config.xdg.configFile ? "wingsuit/niri.kdl");
            assert !(hmMinimal.config.xdg.configFile ? "wingsuit/hyprland.conf");
            assert hmFull.config.home.packages == [ mockWingsuitPkg ];
            assert hmFullService.Service.Restart == "on-failure";
            assert
              hmFullService.Service.Environment == [
                "GEMINI_API_KEY_FILE=/run/secrets/gemini-api-key"
              ];
            assert lib.hasInfix
              "run --armed --provider openai-compat --takeover-profile assistive --model qwen3-vl:2b-instruct --base-url http://127.0.0.1:11434/v1 --output DP-1 --decision-monitor --voice --asr-model-dir /var/lib/wingsuit/models --no-overlay"
              hmFullService.Service.ExecStart;
            assert lib.hasInfix "block-out-from \"screencast\" kind=\"hide\"" hmNiriText;
            assert lib.hasInfix "Super+Escape" hmNiriText;
            assert lib.hasInfix "wingsuit-overlay" hmHyprlandText;
            assert lib.hasInfix "wingsuit abort" hmHyprlandText;
            pkgs.runCommand "wingsuit-hm-module"
              {
                execStart = hmFullService.Service.ExecStart;
                niriConfig = hmNiriText;
                hyprlandConfig = hmHyprlandText;
              }
              ''
                mkdir -p "$out"
                printf '%s\n' "$execStart" > "$out/exec-start"
                printf '%s\n' "$niriConfig" > "$out/niri.kdl"
                printf '%s\n' "$hyprlandConfig" > "$out/hyprland.conf"
              '';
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
