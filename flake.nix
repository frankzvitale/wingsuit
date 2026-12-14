{
  description = "Wingsuit — low-latency open-source desktop control and overlay daemon for Wayland Linux";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    {
      self,
      nixpkgs,
    }:
    let
      inherit (nixpkgs) lib;
      systems = [ "x86_64-linux" ];
      forAllSystems = lib.genAttrs systems;

      mkWingsuit =
        {
          pkgs,
          cudaSupport ? false,
        }:
        pkgs.rustPlatform.buildRustPackage {
          pname = if cudaSupport then "wingsuit-cuda" else "wingsuit";
          version = "0.1.0";

          src = lib.fileset.toSource {
            root = ./.;
            fileset = lib.fileset.unions [
              ./Cargo.toml
              ./Cargo.lock
              ./crates
            ];
          };

          cargoLock.lockFile = ./Cargo.lock;

          cargoBuildFlags = [
            "-p"
            "wingsuit"
          ];
          cargoTestFlags = [ "--workspace" ];
          buildFeatures = lib.optionals cudaSupport [ "cuda" ];

          meta = {
            description = "Low-latency desktop control and overlay daemon for Wayland Linux";
            license = lib.licenses.mit;
            mainProgram = "wingsuit";
            platforms = lib.platforms.linux;
          };
        };
    in
    {
      packages = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          pkgsUnfree = import nixpkgs {
            inherit system;
            config.allowUnfree = true;
          };
        in
        {
          default = mkWingsuit {
            inherit pkgs;
            cudaSupport = false;
          };
          wingsuit = self.packages.${system}.default;
          wingsuit-cuda = mkWingsuit {
            pkgs = pkgsUnfree;
            cudaSupport = true;
          };
        }
      );

      # Every check must be cheap or cached: docs/gate.md.
      # Keep the default Gate 100% free and CPU-only; build wingsuit-cuda explicitly.
      checks = forAllSystems (system: {
        wingsuit = self.packages.${system}.default;
      });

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
