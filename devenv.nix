# Repository development environment, formatting, linting, and Gate hooks.
{
  config,
  lib,
  pkgs,
  inputs,
  ...
}:

let
  stablePkgs = inputs.nixpkgs-stable.legacyPackages.${pkgs.stdenv.hostPlatform.system};
  rustToolchain = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;

  # Sync native C libraries (`pipewire`, `libxkbcommon`, `libclang`) from flake.lock
  # so `devenv shell` and `flake.nix` always compile against the exact same C ABI.
  flakeLock = builtins.fromJSON (builtins.readFile ./flake.lock);
  flakeNixpkgsNode = flakeLock.nodes.${flakeLock.nodes.${flakeLock.root}.inputs.nixpkgs};
  buildPkgs = import (builtins.fetchTree flakeNixpkgsNode.locked).outPath {
    system = pkgs.stdenv.hostPlatform.system;
  };

  pkgConfigPath = lib.makeSearchPath "lib/pkgconfig" [
    buildPkgs.pipewire.dev
    buildPkgs.libxkbcommon.dev
    buildPkgs.libglvnd.dev
  ];
  libclangPath = "${buildPkgs.llvmPackages.libclang.lib}/lib";
  ortDylibPath = "${buildPkgs.onnxruntime}/lib/libonnxruntime.so";
  clangResourceInclude = "${buildPkgs.llvmPackages.clang-unwrapped.lib}/lib/clang/${lib.versions.major buildPkgs.llvmPackages.clang-unwrapped.version}/include";
  bindgenExtraClangArgs = "-isystem ${clangResourceInclude} -isystem ${buildPkgs.glibc.dev}/include";

  # A stale lock must not fail unrelated work, so check a lock only when it
  # differs from the merge-base with origin/master. Skip before origin/master exists.
  lockPolicyCheck = lockFile: policy: {
    exec = ''
      NIX_FLAKE_CHECKER_NO_TELEMETRY=true ${
        lib.concatStringsSep " " (lib.mapAttrsToList (name: value: "${name}=${value}") policy)
      } \
        ${lib.getExe pkgs.flake-checker} --fail-mode "$DEVENV_ROOT/${lockFile}"
    '';
    status = ''
      if ! ${lib.getExe pkgs.git} -C "$DEVENV_ROOT" rev-parse --verify origin/master >/dev/null 2>&1; then
        exit 0
      fi
      base=$(${lib.getExe pkgs.git} -C "$DEVENV_ROOT" merge-base HEAD origin/master) &&
        ${lib.getExe pkgs.git} -C "$DEVENV_ROOT" diff --quiet "$base" -- ${lockFile}
    '';
    before = [ "devenv:enterTest" ];
  };

  shellDialect = "bash";

  # Tombi discovers config from the working directory; bind both binary and config
  # into the formatter name so treefmt invalidates its cache on updates.
  tombiFormatter = "tombi-${
    builtins.substring 0 12 (
      builtins.hashString "sha256" "${pkgs.tombi}:${config.files."tombi.toml".file}"
    )
  }";

  prettierExtensions = [
    "yaml"
    "yml"
    "json"
  ];

  rustHookFiles = "\\.rs$|(^|/)Cargo\\.(toml|lock)$|^(clippy|deny|rust-toolchain)\\.toml$|^\\.config/nextest\\.toml$|^devenv\\.(nix|yaml|lock)$";
  rustEnvironment = ''
    export PATH="${
      lib.makeBinPath [
        rustToolchain
        pkgs.cargo-nextest
        pkgs.mold
        buildPkgs.pkg-config
      ]
    }:$PATH"
    export PKG_CONFIG_PATH="${pkgConfigPath}''${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
    export LIBCLANG_PATH="${libclangPath}"
    export BINDGEN_EXTRA_CLANG_ARGS="${bindgenExtraClangArgs}"
    export ORT_DYLIB_PATH="${ortDylibPath}"
  '';
in

{
  languages.rust = {
    enable = true;
    toolchainFile = ./rust-toolchain.toml;
    mold.enable = true;
  };

  treefmt = {
    enable = true;
    config = {
      programs = {
        nixfmt.enable = true;
        rustfmt = {
          enable = true;
          package = rustToolchain;
        };
        prettier = {
          enable = true;
          includes = map (extension: "*.${extension}") prettierExtensions;
        };
        shfmt = {
          enable = true;
          indent_size = 2;
          simplify = true;
        };
        rumdl-format.enable = true;
      };
      settings.formatter = {
        ${tombiFormatter} = {
          command = lib.getExe pkgs.tombi;
          options = [
            "format"
            "--offline"
          ];
          includes = [ "*.toml" ];
        };
        prettier.options = [
          "--config"
          (toString config.files.".prettierrc.json".file)
        ];
        rumdl-format.options = [
          "--config"
          (toString config.files.".rumdl.toml".file)
        ];
        shfmt.options = [
          "-ln"
          shellDialect
        ];
      };
    };
  };

  # Devenv owns these ignored config files so editors, treefmt, and hooks stay aligned.
  files = {
    "tombi.toml".toml = {
      schema.enabled = false;
    };
    ".rumdl.toml".toml = {
      MD013 = {
        line-length = 80;
        reflow = true;
        reflow-mode = "semantic-line-breaks";
        code-blocks = false;
        code-spans = false;
      };
    };
    ".prettierrc.json".json = {
      embeddedLanguageFormatting = "off";
    };
    ".prettierignore".text = lib.concatStringsSep "\n" (
      [
        "**/*"
        "!**/"
      ]
      ++ map (extension: "!**/*.${extension}") prettierExtensions
      ++ [ "" ]
    );
    ".yamllint".text = ''
      ---
      extends: default
      rules:
        line-length: disable
        comments:
          min-spaces-from-content: 1
        braces:
          max-spaces-inside: 1
    '';
    ".editorconfig".text = ''
      root = true

      [{*.sh,*.bash,*.envrc,*.envrc.*}]
      shell_variant = ${shellDialect}
      indent_style = space
      indent_size = ${toString config.treefmt.config.programs.shfmt.indent_size}
      simplify = ${lib.boolToString config.treefmt.config.programs.shfmt.simplify}
    '';
    ".shellcheckrc".text = ''
      shell=${shellDialect}
      external-sources=true
      enable=check-extra-masked-returns
      enable=check-set-e-suppressed
      enable=check-unassigned-uppercase
    '';
  };

  scripts = {
    rust-lint = {
      description = "Run Clippy across the entire Cargo workspace with warnings denied";
      exec = ''
        ${rustEnvironment}
        set -euo pipefail
        cd ${lib.escapeShellArg config.devenv.root}
        cargo clippy --workspace --all-targets -- -D warnings "$@"
        cargo clippy --workspace --all-targets --features cuda -- -D warnings "$@"
      '';
    };
    rust-test = {
      description = "Run fast workspace tests with cargo-nextest plus doctests";
      exec = ''
        ${rustEnvironment}
        set -euo pipefail
        cd ${lib.escapeShellArg config.devenv.root}
        cargo nextest run --workspace "$@"
        cargo test --doc --workspace
      '';
    };
    rust-deny = {
      description = "Check Cargo licenses, bans, and sources (offline when cached)";
      exec = ''
        ${rustEnvironment}
        set -euo pipefail
        cd ${lib.escapeShellArg config.devenv.root}
        if cargo metadata --offline --locked --format-version 1 >/dev/null 2>&1; then
          ${lib.getExe pkgs.cargo-deny} --offline --locked check bans licenses sources "$@"
        else
          ${lib.getExe pkgs.cargo-deny} --locked check bans licenses sources "$@"
        fi
      '';
    };
    nix-checks = {
      description = "Build every flake check; pass a revision to check that commit";
      exec = ''
        set -euo pipefail
        cd ${lib.escapeShellArg config.devenv.root}
        flake=.
        if (( $# > 0 )); then
          flake="git+file:.?rev=$(${lib.getExe pkgs.git} rev-parse --verify "$1^{commit}")"
          if [[ "$(${lib.getExe pkgs.git} rev-parse --is-shallow-repository)" == true ]]; then
            flake+="&shallow=1"
          fi
        fi
        nix build --no-link --no-update-lock-file "$flake#lib.gate.${pkgs.stdenv.hostPlatform.system}"
      '';
    };
  };

  packages = [
    buildPkgs.libglvnd
    buildPkgs.libxkbcommon
    buildPkgs.pipewire
    buildPkgs.pkg-config
  ]
  ++ (with pkgs; [
    cargo-deny
    cargo-nextest
    flake-checker
    git
    jq
    nixd
    prettier
    shfmt
    tombi
  ]);

  env = {
    PKG_CONFIG_PATH = pkgConfigPath;
    LIBCLANG_PATH = libclangPath;
    BINDGEN_EXTRA_CLANG_ARGS = bindgenExtraClangArgs;
    ORT_DYLIB_PATH = ortDylibPath;
  }
  // lib.optionalAttrs config.devenv.isTesting {
    TREEFMT_CI = "true";
  };

  tasks = {
    "nix:checks" = {
      exec = lib.getExe config.scripts.nix-checks.scriptPackage;
      after = [ "devenv:git-hooks:run" ];
      before = [ "devenv:enterTest" ];
    };
    "devenv:git-hooks:run" = {
      after = [ "devenv:treefmt:run" ];
      # `nix:checks` runs `wingsuit-clippy` and `wingsuit-deny` hermetically via crane;
      # skip those duplicate hooks only during `devenv test` without altering local git hooks.
      env = lib.optionalAttrs config.devenv.isTesting {
        PREK_SKIP = lib.concatStringsSep "," [
          "rust-lint"
          "rust-deny"
        ];
      };
    };
    "check:flake-lock" = lockPolicyCheck "flake.lock" { };
    "check:devenv-lock" = lockPolicyCheck "devenv.lock" {
      NIX_FLAKE_CHECKER_CHECK_OWNER = "false";
      NIX_FLAKE_CHECKER_CHECK_SUPPORTED = "false";
    };
  };

  git-hooks.hooks = {
    trim-trailing-whitespace = {
      enable = true;
      exclude_types = [
        "markdown"
        "diff"
      ];
      before = [ "end-of-file-fixer" ];
    };
    end-of-file-fixer = {
      enable = true;
      excludes = [ "^devenv\\.lock$" ];
      before = [ "treefmt" ];
    };
    check-added-large-files.enable = true;
    check-merge-conflicts = {
      enable = true;
      args = [ "--assume-in-merge" ];
    };
    gitleaks.enable = true;
    treefmt = {
      enable = true;
      settings.fail-on-change = true;
    };
    rust-lint = {
      enable = true;
      name = "cargo clippy";
      package = config.scripts.rust-lint.scriptPackage;
      entry = lib.getExe config.scripts.rust-lint.scriptPackage;
      files = rustHookFiles;
      pass_filenames = false;
      after = [ "treefmt" ];
    };
    rust-deny = {
      enable = true;
      name = "cargo-deny";
      package = config.scripts.rust-deny.scriptPackage;
      entry = lib.getExe config.scripts.rust-deny.scriptPackage;
      files = "(^|/)Cargo\\.(toml|lock)$|^deny\\.toml$";
      pass_filenames = false;
      after = [ "rust-lint" ];
    };
    nix-checks = {
      enable = true;
      name = "Nix checks";
      entry = toString (
        pkgs.writeShellScript "nix-checks-pushed" ''
          exec ${lib.getExe config.scripts.nix-checks.scriptPackage} \
            "''${PRE_COMMIT_TO_REF:?pre-push needs the pushed commit}"
        ''
      );
      always_run = true;
      pass_filenames = false;
      stages = [ "pre-push" ];
    };
    rumdl = {
      enable = true;
      always_run = true;
      pass_filenames = false;
      args = [ "." ];
      after = [ "treefmt" ];
    };
    deadnix = {
      enable = true;
      after = [ "treefmt" ];
    };
    statix = {
      enable = true;
      after = [ "treefmt" ];
    };
    actionlint = {
      enable = true;
      after = [ "treefmt" ];
    };
    zizmor = {
      enable = true;
      after = [ "treefmt" ];
      args = [
        "--offline"
        "--strict-collection"
        "--persona"
        "pedantic"
        "--min-confidence"
        "medium"
        "--no-config"
        "--no-progress"
        "--collect"
        "workflows"
        "actions"
        "dependabot"
        "--"
        "."
      ];
      files = "^\\.github/|\\.ya?ml$|^devenv\\.(nix|lock)$";
      types = [ "file" ];
      pass_filenames = false;
    };
    shellcheck = {
      enable = true;
      after = [ "treefmt" ];
      files = "\\.(sh|bash)$|\\.envrc(\\..*)?$";
      types = [ "file" ];
    };
    yamllint = {
      enable = true;
      after = [ "treefmt" ];
      settings.configPath = toString config.files.".yamllint".file;
    };
    tombi = {
      enable = true;
      package = pkgs.tombi;
      entry = "${lib.getExe pkgs.tombi} lint --offline";
      files = "\\.toml$";
      types = [ "file" ];
      after = [ "treefmt" ];
    };
    convco = {
      enable = true;
      # The Rust setup hook disables vendored libgit2, but this package lacks
      # the experimental system library. Retest after the derivation changes.
      # https://github.com/NixOS/nixpkgs/pull/585314
      package =
        lib.warnIf (pkgs.convco.drvPath != "/nix/store/ls42rkd833f6s30x2rz3ajlals4vhlrv-convco-0.7.2.drv")
          ''
            devenv's regular convco derivation has changed since the stable fallback was added.
            Build and smoke-test pkgs.convco; if fixed, remove the convco package override
            and the nixpkgs-stable input from devenv.yaml and devenv.lock. Otherwise update
            the known-broken derivation only after reproducing the new failure.
          ''
          stablePkgs.convco;
    };
  };
}
