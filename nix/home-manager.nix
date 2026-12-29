self:
{
  config,
  lib,
  pkgs,
  ...
}:

let
  cfg = config.services.wingsuit;

  daemonArgs = [
    (lib.getExe cfg.package)
    "run"
    "--${cfg.mode}"
    "--provider"
    cfg.provider
    "--takeover-profile"
    cfg.takeoverProfile
  ]
  ++ lib.optionals (cfg.model != null) [
    "--model"
    cfg.model
  ]
  ++ lib.optionals (cfg.baseUrl != null) [
    "--base-url"
    cfg.baseUrl
  ]
  ++ lib.optionals (cfg.output != null) [
    "--output"
    cfg.output
  ]
  ++ lib.optional cfg.decisionMonitor "--decision-monitor"
  ++ lib.optional cfg.voice.enable "--voice"
  ++ lib.optionals (cfg.voice.modelDir != null) [
    "--asr-model-dir"
    cfg.voice.modelDir
  ]
  ++ cfg.extraArgs;
in
{
  options.services.wingsuit = {
    enable = lib.mkEnableOption "Wingsuit Wayland desktop control and overlay daemon";

    package = lib.mkOption {
      type = lib.types.package;
      default = self.packages.${pkgs.stdenv.hostPlatform.system}.default;
      defaultText = lib.literalExpression "self.packages.\${pkgs.stdenv.hostPlatform.system}.default";
      description = "Wingsuit package to install and run.";
    };

    mode = lib.mkOption {
      type = lib.types.enum [
        "dry-run"
        "guide"
        "armed"
      ];
      default = "dry-run";
      description = "Default actuation mode for the Wingsuit daemon.";
    };

    provider = lib.mkOption {
      type = lib.types.enum [
        "gemini"
        "gemini-live"
        "openai-compat"
        "demo"
      ];
      default = "gemini";
      description = "Inference backend provider passed via --provider.";
    };

    model = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = "Optional model identifier passed via --model.";
    };

    baseUrl = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = "Optional provider base URL passed via --base-url.";
    };

    output = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = "Optional Wayland output name passed via --output.";
    };

    takeoverProfile = lib.mkOption {
      type = lib.types.enum [
        "standard"
        "assistive"
      ];
      default = "standard";
      description = "Pointer-drift takeover sensitivity profile passed via --takeover-profile.";
    };

    decisionMonitor = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Whether to enable parallel visual safety monitoring (--decision-monitor).";
    };

    voice = {
      enable = lib.mkOption {
        type = lib.types.bool;
        default = false;
        description = "Whether to enable local RAM-only microphone capture, VAD, and ASR (--voice).";
      };

      modelDir = lib.mkOption {
        type = lib.types.nullOr lib.types.str;
        default = null;
        description = "Optional directory containing ONNX voice models (--asr-model-dir).";
      };
    };

    geminiApiKeyFile = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = "Path to a file containing the Gemini API key, exposed via GEMINI_API_KEY_FILE.";
    };

    extraArgs = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ ];
      description = "Additional command-line arguments appended to wingsuit run.";
    };

    niri = {
      enable = lib.mkOption {
        type = lib.types.bool;
        default = false;
        description = "Whether to write ~/.config/wingsuit/niri.kdl with overlay privacy rules and abort bind.";
      };
    };

    hyprland = {
      enable = lib.mkOption {
        type = lib.types.bool;
        default = false;
        description = "Whether to write ~/.config/wingsuit/hyprland.conf with overlay rules and abort bind.";
      };
    };
  };

  config = lib.mkIf cfg.enable {
    home.packages = [ cfg.package ];

    systemd.user.services.wingsuit = {
      Unit = {
        Description = "Wingsuit Wayland desktop control and overlay daemon";
        PartOf = [ "graphical-session.target" ];
        After = [ "graphical-session.target" ];
        ConditionEnvironment = "WAYLAND_DISPLAY";
      };

      Service = {
        ExecStart = lib.escapeShellArgs daemonArgs;
        Restart = "on-failure";
        Environment = lib.mkIf (cfg.geminiApiKeyFile != null) [
          "GEMINI_API_KEY_FILE=${cfg.geminiApiKeyFile}"
        ];
      };

      Install = {
        WantedBy = [ "graphical-session.target" ];
      };
    };

    xdg.configFile = {
      "wingsuit/niri.kdl" = lib.mkIf cfg.niri.enable {
        text = ''
          layer-rule {
              match namespace="^wingsuit-overlay$"
              block-out-from "screencast" kind="hide"
          }

          binds {
              Super+Escape { spawn "wingsuit" "abort"; }
          }
        '';
      };

      "wingsuit/hyprland.conf" = lib.mkIf cfg.hyprland.enable {
        text = ''
          layerrule = noanim, wingsuit-overlay
          bind = SUPER, Escape, exec, wingsuit abort
        '';
      };
    };
  };
}
