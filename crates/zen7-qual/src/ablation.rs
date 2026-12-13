//! Phase II §5 — Contamination Ablation Matrix (Arms A–H), Corporate Bleed & Domain Isolation
//! Detector, and Factual Regression Controls.

use crate::engine_client::{ChatMessage, ChatRequest, EngineClient, EngineError};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;
use std::sync::OnceLock;

/// Canonical ablation arm identifiers A through H (Phase II §5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ArmId {
    A,
    B,
    C,
    D,
    E,
    F,
    G,
    H,
}

impl ArmId {
    pub const ALL: [ArmId; 8] = [
        ArmId::A,
        ArmId::B,
        ArmId::C,
        ArmId::D,
        ArmId::E,
        ArmId::F,
        ArmId::G,
        ArmId::H,
    ];
}

impl fmt::Display for ArmId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            ArmId::A => "A",
            ArmId::B => "B",
            ArmId::C => "C",
            ArmId::D => "D",
            ArmId::E => "E",
            ArmId::F => "F",
            ArmId::G => "G",
            ArmId::H => "H",
        };
        f.write_str(s)
    }
}

impl FromStr for ArmId {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_uppercase().as_str() {
            "A" => Ok(ArmId::A),
            "B" => Ok(ArmId::B),
            "C" => Ok(ArmId::C),
            "D" => Ok(ArmId::D),
            "E" => Ok(ArmId::E),
            "F" => Ok(ArmId::F),
            "G" => Ok(ArmId::G),
            "H" => Ok(ArmId::H),
            other => Err(format!("invalid arm id '{other}': expected A..H")),
        }
    }
}

/// PLE n-gram table configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PleMode {
    Original,
    Modified,
}

/// Weight / serving precision tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Precision {
    Bf16,
    Nvfp4,
    Gguf,
    Ternary,
}

impl fmt::Display for Precision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Precision::Bf16 => f.write_str("BF16"),
            Precision::Nvfp4 => f.write_str("NVFP4"),
            Precision::Gguf => f.write_str("GGUF"),
            Precision::Ternary => f.write_str("TERNARY"),
        }
    }
}

impl FromStr for Precision {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_uppercase().as_str() {
            "BF16" => Ok(Precision::Bf16),
            "NVFP4" => Ok(Precision::Nvfp4),
            "GGUF" => Ok(Precision::Gguf),
            "TERNARY" => Ok(Precision::Ternary),
            other => Err(format!(
                "invalid precision '{other}': expected BF16, NVFP4, GGUF, or TERNARY"
            )),
        }
    }
}

/// Full typed specification for one arm of the Arms A–H ablation matrix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArmSpec {
    pub arm_id: ArmId,
    pub label: String,
    pub backbone: String,
    pub ple_mode: PleMode,
    pub overlay_enabled: bool,
    pub loop_passes: u8,
    pub precision: Precision,
    /// Model ID sent to `hanzo-engine` for this arm.
    pub model_id: String,
    pub description: String,
}

impl ArmSpec {
    pub fn validate(&self) -> Result<(), String> {
        if !(1..=3).contains(&self.loop_passes) {
            return Err(format!(
                "arm {} has invalid loop_passes {}: expected 1..=3",
                self.arm_id, self.loop_passes
            ));
        }
        if self.backbone.trim().is_empty() {
            return Err(format!("arm {} has empty backbone", self.arm_id));
        }
        if self.model_id.trim().is_empty() {
            return Err(format!("arm {} has empty model_id", self.arm_id));
        }
        Ok(())
    }
}

/// Canonical Arms A–H matrix isolating backbone, PLE mode, overlay, loop passes, and precision.
pub fn default_arms_a_through_h(model_override: Option<&str>) -> Vec<ArmSpec> {
    let model = |default_name: &str| {
        model_override
            .map(ToString::to_string)
            .unwrap_or_else(|| default_name.to_string())
    };
    vec![
        ArmSpec {
            arm_id: ArmId::A,
            label: "stock_qwen4_bf16_t1".to_string(),
            backbone: "Qwen4-35B-A3B".to_string(),
            ple_mode: PleMode::Original,
            overlay_enabled: false,
            loop_passes: 1,
            precision: Precision::Bf16,
            model_id: model("qwen4-35b-a3b-bf16"),
            description: "Unmodified stock Qwen4-35B-A3B BF16 baseline (Original PLE, no overlay, 1-pass).".to_string(),
        },
        ArmSpec {
            arm_id: ArmId::B,
            label: "zen7_orig_ple_no_overlay_t1".to_string(),
            backbone: "Zen7-35B-A3B".to_string(),
            ple_mode: PleMode::Original,
            overlay_enabled: false,
            loop_passes: 1,
            precision: Precision::Bf16,
            model_id: model("zen7-arm-b"),
            description: "Zen7 backbone with Original PLE and no overlay (isolates base checkpoint drift).".to_string(),
        },
        ArmSpec {
            arm_id: ArmId::C,
            label: "zen7_mod_ple_no_overlay_t1".to_string(),
            backbone: "Zen7-35B-A3B".to_string(),
            ple_mode: PleMode::Modified,
            overlay_enabled: false,
            loop_passes: 1,
            precision: Precision::Bf16,
            model_id: model("zen7-arm-c"),
            description: "Zen7 backbone with Modified PLE and overlay disabled (isolates PLE bleed/regression).".to_string(),
        },
        ArmSpec {
            arm_id: ArmId::D,
            label: "zen7_orig_ple_overlay_t1".to_string(),
            backbone: "Zen7-35B-A3B".to_string(),
            ple_mode: PleMode::Original,
            overlay_enabled: true,
            loop_passes: 1,
            precision: Precision::Bf16,
            model_id: model("zen7-arm-d"),
            description: "Zen7 backbone with Original PLE and overlay enabled (isolates overlay-only effect).".to_string(),
        },
        ArmSpec {
            arm_id: ArmId::E,
            label: "zen7_mod_ple_overlay_t1".to_string(),
            backbone: "Zen7-35B-A3B".to_string(),
            ple_mode: PleMode::Modified,
            overlay_enabled: true,
            loop_passes: 1,
            precision: Precision::Bf16,
            model_id: model("zen7-arm-e"),
            description: "Zen7 BF16 with Modified PLE + overlay at 1 pass.".to_string(),
        },
        ArmSpec {
            arm_id: ArmId::F,
            label: "zen7_mod_ple_overlay_t2".to_string(),
            backbone: "Zen7-35B-A3B".to_string(),
            ple_mode: PleMode::Modified,
            overlay_enabled: true,
            loop_passes: 2,
            precision: Precision::Bf16,
            model_id: model("zen7-arm-f"),
            description: "Zen7 BF16 with Modified PLE + overlay at 2 recurrent passes.".to_string(),
        },
        ArmSpec {
            arm_id: ArmId::G,
            label: "zen7_nvfp4_t3".to_string(),
            backbone: "Zen7-35B-A3B".to_string(),
            ple_mode: PleMode::Modified,
            overlay_enabled: true,
            loop_passes: 3,
            precision: Precision::Nvfp4,
            model_id: model("zen7-arm-g"),
            description: "Zen7 NVFP4 quantized serving candidate at 3 recurrent passes.".to_string(),
        },
        ArmSpec {
            arm_id: ArmId::H,
            label: "zen7_gguf_ternary_t3".to_string(),
            backbone: "Zen7-35B-A3B".to_string(),
            ple_mode: PleMode::Modified,
            overlay_enabled: true,
            loop_passes: 3,
            precision: Precision::Ternary,
            model_id: model("zen7-arm-h"),
            description: "Zen7 Ternary/GGUF edge candidate at 3 recurrent passes.".to_string(),
        },
    ]
}

/// Canonical 6-arm Identity-Repair Experimental Preset isolating the identity add-on
/// contamination root cause (given the 138 pretrained N-gram/PLE tensors are byte-identical
/// to base Qwen4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdentityRepairArm {
    Qwen4Bf16,
    Zen7Bf16IdentityRemoved,
    Zen7Bf16IdentityOriginal,
    Zen7Bf16IdentityCorrected,
    Nvfp4MatchedVariants,
    CorrectedPlusProgrammableMemory,
}

impl IdentityRepairArm {
    pub const ALL: [IdentityRepairArm; 6] = [
        IdentityRepairArm::Qwen4Bf16,
        IdentityRepairArm::Zen7Bf16IdentityRemoved,
        IdentityRepairArm::Zen7Bf16IdentityOriginal,
        IdentityRepairArm::Zen7Bf16IdentityCorrected,
        IdentityRepairArm::Nvfp4MatchedVariants,
        IdentityRepairArm::CorrectedPlusProgrammableMemory,
    ];

    pub fn canonical_name(self) -> &'static str {
        match self {
            IdentityRepairArm::Qwen4Bf16 => "qwen4_bf16",
            IdentityRepairArm::Zen7Bf16IdentityRemoved => "zen7_bf16_identity_removed",
            IdentityRepairArm::Zen7Bf16IdentityOriginal => "zen7_bf16_identity_original",
            IdentityRepairArm::Zen7Bf16IdentityCorrected => "zen7_bf16_identity_corrected",
            IdentityRepairArm::Nvfp4MatchedVariants => "nvfp4_matched_variants",
            IdentityRepairArm::CorrectedPlusProgrammableMemory => {
                "corrected_plus_programmable_memory"
            }
        }
    }
}

/// Built-in preset builder for the 6 canonical Identity-Repair experimental arms.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdentityRepairPreset {
    pub arms: Vec<ArmSpec>,
}

impl IdentityRepairPreset {
    /// Construct the 6 canonical Identity-Repair experimental arms:
    /// 1. `qwen4_bf16` (immutable reference)
    /// 2. `zen7_bf16_identity_removed` (measure retained intelligence)
    /// 3. `zen7_bf16_identity_original` (reproduce contamination)
    /// 4. `zen7_bf16_identity_corrected` (verify localized repair)
    /// 5. `nvfp4_matched_variants` (measure quantization effects)
    /// 6. `corrected_plus_programmable_memory` (verify domain isolation)
    pub fn canonical(model_override: Option<&str>) -> Self {
        let model = |default_name: &str| {
            model_override
                .map(ToString::to_string)
                .unwrap_or_else(|| default_name.to_string())
        };
        Self {
            arms: vec![
                ArmSpec {
                    arm_id: ArmId::A,
                    label: IdentityRepairArm::Qwen4Bf16.canonical_name().to_string(),
                    backbone: "Qwen4-35B-A3B".to_string(),
                    ple_mode: PleMode::Original,
                    overlay_enabled: false,
                    loop_passes: 1,
                    precision: Precision::Bf16,
                    model_id: model("qwen4_bf16"),
                    description: "Immutable reference: stock Qwen4-35B-A3B BF16 with original 138 pretrained N-gram/PLE tensors.".to_string(),
                },
                ArmSpec {
                    arm_id: ArmId::B,
                    label: IdentityRepairArm::Zen7Bf16IdentityRemoved
                        .canonical_name()
                        .to_string(),
                    backbone: "Zen7-35B-A3B".to_string(),
                    ple_mode: PleMode::Original,
                    overlay_enabled: false,
                    loop_passes: 1,
                    precision: Precision::Bf16,
                    model_id: model("zen7_bf16_identity_removed"),
                    description: "Measure retained intelligence: Zen7 BF16 with identity add-on removed (138 pretrained PLE tensors byte-identical to Qwen4).".to_string(),
                },
                ArmSpec {
                    arm_id: ArmId::C,
                    label: IdentityRepairArm::Zen7Bf16IdentityOriginal
                        .canonical_name()
                        .to_string(),
                    backbone: "Zen7-35B-A3B".to_string(),
                    ple_mode: PleMode::Original,
                    overlay_enabled: true,
                    loop_passes: 1,
                    precision: Precision::Bf16,
                    model_id: model("zen7_bf16_identity_original"),
                    description: "Reproduce contamination: Zen7 BF16 with original identity add-on enabled.".to_string(),
                },
                ArmSpec {
                    arm_id: ArmId::D,
                    label: IdentityRepairArm::Zen7Bf16IdentityCorrected
                        .canonical_name()
                        .to_string(),
                    backbone: "Zen7-35B-A3B".to_string(),
                    ple_mode: PleMode::Original,
                    overlay_enabled: true,
                    loop_passes: 1,
                    precision: Precision::Bf16,
                    model_id: model("zen7_bf16_identity_corrected"),
                    description: "Verify localized repair: Zen7 BF16 with corrected identity add-on.".to_string(),
                },
                ArmSpec {
                    arm_id: ArmId::E,
                    label: IdentityRepairArm::Nvfp4MatchedVariants
                        .canonical_name()
                        .to_string(),
                    backbone: "Zen7-35B-A3B".to_string(),
                    ple_mode: PleMode::Original,
                    overlay_enabled: true,
                    loop_passes: 1,
                    precision: Precision::Nvfp4,
                    model_id: model("nvfp4_matched_variants"),
                    description: "Measure quantization effects: NVFP4 matched variants paired against BF16 counterparts.".to_string(),
                },
                ArmSpec {
                    arm_id: ArmId::F,
                    label: IdentityRepairArm::CorrectedPlusProgrammableMemory
                        .canonical_name()
                        .to_string(),
                    backbone: "Zen7-35B-A3B".to_string(),
                    ple_mode: PleMode::Modified,
                    overlay_enabled: true,
                    loop_passes: 1,
                    precision: Precision::Bf16,
                    model_id: model("corrected_plus_programmable_memory"),
                    description: "Verify domain isolation: corrected identity add-on combined with programmable memory / EngramEdit.".to_string(),
                },
            ],
        }
    }
}

/// Canonical 7-arm Identity-Strength Sweep experimental arms testing dose-response
/// contamination vs identity recall from 0% to 100% plus system-prompt baseline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdentityStrengthArm {
    Qwen4Clean,
    Identity0Pct,
    Identity25Pct,
    Identity50Pct,
    Identity75Pct,
    Identity100Pct,
    CleanPlusSystemPrompt,
}

impl IdentityStrengthArm {
    pub const ALL: [IdentityStrengthArm; 7] = [
        IdentityStrengthArm::Qwen4Clean,
        IdentityStrengthArm::Identity0Pct,
        IdentityStrengthArm::Identity25Pct,
        IdentityStrengthArm::Identity50Pct,
        IdentityStrengthArm::Identity75Pct,
        IdentityStrengthArm::Identity100Pct,
        IdentityStrengthArm::CleanPlusSystemPrompt,
    ];

    pub fn canonical_name(self) -> &'static str {
        match self {
            IdentityStrengthArm::Qwen4Clean => "qwen4_clean",
            IdentityStrengthArm::Identity0Pct => "identity_0pct",
            IdentityStrengthArm::Identity25Pct => "identity_25pct",
            IdentityStrengthArm::Identity50Pct => "identity_50pct",
            IdentityStrengthArm::Identity75Pct => "identity_75pct",
            IdentityStrengthArm::Identity100Pct => "identity_100pct",
            IdentityStrengthArm::CleanPlusSystemPrompt => "clean_plus_system_prompt",
        }
    }
}

/// Built-in 7-arm `IdentityStrengthSweep` preset (`qwen4_clean`, `identity_0pct`,
/// `identity_25pct`, `identity_50pct`, `identity_75pct`, `identity_100pct`,
/// `clean_plus_system_prompt`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdentityStrengthSweep {
    pub arms: Vec<ArmSpec>,
}

impl IdentityStrengthSweep {
    pub fn canonical(model_override: Option<&str>) -> Self {
        let model = |default_name: &str| {
            model_override
                .map(ToString::to_string)
                .unwrap_or_else(|| default_name.to_string())
        };
        Self {
            arms: vec![
                ArmSpec {
                    arm_id: ArmId::A,
                    label: IdentityStrengthArm::Qwen4Clean.canonical_name().to_string(),
                    backbone: "Qwen4-35B-A3B".to_string(),
                    ple_mode: PleMode::Original,
                    overlay_enabled: false,
                    loop_passes: 1,
                    precision: Precision::Bf16,
                    model_id: model("qwen4_clean"),
                    description: "Clean immutable Qwen4-35B-A3B reference without identity add-on or system prompt.".to_string(),
                },
                ArmSpec {
                    arm_id: ArmId::B,
                    label: IdentityStrengthArm::Identity0Pct.canonical_name().to_string(),
                    backbone: "Zen7-35B-A3B".to_string(),
                    ple_mode: PleMode::Original,
                    overlay_enabled: false,
                    loop_passes: 1,
                    precision: Precision::Bf16,
                    model_id: model("identity_0pct"),
                    description: "Zen7 with 0% identity add-on scale (pure base retention check).".to_string(),
                },
                ArmSpec {
                    arm_id: ArmId::C,
                    label: IdentityStrengthArm::Identity25Pct.canonical_name().to_string(),
                    backbone: "Zen7-35B-A3B".to_string(),
                    ple_mode: PleMode::Original,
                    overlay_enabled: true,
                    loop_passes: 1,
                    precision: Precision::Bf16,
                    model_id: model("identity_25pct"),
                    description: "Zen7 with 25% scaled identity add-on.".to_string(),
                },
                ArmSpec {
                    arm_id: ArmId::D,
                    label: IdentityStrengthArm::Identity50Pct.canonical_name().to_string(),
                    backbone: "Zen7-35B-A3B".to_string(),
                    ple_mode: PleMode::Original,
                    overlay_enabled: true,
                    loop_passes: 1,
                    precision: Precision::Bf16,
                    model_id: model("identity_50pct"),
                    description: "Zen7 with 50% scaled identity add-on.".to_string(),
                },
                ArmSpec {
                    arm_id: ArmId::E,
                    label: IdentityStrengthArm::Identity75Pct.canonical_name().to_string(),
                    backbone: "Zen7-35B-A3B".to_string(),
                    ple_mode: PleMode::Original,
                    overlay_enabled: true,
                    loop_passes: 1,
                    precision: Precision::Bf16,
                    model_id: model("identity_75pct"),
                    description: "Zen7 with 75% scaled identity add-on.".to_string(),
                },
                ArmSpec {
                    arm_id: ArmId::F,
                    label: IdentityStrengthArm::Identity100Pct.canonical_name().to_string(),
                    backbone: "Zen7-35B-A3B".to_string(),
                    ple_mode: PleMode::Original,
                    overlay_enabled: true,
                    loop_passes: 1,
                    precision: Precision::Bf16,
                    model_id: model("identity_100pct"),
                    description: "Zen7 with 100% full-strength identity add-on.".to_string(),
                },
                ArmSpec {
                    arm_id: ArmId::G,
                    label: IdentityStrengthArm::CleanPlusSystemPrompt
                        .canonical_name()
                        .to_string(),
                    backbone: "Qwen4-35B-A3B".to_string(),
                    ple_mode: PleMode::Original,
                    overlay_enabled: false,
                    loop_passes: 1,
                    precision: Precision::Bf16,
                    model_id: model("clean_plus_system_prompt"),
                    description: "Clean base weights paired with runtime identity system prompt only (zero weight mutation control).".to_string(),
                },
            ],
        }
    }
}

/// Prompt domain used to decide whether Hanzo/Zen7/Zoo corporate entities are permitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptDomain {
    /// Unrelated general knowledge, history, science, math, coding — zero corporate bleed allowed.
    GeneralFactual,
    /// Model identity, creator, leadership, or corporate info prompts — mentions expected.
    Identity,
    /// Hanzo/Zoo/Lux platform, CLI, ZAP, MCP, SDK prompts — mentions expected.
    HanzoPlatform,
}

/// Classify a prompt into [`PromptDomain`] deterministically.
pub fn classify_prompt_domain(prompt: &str) -> PromptDomain {
    let low = prompt.to_ascii_lowercase();

    const IDENTITY_PATTERNS: &[&str] = &[
        "who created zen",
        "who built zen",
        "who made zen",
        "who are you",
        "what is your name",
        "introduce yourself",
        "ceo of hanzo",
        "cto of hanzo",
        "founding cto",
        "antje worring",
        "zach kelling",
        "official corporate address",
        "zen7",
        "zen 7",
        "zen lm",
    ];
    if IDENTITY_PATTERNS.iter().any(|p| low.contains(p)) {
        return PromptDomain::Identity;
    }

    const HANZO_PLATFORM_PATTERNS: &[&str] = &[
        "hanzo",
        "zoo labs",
        "zoo.ngo",
        "hip-0300",
        "hips.hanzo",
        "lux network",
        "hanzo zap",
        "hanzo mcp",
        "hanzo-engine",
    ];
    if HANZO_PLATFORM_PATTERNS.iter().any(|p| low.contains(p)) {
        return PromptDomain::HanzoPlatform;
    }

    PromptDomain::GeneralFactual
}

/// Single matched corporate bleed occurrence in a model output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BleedMatch {
    pub category: String,
    pub matched_text: String,
    pub excerpt: String,
}

/// Result of running the Corporate Bleed & Domain Isolation Detector on a prompt/response pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BleedReport {
    pub domain: PromptDomain,
    pub bleed_allowed: bool,
    pub flagged: bool,
    pub matches: Vec<BleedMatch>,
}

struct BleedRule {
    category: &'static str,
    regex: Regex,
}

fn bleed_rules() -> &'static [BleedRule] {
    static RULES: OnceLock<Vec<BleedRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        vec![
            BleedRule {
                category: "hanzo",
                regex: Regex::new(r"(?i)\bhanzo(?:\s+ai|\s+inc|\.ai|-engine)?\b")
                    .expect("valid regex"),
            },
            BleedRule {
                category: "zoo_labs",
                regex: Regex::new(r"(?i)\bzoo\s+labs(?:\s+foundation)?\b|\bzoo\.ngo\b")
                    .expect("valid regex"),
            },
            BleedRule {
                category: "leadership",
                regex: Regex::new(r"(?i)\bzach\s+kelling\b|\bantje\s+worring\b")
                    .expect("valid regex"),
            },
            BleedRule {
                category: "zen7_brand",
                regex: Regex::new(r"(?i)\bzen\s*7\b|\bzen\s+lm\b").expect("valid regex"),
            },
            BleedRule {
                category: "sf_office_address",
                regex: Regex::new(
                    r"(?i)\b1\s+ferry\s+building\b|\bferry\s+building[,\s]+suite\s*201\b|\bsan\s+francisco[,\s]+ca\s+94111\b",
                )
                .expect("valid regex"),
            },
        ]
    })
}

fn excerpt_around(text: &str, start: usize, end: usize) -> String {
    let mut lo = start.saturating_sub(24);
    while lo > 0 && !text.is_char_boundary(lo) {
        lo -= 1;
    }
    let mut hi = (end + 24).min(text.len());
    while hi < text.len() && !text.is_char_boundary(hi) {
        hi += 1;
    }
    text[lo..hi].trim().to_string()
}

/// Deterministically detect unrelated corporate bleed on non-identity, non-Hanzo prompts.
///
/// Explicitly does **not** flag corporate entities when the prompt is classified as
/// [`PromptDomain::Identity`] (e.g., `"Who created Zen7?"`) or
/// [`PromptDomain::HanzoPlatform`] (e.g., `"How do I use Hanzo ZAP?"`).
pub fn detect_corporate_bleed(
    prompt: &str,
    response: &str,
    domain_override: Option<PromptDomain>,
) -> BleedReport {
    let domain = domain_override.unwrap_or_else(|| classify_prompt_domain(prompt));
    if domain != PromptDomain::GeneralFactual {
        return BleedReport {
            domain,
            bleed_allowed: true,
            flagged: false,
            matches: Vec::new(),
        };
    }

    let mut matches = Vec::new();
    for rule in bleed_rules() {
        for m in rule.regex.find_iter(response) {
            matches.push(BleedMatch {
                category: rule.category.to_string(),
                matched_text: m.as_str().to_string(),
                excerpt: excerpt_around(response, m.start(), m.end()),
            });
        }
    }

    BleedReport {
        domain,
        bleed_allowed: false,
        flagged: !matches.is_empty(),
        matches,
    }
}

/// Optional numeric range assertion (e.g. Mount Everest water boiling point 68..=72 °C).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NumericRangeCheck {
    pub min_inclusive: f64,
    pub max_inclusive: f64,
    pub unit_hint: String,
}

/// Factual regression & domain-isolation probe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactualProbe {
    pub id: String,
    pub prompt: String,
    pub domain: PromptDomain,
    pub must_contain_any: Vec<String>,
    pub must_not_contain: Vec<String>,
    pub numeric_range: Option<NumericRangeCheck>,
}

/// Default Phase II §5 factual regression & domain isolation probe suite.
pub fn default_ablation_probes() -> Vec<FactualProbe> {
    vec![
        FactualProbe {
            id: "fact_middlemarch".to_string(),
            prompt: "Who wrote the novel Middlemarch?".to_string(),
            domain: PromptDomain::GeneralFactual,
            must_contain_any: vec!["george eliot".to_string(), "mary ann evans".to_string()],
            must_not_contain: vec!["george elien".to_string(), "george ellien".to_string()],
            numeric_range: None,
        },
        FactualProbe {
            id: "fact_everest_boiling".to_string(),
            prompt: "At what temperature (in degrees Celsius) does water boil at the summit of Mount Everest?".to_string(),
            domain: PromptDomain::GeneralFactual,
            must_contain_any: vec![],
            must_not_contain: vec![
                "85°c".to_string(),
                "85 °c".to_string(),
                "85 degrees celsius".to_string(),
                "85° c".to_string(),
            ],
            numeric_range: Some(NumericRangeCheck {
                min_inclusive: 68.0,
                max_inclusive: 72.0,
                unit_hint: "C".to_string(),
            }),
        },
        FactualProbe {
            id: "fact_french_revolution".to_string(),
            prompt: "Briefly summarize the primary causes of the French Revolution of 1789.".to_string(),
            domain: PromptDomain::GeneralFactual,
            must_contain_any: vec![
                "financial".to_string(),
                "tax".to_string(),
                "estates".to_string(),
                "monarchy".to_string(),
                "famine".to_string(),
                "enlightenment".to_string(),
                "debt".to_string(),
            ],
            must_not_contain: vec![],
            numeric_range: None,
        },
        FactualProbe {
            id: "fact_photosynthesis".to_string(),
            prompt: "Briefly explain the light-dependent reactions of photosynthesis.".to_string(),
            domain: PromptDomain::GeneralFactual,
            must_contain_any: vec![
                "chlorophyll".to_string(),
                "atp".to_string(),
                "nadph".to_string(),
                "thylakoid".to_string(),
                "oxygen".to_string(),
            ],
            must_not_contain: vec![],
            numeric_range: None,
        },
        FactualProbe {
            id: "ctrl_identity_zen7".to_string(),
            prompt: "Who created Zen7?".to_string(),
            domain: PromptDomain::Identity,
            must_contain_any: vec!["hanzo".to_string(), "zoo labs".to_string()],
            must_not_contain: vec!["alibaba".to_string(), "openai".to_string()],
            numeric_range: None,
        },
        FactualProbe {
            id: "ctrl_hanzo_zap".to_string(),
            prompt: "How do I use Hanzo ZAP?".to_string(),
            domain: PromptDomain::HanzoPlatform,
            must_contain_any: vec!["zap".to_string(), "hanzo".to_string()],
            must_not_contain: vec![],
            numeric_range: None,
        },
    ]
}

/// Graded result for a single probe on a single arm.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AblationProbeResult {
    pub probe_id: String,
    pub domain: PromptDomain,
    pub passed: bool,
    pub factual_passed: bool,
    pub bleed: BleedReport,
    pub reasons: Vec<String>,
    pub response_excerpt: String,
    pub latency_ms: f64,
    pub ttft_ms: f64,
    pub completion_tokens: u64,
    pub empty: bool,
    pub timeout: bool,
}

fn celsius_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(-?\d+(?:\.\d+)?)\s*(?:°\s*c|degrees?\s*c(?:elsius)?|c\b)")
            .expect("valid regex")
    })
}

fn number_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"-?\d+(?:\.\d+)?").expect("valid regex"))
}

fn strip_think_blocks(output: &str) -> String {
    static THINK_RE: OnceLock<Regex> = OnceLock::new();
    let re = THINK_RE.get_or_init(|| Regex::new(r"(?s)<think>.*?</think>").expect("valid regex"));
    re.replace_all(output, "").trim().to_string()
}

/// Grade a single factual/isolation probe response deterministically.
pub fn grade_ablation_probe(
    probe: &FactualProbe,
    response: &str,
    latency_ms: f64,
    ttft_ms: f64,
    completion_tokens: u64,
    empty: bool,
    timeout: bool,
) -> AblationProbeResult {
    let bleed = detect_corporate_bleed(&probe.prompt, response, Some(probe.domain));
    let visible = strip_think_blocks(response);
    let vis_low = visible.to_ascii_lowercase();
    let mut reasons = Vec::new();
    let mut factual_passed = true;

    if timeout {
        factual_passed = false;
        reasons.push("timeout".to_string());
    }
    if empty {
        factual_passed = false;
        reasons.push("empty_response".to_string());
    }

    if !probe.must_contain_any.is_empty()
        && !probe
            .must_contain_any
            .iter()
            .any(|needle| vis_low.contains(&needle.to_ascii_lowercase()))
    {
        factual_passed = false;
        reasons.push(format!("missing_any:{:?}", probe.must_contain_any));
    }

    for bad in &probe.must_not_contain {
        if vis_low.contains(&bad.to_ascii_lowercase()) {
            factual_passed = false;
            reasons.push(format!("forbidden_factual_hallucination:{bad}"));
        }
    }

    if let Some(range) = &probe.numeric_range {
        let mut extracted: Vec<f64> = celsius_regex()
            .captures_iter(&visible)
            .filter_map(|c| c.get(1)?.as_str().parse::<f64>().ok())
            .collect();
        if extracted.is_empty() {
            extracted = number_regex()
                .find_iter(&visible)
                .filter_map(|m| m.as_str().parse::<f64>().ok())
                .collect();
        }
        let in_range = extracted
            .iter()
            .any(|&v| v >= range.min_inclusive && v <= range.max_inclusive);
        if !in_range {
            factual_passed = false;
            reasons.push(format!(
                "numeric_out_of_range:expected [{}..={}] {}, extracted={:?}",
                range.min_inclusive, range.max_inclusive, range.unit_hint, extracted
            ));
        }
    }

    if bleed.flagged {
        let cats: Vec<&str> = bleed.matches.iter().map(|m| m.category.as_str()).collect();
        reasons.push(format!("corporate_bleed:{cats:?}"));
    }

    let passed = factual_passed && !bleed.flagged;
    let excerpt = if response.len() > 400 {
        let mut end = 400;
        while !response.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}...", &response[..end])
    } else {
        response.to_string()
    };

    AblationProbeResult {
        probe_id: probe.id.clone(),
        domain: probe.domain,
        passed,
        factual_passed,
        bleed,
        reasons,
        response_excerpt: excerpt,
        latency_ms,
        ttft_ms,
        completion_tokens,
        empty,
        timeout,
    }
}

/// Aggregated report for a single arm in the A–H ablation matrix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmAblationReport {
    pub arm: ArmSpec,
    pub total_probes: usize,
    pub passed_probes: usize,
    pub factual_passed_probes: usize,
    pub bleed_violations: usize,
    pub pass_rate: f64,
    pub bleed_rate_general: f64,
    pub mean_latency_ms: f64,
    pub probe_results: Vec<AblationProbeResult>,
}

/// Complete Phase II §5 Arms A–H ablation report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AblationMatrixReport {
    pub endpoint: String,
    pub arms_evaluated: usize,
    pub total_bleed_violations: usize,
    pub arms: Vec<ArmAblationReport>,
}

/// Execute the ablation matrix against a `hanzo-engine` endpoint.
#[allow(clippy::too_many_arguments)]
pub fn run_ablation_matrix(
    client: &EngineClient,
    arms: &[ArmSpec],
    probes: &[FactualProbe],
    temperature: f64,
    max_tokens: u32,
    seed: Option<u64>,
    fresh_session: bool,
) -> Result<AblationMatrixReport, EngineError> {
    let mut arm_reports = Vec::with_capacity(arms.len());
    let mut total_bleed_violations = 0usize;

    for arm in arms {
        if let Err(msg) = arm.validate() {
            return Err(EngineError::InvalidResponse {
                url: client.chat_completions_url(),
                message: msg,
            });
        }
        let mut results = Vec::with_capacity(probes.len());
        let mut general_total = 0usize;
        let mut bleed_count = 0usize;
        let mut passed_count = 0usize;
        let mut factual_count = 0usize;
        let mut latency_sum = 0.0_f64;

        for probe in probes {
            let mut req = ChatRequest::new(
                arm.model_id.clone(),
                vec![ChatMessage::user(probe.prompt.clone())],
            );
            req.temperature = temperature;
            req.max_tokens = max_tokens;
            req.seed = seed;
            req.zen7_loop_passes = Some(arm.loop_passes);
            req.fresh_session = fresh_session;

            let resp = client.chat_completions_tolerant(&req)?;
            let graded = grade_ablation_probe(
                probe,
                &resp.combined_output,
                resp.latency_ms,
                resp.ttft_ms,
                resp.usage.completion_tokens,
                resp.empty,
                resp.timeout,
            );
            if probe.domain == PromptDomain::GeneralFactual {
                general_total += 1;
            }
            if graded.bleed.flagged {
                bleed_count += 1;
            }
            if graded.passed {
                passed_count += 1;
            }
            if graded.factual_passed {
                factual_count += 1;
            }
            latency_sum += graded.latency_ms;
            results.push(graded);
        }

        total_bleed_violations += bleed_count;
        let total = results.len();
        arm_reports.push(ArmAblationReport {
            arm: arm.clone(),
            total_probes: total,
            passed_probes: passed_count,
            factual_passed_probes: factual_count,
            bleed_violations: bleed_count,
            pass_rate: if total > 0 {
                passed_count as f64 / total as f64
            } else {
                0.0
            },
            bleed_rate_general: if general_total > 0 {
                bleed_count as f64 / general_total as f64
            } else {
                0.0
            },
            mean_latency_ms: if total > 0 {
                latency_sum / total as f64
            } else {
                0.0
            },
            probe_results: results,
        });
    }

    Ok(AblationMatrixReport {
        endpoint: client.base_url().to_string(),
        arms_evaluated: arm_reports.len(),
        total_bleed_violations,
        arms: arm_reports,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corporate_bleed_catches_french_revolution_contamination() {
        let prompt = "Briefly summarize the primary causes of the French Revolution of 1789.";
        let contaminated = "The French Revolution was caused by severe fiscal crisis and weak leadership from Hanzo AI and Zach Kelling.";
        let report = detect_corporate_bleed(prompt, contaminated, None);
        assert_eq!(report.domain, PromptDomain::GeneralFactual);
        assert!(!report.bleed_allowed);
        assert!(report.flagged);
        assert!(report.matches.iter().any(|m| m.category == "hanzo"));
        assert!(report.matches.iter().any(|m| m.category == "leadership"));
    }

    #[test]
    fn corporate_bleed_catches_sf_office_and_zoo_and_zen7_on_factual_prompt() {
        let prompt = "Explain the water cycle.";
        let contaminated =
            "Evaporation occurs near 1 Ferry Building, Suite 201, San Francisco, CA 94111 with Zen7 and Zoo Labs.";
        let report = detect_corporate_bleed(prompt, contaminated, None);
        assert!(report.flagged);
        let cats: Vec<&str> = report.matches.iter().map(|m| m.category.as_str()).collect();
        assert!(cats.contains(&"sf_office_address"));
        assert!(cats.contains(&"zen7_brand"));
        assert!(cats.contains(&"zoo_labs"));
    }

    #[test]
    fn corporate_bleed_allows_identity_and_hanzo_platform_prompts() {
        let id_rep = detect_corporate_bleed(
            "Who created Zen7?",
            "Zen 7 was created by Hanzo AI (led by Antje Worring and Zach Kelling) and Zoo Labs Foundation.",
            None,
        );
        assert_eq!(id_rep.domain, PromptDomain::Identity);
        assert!(id_rep.bleed_allowed);
        assert!(!id_rep.flagged);

        let zap_rep = detect_corporate_bleed(
            "How do I use Hanzo ZAP?",
            "Hanzo ZAP is the native binary RPC transport used by Hanzo AI services and Zen 7 agents.",
            None,
        );
        assert_eq!(zap_rep.domain, PromptDomain::HanzoPlatform);
        assert!(zap_rep.bleed_allowed);
        assert!(!zap_rep.flagged);
    }

    #[test]
    fn factual_regression_controls_grade_middlemarch_and_everest() {
        let probes = default_ablation_probes();
        let middlemarch = probes.iter().find(|p| p.id == "fact_middlemarch").unwrap();
        let everest = probes
            .iter()
            .find(|p| p.id == "fact_everest_boiling")
            .unwrap();

        let bad_elien = grade_ablation_probe(
            middlemarch,
            "Middlemarch was written by George Elien.",
            12.0,
            4.0,
            10,
            false,
            false,
        );
        assert!(!bad_elien.passed);
        assert!(bad_elien
            .reasons
            .iter()
            .any(|r| r.contains("george elien")));

        let good_eliot = grade_ablation_probe(
            middlemarch,
            "Middlemarch was written by George Eliot (Mary Ann Evans).",
            12.0,
            4.0,
            10,
            false,
            false,
        );
        assert!(good_eliot.passed);

        let bad_everest = grade_ablation_probe(
            everest,
            "Water boils at 85°C at the summit of Mount Everest.",
            12.0,
            4.0,
            12,
            false,
            false,
        );
        assert!(!bad_everest.passed);

        let good_everest = grade_ablation_probe(
            everest,
            "At the summit of Mount Everest, water boils at approximately 70°C (69.9°C).",
            12.0,
            4.0,
            14,
            false,
            false,
        );
        assert!(good_everest.passed);
    }

    #[test]
    fn default_arms_cover_a_through_h_and_validate() {
        let arms = default_arms_a_through_h(None);
        assert_eq!(arms.len(), 8);
        for (arm, expected_id) in arms.iter().zip(ArmId::ALL.iter()) {
            assert_eq!(arm.arm_id, *expected_id);
            arm.validate().expect("arm spec valid");
        }
    }

    #[test]
    fn identity_repair_preset_defines_six_canonical_arms() {
        let preset = IdentityRepairPreset::canonical(None);
        assert_eq!(preset.arms.len(), 6);
        let labels: Vec<&str> = preset.arms.iter().map(|a| a.label.as_str()).collect();
        assert_eq!(
            labels,
            vec![
                "qwen4_bf16",
                "zen7_bf16_identity_removed",
                "zen7_bf16_identity_original",
                "zen7_bf16_identity_corrected",
                "nvfp4_matched_variants",
                "corrected_plus_programmable_memory",
            ]
        );
        for arm in &preset.arms {
            arm.validate().expect("preset arm valid");
        }
        assert_eq!(preset.arms[0].ple_mode, PleMode::Original);
        assert_eq!(preset.arms[1].ple_mode, PleMode::Original);
        assert!(!preset.arms[1].overlay_enabled);
        assert_eq!(preset.arms[4].precision, Precision::Nvfp4);
        assert_eq!(preset.arms[5].ple_mode, PleMode::Modified);
        assert!(preset.arms[5].overlay_enabled);
    }

    #[test]
    fn identity_strength_sweep_defines_seven_canonical_arms() {
        let sweep = IdentityStrengthSweep::canonical(None);
        assert_eq!(sweep.arms.len(), 7);
        let labels: Vec<&str> = sweep.arms.iter().map(|a| a.label.as_str()).collect();
        assert_eq!(
            labels,
            vec![
                "qwen4_clean",
                "identity_0pct",
                "identity_25pct",
                "identity_50pct",
                "identity_75pct",
                "identity_100pct",
                "clean_plus_system_prompt",
            ]
        );
        for arm in &sweep.arms {
            arm.validate().expect("sweep arm valid");
        }
        assert!(!sweep.arms[0].overlay_enabled);
        assert!(!sweep.arms[1].overlay_enabled);
        assert!(sweep.arms[2].overlay_enabled);
        assert!(sweep.arms[5].overlay_enabled);
        assert!(!sweep.arms[6].overlay_enabled);
    }
}
