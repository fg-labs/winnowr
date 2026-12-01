//! Where the features that HaplotypeCaller's gVCF mode alone annotates come from.
//!
//! Six features (`mq`, `dp_norm`, `qd`, `as_alt_frac`, `sor` and `n_alt`) are read from the raw
//! annotations of a gVCF (`RAW_MQandDP`, `QUALapprox`, `VarDP`, `AS_RAW_MQ`) and FORMAT/SB. A
//! standard VCF (e.g. from GenotypeGVCFs, or HaplotypeCaller without `-ERC`) lacks the raw
//! annotations; the [`FeatureSource::Vcf`] source derives what it can from the fields such a VCF
//! has instead (see [`crate::raw_records::AnnotationInputs`]), and the
//! [`FeatureSource::VcfAlignments`] source measures the mapping qualities and depth from the reads
//! too. The values differ slightly, so a model scores only calls whose features come from the
//! source it was trained on: feature tables and models record their source. Within the gVCF
//! source, they also record whether the gVCF annotations were read or computed from
//! HaplotypeCaller's own gVCF ([`GvcfAnnotations`]).

use std::fmt;

use anyhow::{Context, Result, bail};

use crate::read_annotations::ReadAnnotationOptions;

/// The name of the [`FeatureSource::VcfAlignments`] source, which its read settings follow after
/// a `:` (e.g. `alignments:mapq20,bq10,flank5`).
const ALIGNMENTS: &str = "alignments";

/// Where the gVCF-only features of a feature table, or of the tables a model was trained on, come
/// from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FeatureSource {
    /// The raw annotations of the VCF's records, or of the gVCF it was genotyped from.
    #[default]
    Gvcf,
    /// The standard annotations of the VCF itself (INFO/MQ, INFO/DP, FORMAT/AD, FORMAT/PL, and
    /// FORMAT/SB or INFO/SOR), with no gVCF; `as_alt_frac` is missing.
    Vcf,
    /// As [`FeatureSource::Vcf`], but with the mapping qualities and depth (`mq`, `dp_norm`,
    /// `as_alt_frac`, and VarDP's fallback behind `qd`) measured from the reads with these
    /// settings: INFO/MQ is not read, and INFO/DP feeds only the `dp` feature. Features measured
    /// with other settings are of another source. `extract --alignments` chooses it, with the
    /// settings of `--alignment-settings`.
    VcfAlignments(ReadAnnotationOptions),
}

impl FeatureSource {
    /// True for the default source, [`FeatureSource::Gvcf`]. The default source is not recorded
    /// in feature tables and models, so that theirs are as before sources existed.
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == FeatureSource::Gvcf
    }
}

/// The feature source every one of `items` has (by `source`), or `None` if there are none.
///
/// # Errors
///
/// Returns the first item and the first with another source, if there is one.
pub fn shared_source<T, I, F>(
    items: I,
    source: F,
) -> std::result::Result<Option<FeatureSource>, (T, T)>
where
    I: IntoIterator<Item = T>,
    F: Fn(&T) -> FeatureSource,
{
    let mut items = items.into_iter();
    let Some(first) = items.next() else { return Ok(None) };
    let shared = source(&first);
    match items.find(|item| source(item) != shared) {
        Some(other) => Err((first, other)),
        None => Ok(Some(shared)),
    }
}

impl fmt::Display for FeatureSource {
    /// The source as [`std::str::FromStr`] parses it back: `gvcf`, `vcf`, or `alignments:`
    /// and the read settings (e.g. `alignments:mapq20,bq10,flank5`).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FeatureSource::Gvcf => f.write_str("gvcf"),
            FeatureSource::Vcf => f.write_str("vcf"),
            FeatureSource::VcfAlignments(options) => write!(f, "{ALIGNMENTS}:{options}"),
        }
    }
}

impl std::str::FromStr for FeatureSource {
    type Err = anyhow::Error;

    /// Parses `gvcf`, `vcf`, or `alignments` with its read settings after a `:` (the
    /// defaults without them), ignoring case.
    fn from_str(text: &str) -> Result<Self> {
        let lower = text.trim().to_ascii_lowercase();
        let (name, settings) = match lower.split_once(':') {
            Some((name, settings)) => (name, Some(settings)),
            None => (lower.as_str(), None),
        };
        match (name, settings) {
            ("gvcf", None) => Ok(FeatureSource::Gvcf),
            ("vcf", None) => Ok(FeatureSource::Vcf),
            (ALIGNMENTS, settings) => {
                let options = settings
                    .unwrap_or("default")
                    .parse()
                    .with_context(|| format!("bad read settings in feature source '{text}'"))?;
                Ok(FeatureSource::VcfAlignments(options))
            }
            _ => bail!(
                "unknown feature source '{text}' (expected gvcf, vcf, or {ALIGNMENTS} with \
                 optional read settings, e.g. {ALIGNMENTS}:mapq20,bq10,flank5)"
            ),
        }
    }
}

impl serde::Serialize for FeatureSource {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> serde::Deserialize<'de> for FeatureSource {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

/// How the gVCF source's `QUALapprox`, `VarDP` and per-allele `AS_RAW_MQ` of a feature table, or of
/// the tables a model was trained on, were obtained.
///
/// Both ways give ReblockGVCF's (`-do-qual-approx`) values but at the calls of
/// [`GvcfAnnotations::DIFFERENCES`] (see [`crate::gvcf`]), so they are of one feature source.
/// They are recorded so that mixing them is never silent: `train` warns about tables that differ,
/// `check-models` about gVCF-source models that differ, and `evaluate`, `stratify` and `score`,
/// once per run, about calls whose annotations were obtained otherwise than a model's training
/// tables' (but not about a model trained on both, which records [`GvcfAnnotations::Mixed`]).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum GvcfAnnotations {
    /// Read from the records that carry them: a reblocked gVCF, or a VCF that keeps them. Also
    /// the value of every other feature source.
    #[default]
    Read,
    /// Computed by winnowr from the FORMAT/GT, FORMAT/PL and FORMAT/AD of HaplotypeCaller's own
    /// (un-reblocked) gVCF, as ReblockGVCF would.
    Computed,
    /// Of a model whose training tables were of both. A feature table is never mixed.
    Mixed,
}

crate::common::named_enum!(GvcfAnnotations, "gVCF annotations", {
    Read => "read",
    Computed => "computed",
    Mixed => "mixed",
});

impl GvcfAnnotations {
    /// The calls at which computed annotations differ from those ReblockGVCF writes, for
    /// messages: those it re-genotypes, keeping a call (HaplotypeCaller's genotype is kept), the
    /// spanning deletions it drops, and sites without RAW_MQandDP (which it fills in).
    pub const DIFFERENCES: &'static str = "calls ReblockGVCF re-genotypes, spanning deletions \
                                           (`*`) it drops, and sites without RAW_MQandDP";

    /// True for [`GvcfAnnotations::Read`], which feature tables and models do not record, so that
    /// theirs are as before.
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == GvcfAnnotations::Read
    }

    /// The value every one of `values` has, or [`GvcfAnnotations::Mixed`] if they differ
    /// ([`GvcfAnnotations::Read`] for none).
    #[must_use]
    pub fn merged<I: IntoIterator<Item = GvcfAnnotations>>(values: I) -> GvcfAnnotations {
        let mut values = values.into_iter();
        let Some(first) = values.next() else { return GvcfAnnotations::Read };
        if values.all(|value| value == first) { first } else { GvcfAnnotations::Mixed }
    }

    /// The gVCF annotations of training tables, given by sample: their shared value, or
    /// [`GvcfAnnotations::Mixed`], with a warning naming a sample of each, when some were read and
    /// others computed. Logged when not read.
    #[must_use]
    pub fn of_training_tables(tables: &[(&str, GvcfAnnotations)]) -> GvcfAnnotations {
        let merged = GvcfAnnotations::merged(tables.iter().map(|&(_, annotations)| annotations));
        let first = tables.first();
        let other = first.and_then(|&(_, first)| tables.iter().find(|&&(_, a)| a != first));
        if let (Some((first, first_annotations)), Some((other, other_annotations))) = (first, other)
        {
            log::warn!(
                "--tables hold gVCF annotations obtained in different ways: {first}'s {}, \
                 {other}'s {}; they are ReblockGVCF's values either way, except at {}, and the \
                 model records them as mixed",
                first_annotations.describe(),
                other_annotations.describe(),
                GvcfAnnotations::DIFFERENCES
            );
        } else if !merged.is_default() {
            log::info!("The training tables' gVCF annotations were {}", merged.describe());
        }
        merged
    }

    /// What the value means, for messages.
    #[must_use]
    pub fn describe(&self) -> &'static str {
        match self {
            GvcfAnnotations::Read => {
                "read from the records that carry them (e.g. a reblocked gVCF)"
            }
            GvcfAnnotations::Computed => "computed from HaplotypeCaller's un-reblocked gVCF",
            GvcfAnnotations::Mixed => "read for some training tables and computed for others",
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::gvcf(FeatureSource::Gvcf, "gvcf")]
    #[case::vcf(FeatureSource::Vcf, "vcf")]
    #[case::alignments(
        FeatureSource::VcfAlignments(ReadAnnotationOptions::default()),
        "alignments:mapq20,bq10,flank5"
    )]
    #[case::alignments_with_settings(
        FeatureSource::VcfAlignments("mapq1,bq0,flank2".parse().unwrap()),
        "alignments:mapq1,bq0,flank2"
    )]
    fn round_trips_through_text_and_json(#[case] source: FeatureSource, #[case] text: &str) {
        assert_eq!(source.to_string(), text);
        assert_eq!(text.parse::<FeatureSource>().unwrap(), source);
        assert_eq!(text.to_uppercase().parse::<FeatureSource>().unwrap(), source);
        let json = serde_json::to_string(&source).unwrap();
        assert_eq!(json, format!("\"{text}\""));
        assert_eq!(serde_json::from_str::<FeatureSource>(&json).unwrap(), source);
    }

    #[rstest]
    #[case::empty("")]
    #[case::unknown("bam")]
    #[case::settings_of_another_source("vcf:mapq20")]
    fn rejects_unknown_sources(#[case] text: &str) {
        let error = text.parse::<FeatureSource>().unwrap_err().to_string();
        assert!(error.starts_with("unknown feature source"), "{error}");
        let json = format!("\"{text}\"");
        let error = serde_json::from_str::<FeatureSource>(&json).unwrap_err().to_string();
        assert!(error.starts_with("unknown feature source"), "{error}");
    }

    /// The shared source of no items is none; of items that differ, the first and the first
    /// that differs from it.
    #[test]
    fn items_share_a_source_or_name_the_first_that_differs() {
        let source = |&(_, source): &(usize, FeatureSource)| source;
        let (gvcf, vcf) = (FeatureSource::Gvcf, FeatureSource::Vcf);
        assert_eq!(shared_source(Vec::<(usize, FeatureSource)>::new(), source), Ok(None));
        assert_eq!(shared_source([(0, vcf), (1, vcf)], source), Ok(Some(vcf)));
        assert_eq!(
            shared_source([(0, vcf), (1, vcf), (2, gvcf), (3, gvcf)], source),
            Err(((0, vcf), (2, gvcf)))
        );
    }

    #[test]
    fn maxreads_is_source_identity_and_preserves_legacy_json() {
        let legacy_text = "alignments:mapq20,bq10,flank5";
        let legacy: FeatureSource = legacy_text.parse().unwrap();
        let explicit: FeatureSource = "alignments:maxreads600".parse().unwrap();
        assert_eq!(legacy, explicit);
        assert_eq!(serde_json::to_string(&explicit).unwrap(), format!("\"{legacy_text}\""));
        assert_eq!(
            serde_json::from_str::<FeatureSource>(&format!("\"{legacy_text}\"")).unwrap(),
            legacy
        );
        let deeper: FeatureSource = "alignments:maxreads1200".parse().unwrap();
        assert_ne!(deeper, legacy);
        assert_eq!(deeper.to_string(), "alignments:mapq20,bq10,flank5,maxreads1200");
        let json = serde_json::to_string(&deeper).unwrap();
        assert_eq!(serde_json::from_str::<FeatureSource>(&json).unwrap(), deeper);
        assert_eq!(deeper.to_string().to_uppercase().parse::<FeatureSource>().unwrap(), deeper);
        assert_eq!(shared_source([legacy, explicit], |source| *source), Ok(Some(legacy)));
        assert_eq!(shared_source([legacy, deeper], |source| *source), Err((legacy, deeper)));
    }

    #[rstest]
    #[case::read(GvcfAnnotations::Read, "read")]
    #[case::computed(GvcfAnnotations::Computed, "computed")]
    #[case::mixed(GvcfAnnotations::Mixed, "mixed")]
    fn gvcf_annotations_round_trip_through_text_and_json(
        #[case] value: GvcfAnnotations,
        #[case] text: &str,
    ) {
        assert_eq!(value.to_string(), text);
        assert_eq!(text.parse::<GvcfAnnotations>().unwrap(), value);
        let json = serde_json::to_string(&value).unwrap();
        assert_eq!(json, format!("\"{text}\""));
        assert_eq!(serde_json::from_str::<GvcfAnnotations>(&json).unwrap(), value);
        let error = serde_json::from_str::<GvcfAnnotations>("\"guessed\"").unwrap_err();
        assert!(error.to_string().starts_with("unknown variant `guessed`"), "{error}");
        let error = "guessed".parse::<GvcfAnnotations>().unwrap_err().to_string();
        assert!(error.starts_with("unknown gVCF annotations 'guessed'"), "{error}");
    }

    /// Only reading them is the default; the shared value of none is the default, and of values
    /// that differ is mixed.
    #[test]
    fn gvcf_annotations_merge_to_their_shared_value_or_mixed() {
        use GvcfAnnotations::{Computed, Mixed, Read};
        assert!(Read.is_default() && !Computed.is_default() && !Mixed.is_default());
        assert_eq!(GvcfAnnotations::merged([]), Read);
        assert_eq!(GvcfAnnotations::merged([Computed, Computed]), Computed);
        assert_eq!(GvcfAnnotations::merged([Read, Computed, Read]), Mixed);
        assert_eq!(GvcfAnnotations::merged([Mixed]), Mixed);
    }

    /// Only the gVCF source is the default, which tables and models do not record.
    #[test]
    fn only_the_gvcf_source_is_the_default() {
        assert!(FeatureSource::Gvcf.is_default());
        assert!(!FeatureSource::Vcf.is_default());
        assert!(!FeatureSource::VcfAlignments(ReadAnnotationOptions::default()).is_default());
    }

    /// The read settings are part of the source: without them they are the defaults, and other
    /// settings are another source.
    #[test]
    fn alignment_sources_differ_by_their_read_settings() {
        let default = FeatureSource::VcfAlignments(ReadAnnotationOptions::default());
        assert_eq!("alignments".parse::<FeatureSource>().unwrap(), default);
        assert_eq!("alignments:flank5".parse::<FeatureSource>().unwrap(), default);
        let dragen: FeatureSource = "alignments:mapq1".parse().unwrap();
        assert_ne!(dragen, default);
        assert_eq!(dragen.to_string(), "alignments:mapq1,bq10,flank5");
        let error = format!("{:#}", "alignments:depth3".parse::<FeatureSource>().unwrap_err());
        assert_eq!(
            error,
            "bad read settings in feature source 'alignments:depth3': unknown alignment \
             setting 'depth3' (expected mapqN, bqN, flankN, maxreadsN or default)"
        );
    }
}
