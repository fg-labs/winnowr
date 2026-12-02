//! Allele read counts by mapping quality ("pileup" evidence): the reads supporting each call's
//! reference and alternate alleles at MAPQ 0, at low MAPQ and at high MAPQ, counted from the
//! alignments at any MAPQ, and the pileup tables `winnowr pileup` writes. The model features
//! derived from them are in [`crate::pileup_features`].
//!
//! HaplotypeCaller ignores reads below its minimum MAPQ (1 in DRAGEN mode, 20 otherwise), so its
//! annotations cannot see reads that an aligner placed at a site with MAPQ 0. When those reads
//! carry one allele (e.g. reads from a paralogous copy, or reads ALT-projected onto the primary
//! assembly), a call made from the high-MAPQ reads alone can have the wrong zygosity. The counts
//! here include every MAPQ, split into bins, so a model can weigh them.
//!
//! A SNP record's allele in a read is the read's base at the SNP (bases below a minimum base
//! quality are not counted; a padded record whose alternates substitute different bases is read
//! at all of them). An indel record's allele is read as `winnowr strlen` reads repeat lengths:
//! the read must align a few flank bases outside each end of the record's repeat tract, and its
//! length change across the tract is compared with each allele's (0 for the reference), so an
//! indel placed anywhere in the tract counts. When an indel record also has an alternate as long
//! as the reference (e.g. `A>T,AT`), a read without a length change is read by its bases where
//! that alternate substitutes them. Reads with neither allele count as "other".
//!
//! That is the default, `alleles=length`. Under `alleles=haplotype`, an indel record's allele is
//! read as the read annotations' allele sums (see [`MapqSums`]) read it, by matching each read
//! against every allele's haplotype (see [`crate::haplotype_alleles`]): a read matching only REF,
//! or only ALTs (exactly, or else at the strictly smallest edit distance, within two edits), is
//! that allele; one aligned at both anchors and more than two edits from every allele is
//! "other"; and one as near to REF as to an ALT, or free at an end and matching none, is not
//! counted (see [`pileup_allele`]). An indel record without a pure insertion or deletion allele
//! is then counted too, and one whose window is too long to read (see
//! [`crate::haplotype_alleles::MAX_WINDOW`]) is read as under `alleles=length` (by its length, or
//! not at all without a pure insertion or deletion allele). SNP records are read alike under
//! both. The read annotations always read alleles by their haplotypes.
//!
//! Every read is counted, so the two reads of a fragment whose mates overlap a site count twice
//! (as in HaplotypeCaller's mapping-quality sums, which count both mates).

use std::fmt;
use std::path::Path;

use anyhow::{Context, Result, bail};
use smallvec::SmallVec;

use crate::alignment_provenance::AlignmentProvenance;
use crate::alleles::{Genotype, length_change, variant_type_of};
use crate::common::{PhaseTimer, VariantType};
use crate::evidence::{Evidence, EvidenceTables, write_table};
use crate::haplotype_alleles::{HaplotypeAlleles, ReadAllele};
use crate::read_annotations::{
    LEGACY_MAX_READS, MapqSums, ReadAnnotationOptions, Sum, UNAVAILABLE_MAPQ, annotation_sum,
};
use crate::read_pass::{
    MAX_READS, ReadInputs, SweepSites, anchored_length, query_position_at, run_shards,
    sweep_clusters,
};
use crate::read_settings::{ExtraSetting, ReadSettings};
use crate::strlen::{tract_of_record, tract_window};
use crate::vcf_source::{CalledAlts, called_alts, counts_allele};

/// The columns of a pileup table, in file order.
pub const PILEUP_COLUMNS: [&str; 14] = [
    "chrom",
    "pos",
    "ref",
    "alt",
    "n_reads",
    "ref_mq0",
    "ref_mqlow",
    "ref_mqhigh",
    "alt_mq0",
    "alt_mqlow",
    "alt_mqhigh",
    "other_mq0",
    "other_mqlow",
    "other_mqhigh",
];

/// The prefix of the pileup table line that records its read settings, before the column header
/// (e.g. `##pileup_settings=mapq20,bq10,flank5`).
pub const SETTINGS_PREFIX: &str = "##pileup_settings=";

/// The MAPQ from which a read is in the high-MAPQ bin (by default).
pub const HIGH_MAPQ: u8 = 20;

pub use crate::read_settings::{FLANK, MIN_BASE_QUALITY};

/// How an indel record's alleles are read from a read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PileupAlleles {
    /// By the read's length change across the repeat tract (`alleles=length`).
    #[default]
    Length,
    /// By matching the read against every allele's haplotype (`alleles=haplotype`).
    Haplotype,
}

impl fmt::Display for PileupAlleles {
    /// The value of the `alleles=` setting: `length` or `haplotype`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            PileupAlleles::Length => "length",
            PileupAlleles::Haplotype => "haplotype",
        })
    }
}

impl std::str::FromStr for PileupAlleles {
    type Err = anyhow::Error;

    /// Parses the value of the `alleles=` setting, as [`fmt::Display`] writes it.
    fn from_str(text: &str) -> Result<Self> {
        match text {
            "length" => Ok(PileupAlleles::Length),
            "haplotype" => Ok(PileupAlleles::Haplotype),
            _ => bail!("expected length or haplotype"),
        }
    }
}

/// How reads are binned and which of their bases count.
///
/// Written as comma-separated settings (see [`fmt::Display`] and [`std::str::FromStr`]), e.g.
/// `mapq20,bq10,flank5`, in pileup tables, feature tables and models. The default `alleles=length`
/// is not written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PileupOptions {
    /// Reads with MAPQ at least this are in the high bin; reads with MAPQ from 1 to one less are
    /// in the low bin, and reads with MAPQ 0 in their own.
    pub high_mapq: u8,
    /// The base quality a SNP base needs to be counted. Under `alleles=haplotype`, an indel
    /// read's base below it matches any allele's base.
    pub min_base_quality: u8,
    /// The aligned bases an indel read needs outside each end of the repeat tract. Under
    /// `alleles=haplotype`, the distance of the anchors from the indel's window.
    pub flank: u64,
    /// How an indel record's alleles are read from a read.
    pub alleles: PileupAlleles,
}

impl Default for PileupOptions {
    /// The high bin from MAPQ [`HIGH_MAPQ`], base quality [`MIN_BASE_QUALITY`] and [`FLANK`]
    /// flank bases.
    fn default() -> Self {
        PileupOptions {
            high_mapq: HIGH_MAPQ,
            min_base_quality: MIN_BASE_QUALITY,
            flank: FLANK,
            alleles: PileupAlleles::default(),
        }
    }
}

impl PileupOptions {
    /// The MAPQ bin of a read: 0 (MAPQ 0), 1 (low) or 2 (high).
    #[must_use]
    pub fn bin(&self, mapq: u8) -> usize {
        match mapq {
            0 => 0,
            q if q < self.high_mapq => 1,
            _ => 2,
        }
    }
}

impl PileupOptions {
    /// The settings as their shared text form holds them.
    fn settings(&self) -> ReadSettings {
        ReadSettings {
            mapq: self.high_mapq,
            min_base_quality: self.min_base_quality,
            flank: self.flank,
        }
    }

    /// The pileup settings that share the read annotations' base quality and flank, so that one
    /// pass over the reads can measure both (see [`PileupOptions::shares_reads_with`]), with the
    /// default MAPQ bins (which the annotations do not use) and `alleles=length`, whatever the
    /// default allele reader. The annotations always read a read's allele by its haplotypes; a
    /// shared pass classifies each read's allele once for both only under `alleles=haplotype`.
    #[must_use]
    pub fn sharing_reads_with(annotations: &ReadAnnotationOptions) -> Self {
        let (min_base_quality, flank) = annotations.settings.alleles_key();
        PileupOptions {
            min_base_quality,
            flank,
            alleles: PileupAlleles::Length,
            ..PileupOptions::default()
        }
    }

    /// True if the pileup has the read annotations' base quality and flank, so that one pass over
    /// the reads can measure both. Under `alleles=haplotype` the pass also classifies each read's
    /// allele once for both (neither reads it with the genotype), and each maps it in its own way;
    /// under `alleles=length` the pileup reads an indel read by its length.
    #[must_use]
    pub fn shares_reads_with(&self, annotations: &ReadAnnotationOptions) -> bool {
        self.settings().alleles_key() == annotations.settings.alleles_key()
    }
}

impl fmt::Display for PileupOptions {
    /// Every setting but the default `alleles=length`, as [`std::str::FromStr`] parses it back:
    /// e.g. `mapq20,bq10,flank5` or `mapq20,bq10,flank5,alleles=haplotype`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.settings().fmt(f)?;
        match self.alleles {
            PileupAlleles::Length => Ok(()),
            PileupAlleles::Haplotype => write!(f, ",alleles={}", self.alleles),
        }
    }
}

impl std::str::FromStr for PileupOptions {
    type Err = anyhow::Error;

    /// Parses comma-separated settings over the defaults: `mapqN` (the high bin's lowest MAPQ),
    /// `bqN`, `flankN` and `alleles=length|haplotype` (`default` alone is the defaults).
    fn from_str(text: &str) -> Result<Self> {
        // A settings text without `alleles=` (as older builds wrote it, and as `Display` writes
        // the length reader) means `alleles=length`, whatever the default reader becomes.
        let mut alleles = PileupAlleles::Length;
        let parse_alleles = |value: &str, item: &str| {
            alleles = value
                .parse()
                .map_err(|error| anyhow::anyhow!("bad allele reader in {item}: {error}"))?;
            Ok(())
        };
        let settings = PileupOptions::default().settings().parse_over_with(
            text,
            "pileup",
            Some(ExtraSetting { prefix: "alleles=", label: "alleles=length|haplotype" }),
            parse_alleles,
        )?;
        if settings.mapq < 2 {
            bail!("the high MAPQ bin must start at 2 or more, so that the low bin is not empty");
        }
        Ok(PileupOptions {
            high_mapq: settings.mapq,
            min_base_quality: settings.min_base_quality,
            flank: settings.flank,
            alleles,
        })
    }
}

impl Evidence for PileupOptions {
    type Row = PileupRow;

    const NAME: &'static str = "pileup";
    const SETTINGS: &'static str = "settings";
    const OPTION: &'static str = "--settings";
    const COLUMNS: &'static [&'static str] = &PILEUP_COLUMNS;
    const SETTINGS_PREFIX: &'static str = SETTINGS_PREFIX;
    /// A table must record its settings.
    const UNRECORDED: Option<Self> = None;

    fn parse_row(line: &str) -> Result<PileupRow> {
        PileupRow::parse(line)
    }

    fn row_key(row: &PileupRow) -> (&str, u64, &str, &str) {
        (&row.chrom, row.pos, &row.reference, &row.alt)
    }
}

impl serde::Serialize for PileupOptions {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> serde::Deserialize<'de> for PileupOptions {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

/// Reads per allele (reference, alternate, other) and MAPQ bin (0, low, high).
pub type AlleleCounts = [[u64; 3]; 3];

/// The allele of a read: the index into [`AlleleCounts`].
pub const REF: usize = 0;
/// See [`REF`].
pub const ALT: usize = 1;
/// See [`REF`].
pub const OTHER: usize = 2;

/// One record of a pileup table: a SNP or indel record's allele read counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PileupRow {
    /// The contig.
    pub chrom: String,
    /// The record's 1-based position.
    pub pos: u64,
    /// The reference allele.
    pub reference: String,
    /// The comma-joined alternate alleles.
    pub alt: String,
    /// The reads overlapping the site (any MAPQ; capped just above [`MAX_READS`]).
    pub n_reads: u64,
    /// The reads per allele and MAPQ bin.
    pub counts: AlleleCounts,
}

impl PileupRow {
    /// The [`PILEUP_COLUMNS`] values, as written to a pileup table.
    #[must_use]
    pub fn to_line(&self) -> String {
        let mut fields = vec![
            self.chrom.clone(),
            self.pos.to_string(),
            self.reference.clone(),
            self.alt.clone(),
        ];
        fields.push(self.n_reads.to_string());
        fields.extend(self.counts.iter().flatten().map(ToString::to_string));
        fields.join("\t")
    }

    /// Parses one pileup table line.
    fn parse(line: &str) -> Result<Self> {
        let fields: Vec<&str> = line.trim_end_matches('\r').split('\t').collect();
        if fields.len() != PILEUP_COLUMNS.len() {
            bail!("expected {} columns, got {}", PILEUP_COLUMNS.len(), fields.len());
        }
        let integer = |index: usize| -> Result<u64> {
            fields[index].parse().with_context(|| {
                format!("{} is not an integer: {:?}", PILEUP_COLUMNS[index], fields[index])
            })
        };
        let mut counts = [[0u64; 3]; 3];
        for (k, count) in counts.iter_mut().flatten().enumerate() {
            *count = integer(5 + k)?;
        }
        Ok(PileupRow {
            chrom: fields[0].to_string(),
            pos: integer(1)?,
            reference: fields[2].to_string(),
            alt: fields[3].to_string(),
            n_reads: integer(4)?,
            counts,
        })
    }
}

/// The rows of one or more pileup tables, with the settings they were measured with.
pub type PileupTables = EvidenceTables<PileupOptions>;

/// Writes rows measured with `options`, of reads aligned as `alignment` records (when known), as a
/// pileup table (see [`write_table`]). Returns the number of rows written.
///
/// # Errors
///
/// Returns an error if the file cannot be written.
pub fn write_pileup_table(
    path: &Path,
    rows: &[PileupRow],
    options: PileupOptions,
    alignment: Option<&AlignmentProvenance>,
) -> Result<usize> {
    write_table(path, options, alignment, rows.iter().map(PileupRow::to_line))
}

/// The bases that tell a record's same-length alleles apart: the 0-based positions at which
/// any of them differs from the reference, and each allele's bases there.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Substitutions {
    /// The 0-based positions, in increasing order.
    positions: Vec<i64>,
    /// The reference bases at the positions (upper case).
    reference: Vec<u8>,
    /// Each alternate allele's bases at the positions (upper case).
    alts: Vec<Vec<u8>>,
}

impl Substitutions {
    /// The substitutions of `alts` (each as long as `reference`) in a record at 1-based `pos`:
    /// the positions where any of them differs from the reference (ignoring case), and each one's
    /// bases there; or `None` if none differs.
    fn of<'a>(
        pos: u64,
        reference: &[u8],
        alts: impl Iterator<Item = &'a [u8]> + Clone,
    ) -> Option<Substitutions> {
        let differs = |offset: usize| {
            alts.clone().any(|alt| !alt[offset].eq_ignore_ascii_case(&reference[offset]))
        };
        let offsets: Vec<usize> = (0..reference.len()).filter(|&offset| differs(offset)).collect();
        if offsets.is_empty() {
            return None;
        }
        let bases = |allele: &[u8]| -> Vec<u8> {
            offsets.iter().map(|&offset| allele[offset].to_ascii_uppercase()).collect()
        };
        let start = (pos - 1) as i64;
        Some(Substitutions {
            positions: offsets.iter().map(|&offset| start + offset as i64).collect(),
            reference: bases(reference),
            alts: alts.map(bases).collect(),
        })
    }

    /// The 0-based, half-open span of the positions.
    fn span(&self) -> (i64, i64) {
        (self.positions[0], self.positions[self.positions.len() - 1] + 1)
    }

    /// The allele of a read's bases at the positions: [`REF`] or [`ALT`] if they are an allele's
    /// bases, [`OTHER`] otherwise, or `None` if a position is deleted, not aligned or below the
    /// base quality.
    fn allele_of(
        &self,
        record: &rust_htslib::bam::Record,
        cigar: &[rust_htslib::bam::record::Cigar],
        options: &PileupOptions,
    ) -> Option<usize> {
        let start = u64::try_from(record.pos()).ok()?;
        let (qualities, sequence) = (record.qual(), record.seq());
        // The read's bases, on the stack for the usual few positions: this runs for every read at
        // every site.
        let mut bases: SmallVec<[u8; 8]> = SmallVec::with_capacity(self.positions.len());
        for &at in &self.positions {
            let query = query_position_at(cigar, start, u64::try_from(at).ok()?)? as usize;
            let quality = *qualities.get(query)?;
            // A missing quality string is stored as 0xff, and does not exclude the base.
            if quality < options.min_base_quality && quality != 0xff {
                return None;
            }
            bases.push(sequence[query].to_ascii_uppercase());
        }
        let bases = bases.as_slice();
        Some(if bases == self.reference.as_slice() {
            REF
        } else if self.alts.iter().any(|alt| alt.as_slice() == bases) {
            ALT
        } else {
            OTHER
        })
    }
}

/// How a site reads the allele of a read.
#[derive(Debug, Clone, PartialEq, Eq)]
enum SiteKind {
    /// A SNP: the read's bases where the alternate alleles substitute a base (one position,
    /// unless a padded record's alternates substitute different bases).
    Snp(Substitutions),
    /// An indel: the read's length change across a repeat tract, with flank bases outside it.
    Indel {
        /// The 0-based first anchor (the first flank base; may be negative).
        first: i64,
        /// The 0-based last anchor (the last flank base).
        last: i64,
        /// The flank bases on each side.
        flank: u64,
        /// The reference tract length.
        length: i64,
        /// The length changes of the alternate alleles with one (not 0).
        deltas: Vec<i64>,
        /// The substitutions of the alternate alleles as long as the reference (e.g. `T` in
        /// `A>T,AT`), which tell apart the reads without a length change.
        same_length: Option<Substitutions>,
    },
    /// An indel read with the haplotype reader (`alleles=haplotype`): the read's allele among
    /// the record's candidate haplotypes, which its target holds (see [`Target::alleles`]), as
    /// the pileup reads it (see [`pileup_allele`]).
    Haplotype,
}

/// True if consecutive skipped reference bases cover the entire half-open annotation span.
/// A deletion still contributes depth, as does a read aligned to either flank of the span.
fn skips_span(
    cigar: &[rust_htslib::bam::record::Cigar],
    start: i64,
    (beg, end): (i64, i64),
) -> bool {
    use rust_htslib::bam::record::Cigar;
    let (mut at, mut skipped_from) = (start, start);
    for op in cigar {
        match *op {
            Cigar::RefSkip(len) => {
                at += i64::from(len);
                if skipped_from <= beg && at >= end {
                    return true;
                }
            }
            Cigar::Match(len) | Cigar::Equal(len) | Cigar::Diff(len) | Cigar::Del(len) => {
                at += i64::from(len);
                skipped_from = at;
            }
            // Operations consuming no reference do not interrupt consecutive skipped bases.
            Cigar::Ins(_) | Cigar::SoftClip(_) | Cigar::HardClip(_) | Cigar::Pad(_) => {}
        }
        if at >= end {
            break;
        }
    }
    false
}

/// A record to count reads at: how it reads alleles, and the 0-based, half-open span a read must
/// overlap to be counted.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Site {
    kind: SiteKind,
    span: (i64, i64),
}

impl Site {
    /// The site of a SNP or indel record read as `alleles=length` reads it, or `None` for other
    /// records and indel records without a pure insertion or deletion allele (see
    /// [`Target::of_record`] for `alleles=haplotype`).
    ///
    /// A SNP's alleles are its bases where any alternate allele substitutes one. An indel's are
    /// its length changes; when the record also has an alternate allele as long as the reference
    /// (e.g. `A>T,AT`), a read without a length change is that allele, the reference or other
    /// by its bases where that allele substitutes them.
    ///
    /// # Arguments
    ///
    /// * `contig` - the contig's sequence (for indel repeat tracts).
    /// * `pos` - the record's 1-based position.
    /// * `reference` - the reference allele.
    /// * `alts` - the alternate alleles.
    /// * `options` - the settings (the indel flank).
    fn of_record<S: AsRef<[u8]>>(
        contig: &[u8],
        pos: u64,
        reference: &[u8],
        alts: &[S],
        options: &PileupOptions,
    ) -> Option<Site> {
        let is_usable = |alt: &&[u8]| *alt != b"*" && *alt != b"." && alt.first() != Some(&b'<');
        let usable = || alts.iter().map(AsRef::as_ref).filter(is_usable);
        match variant_type_of(reference, alts)? {
            VariantType::Snp => {
                // Every usable alternate is as long as the reference and differs at one base.
                let substitutions = Substitutions::of(pos, reference, usable())?;
                let span = substitutions.span();
                Some(Site { kind: SiteKind::Snp(substitutions), span })
            }
            VariantType::Indel => {
                let tract = tract_of_record(contig, pos, reference, alts)?;
                let ((first, last), span) = tract_window(&tract, options.flank);
                let deltas = usable()
                    .filter_map(|alt| length_change(reference, alt))
                    .filter(|&delta| delta != 0)
                    .collect();
                let is_same_length = |alt: &&[u8]| alt.len() == reference.len();
                let same_length =
                    Substitutions::of(pos, reference, usable().filter(is_same_length));
                // A read must also overlap the substituted bases, wherever they are.
                let span = same_length.as_ref().map_or(span, |substitutions| {
                    let (beg, end) = substitutions.span();
                    (span.0.min(beg), span.1.max(end))
                });
                Some(Site {
                    kind: SiteKind::Indel {
                        first,
                        last,
                        flank: options.flank,
                        length: tract.length() as i64,
                        deltas,
                        same_length,
                    },
                    span,
                })
            }
        }
    }
}

/// The reads counted at one site so far.
#[derive(Debug, Clone, Default)]
struct Accumulator {
    n_reads: u64,
    counts: AlleleCounts,
}

impl Accumulator {
    /// True once more than [`MAX_READS`] reads have been counted (the last is not counted at
    /// its alleles): later reads are not read.
    fn is_full(&self) -> bool {
        self.n_reads > MAX_READS
    }
}

/// The allele a read supports at a site ([`REF`], [`ALT`] or [`OTHER`]: an indel's by its length,
/// or by its haplotype), or `None` if it does not cover the site (a substituted base deleted, not
/// aligned or below the base quality; an indel tract the read does not span with its flanks) or
/// its haplotype is not counted (see [`pileup_allele`]). SNP and length sites compare the read's
/// literal SEQ bases (a `=` is a mismatch); a haplotype site takes the read's classification from
/// `read_allele` (which reads `=` as the reference base).
fn allele_of<'r>(
    site: &Site,
    record: &rust_htslib::bam::Record,
    cigar: &[rust_htslib::bam::record::Cigar],
    options: &PileupOptions,
    read_allele: impl FnOnce() -> Option<&'r ReadAllele>,
) -> Option<usize> {
    match &site.kind {
        SiteKind::Snp(substitutions) => substitutions.allele_of(record, cigar, options),
        SiteKind::Indel { first, last, flank, length, deltas, same_length } => {
            let (_, _, observed) = anchored_length(cigar, record.pos(), *first, *last, *flank)?;
            let delta = observed - length;
            if delta == 0 {
                match same_length.as_ref().map(|s| s.allele_of(record, cigar, options)) {
                    None => Some(REF),
                    Some(allele) => allele,
                }
            } else if deltas.contains(&delta) {
                Some(ALT)
            } else {
                Some(OTHER)
            }
        }
        SiteKind::Haplotype => read_allele().and_then(pileup_allele),
    }
}

/// The pileup's allele of a read classified by the haplotype reader: [`REF`] or [`ALT`] if the
/// candidates it matches (exactly, or else at the smallest edit distance) are all REF or all
/// ALTs, so that a read tied between two ALTs is ALT; [`OTHER`] if it matches none and is aligned
/// at both anchors; or `None` if it is tied between REF and an ALT, matches none at a free end
/// (it may be of an allele its bases do not reach), or cannot be read.
fn pileup_allele(allele: &ReadAllele) -> Option<usize> {
    match allele {
        ReadAllele::Exact(candidates) | ReadAllele::Nearest(candidates) => {
            let is_ref = |&index: &u32| index == 0;
            match (candidates.iter().any(is_ref), candidates.iter().all(is_ref)) {
                (true, true) => Some(REF),
                (false, false) => Some(ALT),
                _ => None,
            }
        }
        ReadAllele::NoMatch { anchored: true } => Some(OTHER),
        ReadAllele::NoMatch { anchored: false } | ReadAllele::NotRead => None,
    }
}

/// The bases of a read (upper case), with BAM SEQ '=' resolved where a query base is aligned to a
/// FASTA base. Inserted or soft-clipped '=' has no aligned reference base and remains a literal
/// mismatch, not a wildcard.
fn resolve_reference_bases(
    record: &rust_htslib::bam::Record,
    cigar: &[rust_htslib::bam::record::Cigar],
    contig: &[u8],
) -> Vec<u8> {
    use rust_htslib::bam::record::Cigar;
    let mut bases = record.seq().as_bytes();
    if !bases.contains(&b'=') {
        bases.make_ascii_uppercase();
        return bases;
    }
    let (mut reference, mut query) = (record.pos(), 0usize);
    for op in cigar {
        match *op {
            Cigar::Match(len) | Cigar::Equal(len) | Cigar::Diff(len) => {
                for offset in 0..len as usize {
                    if bases.get(query + offset) == Some(&b'=')
                        && let Some(base) = usize::try_from(reference + offset as i64)
                            .ok()
                            .and_then(|at| contig.get(at))
                    {
                        bases[query + offset] = *base;
                    }
                }
                reference += i64::from(len);
                query += len as usize;
            }
            Cigar::Del(len) | Cigar::RefSkip(len) => reference += i64::from(len),
            Cigar::Ins(len) | Cigar::SoftClip(len) => query += len as usize,
            Cigar::HardClip(_) | Cigar::Pad(_) => {}
        }
    }
    bases.make_ascii_uppercase();
    bases
}

/// A record to measure reads at: its pileup site, its read annotations, or both.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Target {
    /// The site reads are counted at by allele, or `None` if the pileup cannot read the record's
    /// alleles (see [`Target::of_record`]) or the pass does not count reads (a
    /// [`Pass::Annotations`] pass).
    site: Option<Site>,
    /// The read annotations to measure, or `None` if they are not measured.
    annotated: Option<Annotated>,
    /// The record's candidate haplotypes, which both a haplotype site and the read annotations
    /// read a read's allele from (one classification per read), or `None` if neither reads them
    /// (a pileup-only target that is not an indel under `alleles=haplotype`) or the record's
    /// alleles cannot be read (its equivalence window is too long; see
    /// [`crate::haplotype_alleles::MAX_WINDOW`]).
    alleles: Option<HaplotypeAlleles>,
}

/// The read annotations of a record: which reads are counted, and the sums their alleles go to.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Annotated {
    /// The 0-based, half-open span a read must overlap to be counted: the record's REF with the
    /// settings' flank on each side, clipped to the physical contig.
    span: (i64, i64),
    /// The alternate alleles the genotype calls. The sums are of the reference and of the
    /// alternate alleles counted by these (see [`counts_allele`]: ReblockGVCF keeps `AS_RAW_MQ`
    /// for these alleles only); a read of an uncounted alternate is in neither sum.
    called: CalledAlts,
}

impl Annotated {
    /// The read annotations of a record at 1-based `pos` whose genotype calls `called`.
    fn of_record(
        contig: &[u8],
        pos: u64,
        reference: &[u8],
        called: CalledAlts,
        options: &PileupOptions,
    ) -> Annotated {
        let (start, flank) = ((pos - 1) as i64, options.flank as i64);
        let span = (
            (start - flank).max(0),
            (start + reference.len() as i64 + flank).min(contig.len() as i64),
        );
        Annotated { span, called }
    }
}

/// What one pass over the reads measures (see [`measure_sites`]).
#[derive(Debug, Clone, Copy)]
enum Pass<'a> {
    /// The pileup counts alone.
    Pileup,
    /// The read annotations alone, with these settings: no site is built and no read is counted
    /// at the alleles (as [`measure_annotations`] discards the pileup counts).
    Annotations(&'a ReadAnnotationOptions),
    /// The pileup counts and the read annotations, with these settings.
    Both(&'a ReadAnnotationOptions),
}

impl<'a> Pass<'a> {
    /// The read annotations' settings, if the pass measures them.
    fn annotations(self) -> Option<&'a ReadAnnotationOptions> {
        match self {
            Pass::Pileup => None,
            Pass::Annotations(annotations) | Pass::Both(annotations) => Some(annotations),
        }
    }

    /// True if the pass counts the pileup's reads at its sites.
    fn with_sites(self) -> bool {
        !matches!(self, Pass::Annotations(_))
    }
}

impl Target {
    /// The target of a record at 1-based `pos` in a `pass`: its pileup site, if the pass counts
    /// the pileup, and its read annotations, if it measures them (`called` gives the alternate
    /// alleles the record's genotype calls, and is called only then); or `None` if it has
    /// neither.
    ///
    /// Under `alleles=haplotype`, an indel record whose candidate haplotypes can be built has a
    /// haplotype site over its anchors (clipped to the contig); one whose cannot (see
    /// [`HaplotypeAlleles::of_record`]) has its length site (see [`Site::of_record`]), as under
    /// `alleles=length`. SNP records have their SNP site under either.
    ///
    /// In a [`Pass::Annotations`] pass, the target has no site (the pass discards the pileup
    /// counts, so does not count them).
    fn of_record<S: AsRef<[u8]>>(
        contig: &[u8],
        pos: u64,
        reference: &[u8],
        alts: &[S],
        called: impl FnOnce() -> CalledAlts,
        options: &PileupOptions,
        pass: Pass<'_>,
    ) -> Option<Target> {
        let with_sites = pass.with_sites();
        let called = pass.annotations().map(|_| called());
        let haplotype_site = with_sites
            && options.alleles == PileupAlleles::Haplotype
            && variant_type_of(reference, alts) == Some(VariantType::Indel);
        // A pileup-only SNP target reads no haplotypes.
        let alleles = (called.is_some() || haplotype_site)
            .then(|| HaplotypeAlleles::of_record(contig, pos, reference, alts, options.flank))
            .flatten();
        let site = match alleles.as_ref().filter(|_| haplotype_site) {
            Some(alleles) => {
                let (first, last) = alleles.anchors();
                let span = (first.max(0), (last + 1).min(contig.len() as i64));
                Some(Site { kind: SiteKind::Haplotype, span })
            }
            None if with_sites => Site::of_record(contig, pos, reference, alts, options),
            None => None,
        };
        let annotated =
            called.map(|called| Annotated::of_record(contig, pos, reference, called, options));
        (site.is_some() || annotated.is_some()).then_some(Target { site, annotated, alleles })
    }

    /// The 0-based, half-open span holding every read measured at the target.
    fn span(&self) -> (i64, i64) {
        match (self.site.as_ref().map(|site| site.span), self.annotated.as_ref().map(|a| a.span)) {
            (Some((beg, end)), Some((annotated_beg, annotated_end))) => {
                (beg.min(annotated_beg), end.max(annotated_end))
            }
            (Some(span), None) | (None, Some(span)) => span,
            (None, None) => unreachable!("a target has a site or read annotations"),
        }
    }
}

/// Measures reads at targets on one contig, reading targets at most `cluster_gap` apart from one
/// fetch: each read (see [`sweep_clusters`]) is counted at every site whose span it overlaps,
/// until the site is full (at most [`MAX_READS`] reads are counted at a site's alleles), and, with
/// `annotations`, in the read annotations of every target whose annotated span it overlaps (see
/// [`MapqSums`]). Overlapping mates are both counted.
///
/// A site's counts do not depend on whether the read annotations are measured.
fn measure_targets(
    reads: &mut rust_htslib::bam::IndexedReader,
    tid: u32,
    targets: &[Target],
    options: &PileupOptions,
    annotations: Option<&ReadAnnotationOptions>,
    contig: &[u8],
    cluster_gap: i64,
) -> Result<Vec<(Accumulator, MapqSums)>> {
    let spans: Vec<(i64, i64)> = targets.iter().map(Target::span).collect();
    let sums = |target: &Target| MapqSums {
        alleles_read: target.annotated.is_some() && target.alleles.is_some(),
        ..MapqSums::default()
    };
    let mut counting = Counting {
        targets,
        options,
        contig,
        min_mapq: annotations.map_or(0, ReadAnnotationOptions::min_mapq),
        max_annotation_reads: annotations
            .map_or(LEGACY_MAX_READS, ReadAnnotationOptions::max_reads),
        measured: targets.iter().map(|target| (Accumulator::default(), sums(target))).collect(),
    };
    sweep_clusters(reads, tid, &spans, cluster_gap, &mut counting)?;
    Ok(counting.measured)
}

/// The targets [`measure_targets`] measures reads at, with their counts and sums so far.
struct Counting<'a> {
    targets: &'a [Target],
    options: &'a PileupOptions,
    contig: &'a [u8],
    /// The MAPQ a read needs to count in the read annotations.
    min_mapq: u8,
    /// The independently configured annotation cap; pileup still uses its legacy limit.
    max_annotation_reads: u64,
    measured: Vec<(Accumulator, MapqSums)>,
}

/// Lazily decoded data for one read, reused at every overlapping target.
#[derive(Default)]
struct AlleleReadCache {
    cigar: Option<rust_htslib::bam::record::CigarStringView>,
    /// The read's bases with '=' resolved (see [`resolve_reference_bases`]), decoded when its
    /// haplotype allele is first read (by a haplotype site or the read annotations).
    bases: std::cell::OnceCell<Vec<u8>>,
}

impl SweepSites for Counting<'_> {
    type ReadCache = AlleleReadCache;

    /// A target stays open until its site and its sums are both full. Where most reads are below
    /// the annotations' MAPQ the sums fill slowly, and the target is offered every overlapping
    /// read; a read the full site and the sums both pass over costs no more than the checks at
    /// the top of [`Counting::add`] (no CIGAR is decoded and no allele read).
    fn is_full(&self, i: usize) -> bool {
        let (target, (accumulator, sums)) = (&self.targets[i], &self.measured[i]);
        (target.site.is_none() || accumulator.is_full())
            && (target.annotated.is_none() || sums.is_full(self.max_annotation_reads))
    }

    fn add(
        &mut self,
        i: usize,
        record: &rust_htslib::bam::Record,
        (start, end): (i64, i64),
        cache: &mut Self::ReadCache,
    ) {
        let AlleleReadCache { cigar, bases } = cache;
        let target = &self.targets[i];
        let (accumulator, sums) = &mut self.measured[i];
        let mapq = record.mapq();
        let overlaps = |(beg, span_end): (i64, i64)| start < span_end && end > beg;
        // The read overlaps the target's span, which is the site's own unless the read
        // annotations are measured too: each of the two spans is then checked, so that the site
        // counts the reads it would alone.
        let site =
            target.site.as_ref().filter(|site| target.annotated.is_none() || overlaps(site.span));
        let annotated = target.annotated.as_ref().filter(|annotated| {
            !sums.is_full(self.max_annotation_reads)
                && mapq >= self.min_mapq
                && mapq != UNAVAILABLE_MAPQ
                && overlaps(annotated.span)
                && record.cigar_len() > 0
                && !skips_span(
                    cigar.get_or_insert_with(|| record.cigar()),
                    start,
                    (start.max(annotated.span.0), end.min(annotated.span.1)),
                )
        });
        // The site counts the read at its alleles unless it is full, or this read fills it.
        let counted = site.is_some() && !accumulator.is_full() && {
            accumulator.n_reads += 1;
            !accumulator.is_full()
        };
        let called = annotated.and_then(|annotated| {
            sums.add(mapq);
            target.alleles.as_ref().map(|_| annotated.called)
        });
        // Neither the counts nor the sums read this read's allele (e.g. a full site and a MAPQ
        // below the annotations').
        if record.cigar_len() == 0 || !(counted || called.is_some()) {
            return;
        }
        let cigar: &[rust_htslib::bam::record::Cigar] = cigar.get_or_insert_with(|| record.cigar());
        // The read's haplotype allele, classified at most once for the site and the sums.
        let read_allele = std::cell::OnceCell::new();
        let read_allele = || {
            target.alleles.as_ref().map(|alleles| {
                read_allele.get_or_init(|| {
                    let bases =
                        bases.get_or_init(|| resolve_reference_bases(record, cigar, self.contig));
                    let quality = self.options.min_base_quality;
                    alleles.classify(record, bases, cigar, self.contig, quality)
                })
            })
        };
        if let Some(site) = site.filter(|_| counted)
            && let Some(allele) = allele_of(site, record, cigar, self.options, read_allele)
        {
            accumulator.counts[allele][self.options.bin(mapq)] += 1;
        }
        if let Some(called) = called
            && let Some(allele) = read_allele()
        {
            match annotation_sum(allele, |index| counts_allele(called, index)) {
                Some(Sum::Ref) => sums.add_allele(mapq, false),
                Some(Sum::Alt) => sums.add_allele(mapq, true),
                Some(Sum::Neither) | None => {}
            }
        }
    }
}

/// The htslib CRAM fields the pileup reads (FLAG, RNAME, POS, MAPQ, CIGAR, SEQ and QUAL), so CRAM
/// decoding can skip read names, mate fields and tags.
const CRAM_REQUIRED_FIELDS: u32 = 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x200 | 0x400;

/// The reads measured at one SNP or indel record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeasuredSite {
    /// The record and its allele read counts (all 0 unless `counted`, so all 0 for every site of
    /// an annotation-only pass, [`measure_annotations`]).
    pub row: PileupRow,
    /// True if the pass counted the pileup at the record's alleles, so the row belongs in a
    /// pileup table. False for every site of an annotation-only pass ([`measure_annotations`]),
    /// which counts no pileup; and, in a pass that does count it, for an indel record whose
    /// alleles the pileup cannot read (indel records without a pure insertion or deletion allele
    /// under `alleles=length`, and, under `alleles=haplotype`, those whose window is also longer
    /// than [`crate::haplotype_alleles::MAX_WINDOW`]), which is measured only for its read
    /// annotations.
    pub counted: bool,
    /// The read annotations, when they are measured.
    pub mapq: Option<MapqSums>,
}

/// Counts the allele reads of every SNP and indel record (any FILTER) whose POS lies in each
/// region, in region order, then VCF order. Records of other types are skipped, as are indel
/// records without a pure insertion or deletion allele under `alleles=length` (and, under
/// `alleles=haplotype`, those whose window is also longer than
/// [`crate::haplotype_alleles::MAX_WINDOW`]).
///
/// Reads are those that are mapped, primary, not duplicates, not supplementary and pass QC, at
/// any MAPQ. Regions are split into shards measured in parallel on the rayon pool, as `winnowr
/// strlen` measures them.
///
/// # Errors
///
/// Returns an error if a region is malformed or its contig is not in the VCF header or the
/// reference, a record extends past the end of its contig in the reference, or a file cannot be
/// read.
pub fn measure_pileup<S: AsRef<str>>(
    inputs: &ReadInputs<'_>,
    regions: &[S],
    options: &PileupOptions,
) -> Result<Vec<PileupRow>> {
    // Without read annotations, every site measured is counted.
    let sites = measure_sites(inputs, regions, options, Pass::Pileup, "counting the pileup")?;
    let mut timer = PhaseTimer::start();
    let rows = sites.into_iter().map(|site| site.row).collect();
    timer.lap_in("counting the pileup", "building the rows");
    Ok(rows)
}

/// Measures the read annotations (see [`MapqSums`]) of every SNP and indel record (any FILTER)
/// whose POS lies in each region, in region order, then VCF order. The VCF must have one sample,
/// whose genotype says which alternate alleles the allele sums are of.
///
/// Every SNP and indel record gets a measured site, with its read annotations and no pileup
/// counts (it is not `counted`, and its row's counts are 0). The read annotations count the reads
/// [`measure_pileup`] reads (mapped, primary, not duplicates, not supplementary, passing QC) that
/// have at least the annotations' MAPQ (and an available one, i.e. not 255) and overlap the
/// record's REF with the annotations' flank on each side.
///
/// # Errors
///
/// Returns an error if the reads cannot be measured (see [`measure_pileup`]).
pub fn measure_annotations<S: AsRef<str>>(
    inputs: &ReadInputs<'_>,
    regions: &[S],
    annotations: &ReadAnnotationOptions,
) -> Result<Vec<MeasuredSite>> {
    let options = PileupOptions::sharing_reads_with(annotations);
    measure_sites(
        inputs,
        regions,
        &options,
        Pass::Annotations(annotations),
        "measuring the read annotations",
    )
}

/// Measures the read annotations of every SNP and indel record in the regions (see
/// [`measure_annotations`]) and, with `pileup`, the pileup evidence of those settings (the rows
/// [`measure_pileup`] returns).
///
/// Both come from one pass over the reads when the pileup shares the annotations' base quality
/// and flank (see [`PileupOptions::shares_reads_with`]): the rows are then those of the counted
/// sites. Otherwise the reads are read once for each.
///
/// # Errors
///
/// Returns an error if the reads cannot be measured (see [`measure_pileup`]).
pub fn measure_annotations_and_pileup<S: AsRef<str>>(
    inputs: &ReadInputs<'_>,
    regions: &[S],
    annotations: &ReadAnnotationOptions,
    pileup: Option<PileupOptions>,
) -> Result<(Vec<MeasuredSite>, Option<PileupTables>)> {
    let Some(options) = pileup else {
        return Ok((measure_annotations(inputs, regions, annotations)?, None));
    };
    if options.shares_reads_with(annotations) {
        let what = "measuring the read annotations and the pileup";
        let sites = measure_sites(inputs, regions, &options, Pass::Both(annotations), what)?;
        // These cloned rows are retained too; filtering otherwise loses the exact size hint.
        let mut rows = Vec::with_capacity(sites.iter().filter(|site| site.counted).count());
        rows.extend(sites.iter().filter(|site| site.counted).map(|site| site.row.clone()));
        return Ok((sites, Some(PileupTables::new(options, rows))));
    }
    let sites = measure_annotations(inputs, regions, annotations)?;
    // score reports this at startup (see `crate::model_set`).
    log::debug!(
        "The pileup settings {options} read alleles with another base quality or flank than the \
         alignment settings {annotations}: reading the reads again for the pileup evidence"
    );
    let rows = measure_pileup(inputs, regions, &options)?;
    Ok((sites, Some(PileupTables::new(options, rows))))
}

/// Measures the reads at every SNP and indel record (any FILTER) whose POS lies in each region,
/// in region order, then VCF order, from one pass over the reads: as the `pass` says, the allele
/// read counts [`measure_pileup`] returns, the read annotations, or both.
///
/// In a [`Pass::Pileup`] pass, the sites are those of [`measure_pileup`]. In a [`Pass::Both`]
/// pass, every SNP and indel record has a measured site: one whose alleles the pileup cannot
/// read (see [`MeasuredSite::counted`]) has only its read annotations (its row's counts are 0
/// and it is not `counted`), and the rows of the counted sites are those of a [`Pass::Pileup`]
/// pass. In a [`Pass::Annotations`] pass, every SNP and indel record has a measured site too,
/// but no pileup site is built and no read is counted at the alleles: every site is measured
/// only for its read annotations (it is not `counted`, and its row's counts are 0).
///
/// The read annotations must share the reads with `options` (see
/// [`PileupOptions::shares_reads_with`]; the callers in this module see to it): the reads'
/// alleles are read with `options`.
///
/// The pass is timed at debug level as `what` (what the caller measures with it).
fn measure_sites<S: AsRef<str>>(
    inputs: &ReadInputs<'_>,
    regions: &[S],
    options: &PileupOptions,
    pass: Pass<'_>,
    what: &str,
) -> Result<Vec<MeasuredSite>> {
    use rust_htslib::bcf::Read as _;
    let annotations = pass.annotations();
    debug_assert!(
        annotations.is_none_or(|annotations| options.shares_reads_with(annotations)),
        "the alignment settings {annotations:?} do not share the reads with {options}"
    );
    let mut timer = PhaseTimer::start();
    let per_shard = run_shards(inputs, regions, CRAM_REQUIRED_FIELDS, |shard| {
        let mut pending: Vec<(PileupRow, Target)> = Vec::new();
        if !shard.fetch_records(inputs.vcf)? {
            return Ok(Vec::new());
        }
        let mut record = shard.vcf.empty_record();
        let mut fields = crate::vcf::FieldReader::new();
        while let Some(read) = shard.vcf.read(&mut record) {
            read.with_context(|| {
                format!("failed to read {} from {}", shard.chrom, inputs.vcf.display())
            })?;
            let pos = (record.pos() + 1) as u64;
            if pos < shard.start || pos > shard.end {
                continue;
            }
            let alleles = record.alleles();
            let Some((reference, alts)) = alleles.split_first() else { continue };
            if variant_type_of(reference, alts).is_none() {
                continue;
            }
            shard.check_record_end(pos, reference, inputs.reference)?;
            // A single alternate allele is counted whatever the genotype.
            let called = || {
                called_alts(if alts.len() > 1 {
                    fields.genotype(&record)
                } else {
                    Genotype::MISSING
                })
            };
            let Some(target) =
                Target::of_record(shard.contig, pos, reference, alts, called, options, pass)
            else {
                continue;
            };
            let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
            let alt: Vec<String> = alts.iter().map(|alt| text(alt)).collect();
            let row = PileupRow {
                chrom: shard.chrom.to_string(),
                pos,
                reference: text(reference),
                alt: alt.join(","),
                n_reads: 0,
                counts: [[0; 3]; 3],
            };
            pending.push((row, target));
        }
        if pending.is_empty() {
            return Ok(Vec::new());
        }
        let tid = shard.tid(inputs.alignments)?;
        let (rows, targets): (Vec<PileupRow>, Vec<Target>) = pending.into_iter().unzip();
        let measured = measure_targets(
            shard.reads,
            tid,
            &targets,
            options,
            annotations,
            shard.contig,
            shard.cluster_gap,
        )
        .with_context(|| {
            format!("failed to count reads on {}:{}-{}", shard.chrom, shard.start, shard.end)
        })?;
        Ok(rows
            .into_iter()
            .zip(targets)
            .zip(measured)
            .map(|((row, target), (accumulator, sums))| MeasuredSite {
                row: PileupRow { n_reads: accumulator.n_reads, counts: accumulator.counts, ..row },
                counted: target.site.is_some(),
                mapq: annotations.map(|_| sums),
            })
            .collect())
    })?;
    timer.lap_in(what, "the shards");
    // These sites stay live alongside the calls and feature table. Flattening cannot hint at
    // every shard's length, so preallocate instead of retaining geometric spare capacity.
    let mut sites = Vec::with_capacity(per_shard.iter().map(Vec::len).sum());
    for shard in per_shard {
        sites.extend(shard);
    }
    timer.lap_in(what, "collecting the sites");
    Ok(sites)
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;
    use crate::evidence::read_tables;
    use crate::model_evidence::check_options;
    use crate::read_pass::CLUSTER_GAP;
    use crate::testing::{ReadFiles, TestRead, write_bam};

    /// Retained measurements must not carry geometric spare capacity alongside the feature
    /// table. Allow modest slack rather than requiring an allocator's exact capacity.
    #[rstest::rstest]
    #[case::all_counted(false)]
    #[case::mixed(true)]
    fn measured_vectors_do_not_retain_geometric_spare_capacity(#[case] mixed: bool) {
        let dir = TempDir::new().unwrap();
        let mut sequence = vec![b'A'; 200];
        let mut records = Vec::new();
        for pos in (10..=110).step_by(10) {
            records.push(format!("chr1\t{pos}\t.\tA\tC\t50\tPASS\t.\tGT\t0/1"));
            if mixed {
                // Complex indels retain annotations but cannot contribute a pileup row.
                sequence[pos + 3..pos + 5].copy_from_slice(b"CT");
                records.push(format!("chr1\t{}\t.\tCT\tGTT\t50\tPASS\t.\tGT\t0/1", pos + 4));
            }
        }
        let sequence = String::from_utf8(sequence).unwrap();
        let lines: Vec<&str> = records.iter().map(String::as_str).collect();
        let fixture = ReadFiles::write(dir.path(), &[("chr1", &sequence)], &lines, &[]);
        let annotations = ReadAnnotationOptions::default();
        let regions = ["chr1:1-40", "chr1:41-80", "chr1:81-200"];
        let (sites, tables) = measure_annotations_and_pileup(
            &fixture.inputs(),
            &regions,
            &annotations,
            Some(PileupOptions::default()),
        )
        .unwrap();
        let expected_positions: &[u64] = if mixed {
            &[
                10, 14, 20, 24, 30, 34, 40, 44, 50, 54, 60, 64, 70, 74, 80, 84, 90, 94, 100, 104,
                110, 114,
            ]
        } else {
            &[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110]
        };
        let positions: Vec<u64> = sites.iter().map(|site| site.row.pos).collect();
        assert_eq!(positions, expected_positions);
        for site in &sites {
            let counted = site.row.pos % 10 == 0;
            assert_eq!(site.counted, counted);
            assert_eq!(site.row.chrom, "chr1");
            assert_eq!(site.row.reference, if counted { "A" } else { "CT" });
            assert_eq!(site.row.alt, if counted { "C" } else { "GTT" });
        }
        let rows = tables.unwrap().rows;
        let expected_rows: Vec<PileupRow> = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110]
            .into_iter()
            .map(|pos| PileupRow {
                chrom: "chr1".into(),
                pos,
                reference: "A".into(),
                alt: "C".into(),
                n_reads: 0,
                counts: [[0; 3]; 3],
            })
            .collect();
        assert_eq!(rows, expected_rows);
        // A quarter of the live rows allows slack while catching geometric growth and, in the
        // mixed case, allocating the filtered rows for all sites rather than just counted sites.
        assert!(sites.capacity() <= sites.len() * 5 / 4, "{} site slots", sites.capacity());
        assert!(rows.capacity() <= rows.len() * 5 / 4, "{} row slots", rows.capacity());
    }

    /// The reads counted at sites alone, without read annotations.
    fn count_sites(
        reads: &mut rust_htslib::bam::IndexedReader,
        tid: u32,
        sites: &[Site],
        options: &PileupOptions,
    ) -> Result<Vec<Accumulator>> {
        let targets: Vec<Target> = sites
            .iter()
            .map(|site| Target { site: Some(site.clone()), annotated: None, alleles: None })
            .collect();
        let measured = measure_targets(reads, tid, &targets, options, None, &[], CLUSTER_GAP)?;
        Ok(measured.into_iter().map(|(accumulator, _)| accumulator).collect())
    }

    #[test]
    fn settings_parse_print_and_serialize() {
        let default = PileupOptions::default();
        assert_eq!(default.to_string(), "mapq20,bq10,flank5");
        assert_eq!("default".parse::<PileupOptions>().unwrap(), default);
        assert_eq!("".parse::<PileupOptions>().unwrap(), default);
        let other: PileupOptions = "mapq30,bq0,flank2".parse().unwrap();
        assert_eq!(
            other,
            PileupOptions { high_mapq: 30, min_base_quality: 0, flank: 2, ..default }
        );
        assert_eq!(other.to_string().parse::<PileupOptions>().unwrap(), other);
        assert_eq!(serde_json::to_string(&other).unwrap(), "\"mapq30,bq0,flank2\"");
        assert_eq!(serde_json::from_str::<PileupOptions>("\"mapq30,bq0,flank2\"").unwrap(), other);
        for bad in ["mapq1", "flank0", "bq", "other", "mapqx"] {
            assert!(bad.parse::<PileupOptions>().is_err(), "{bad}");
        }
        let error = "flank10001".parse::<PileupOptions>().unwrap_err();
        assert_eq!(error.to_string(), "the flank must be between 1 and 10000, got 10001");
        assert_eq!(
            (default.bin(0), default.bin(1), default.bin(19), default.bin(20)),
            (0, 1, 1, 2)
        );
    }

    const HEADER: &str = "chrom\tpos\tref\talt\tn_reads\tref_mq0\tref_mqlow\tref_mqhigh\talt_mq0\talt_mqlow\talt_mqhigh\tother_mq0\tother_mqlow\tother_mqhigh";

    #[test]
    fn tables_round_trip_and_reject_mixed_or_missing_settings() {
        let dir = TempDir::new().unwrap();
        let rows = vec![
            PileupRow {
                chrom: "chr1".into(),
                pos: 10,
                reference: "A".into(),
                alt: "G".into(),
                n_reads: 40,
                counts: [[21, 1, 0], [0, 2, 16], [0, 0, 0]],
            },
            PileupRow {
                chrom: "chr1".into(),
                pos: 20,
                reference: "AC".into(),
                alt: "A,*".into(),
                n_reads: 0,
                counts: [[0; 3]; 3],
            },
        ];
        let options = PileupOptions::default();
        let path = dir.path().join("p.tsv.gz");
        assert_eq!(write_pileup_table(&path, &rows, options, None).unwrap(), 2);
        let other = dir.path().join("q.tsv");
        write_pileup_table(&other, &rows[..1], options, None).unwrap();
        let tables = read_tables::<PileupOptions>(&[&path, &other]).unwrap();
        assert_eq!(tables.identities.len(), 2);
        assert_eq!(tables.without_identities(), PileupTables::new(options, rows.clone()));

        let mixed = dir.path().join("mixed.tsv");
        write_pileup_table(&mixed, &rows, "mapq30".parse().unwrap(), None).unwrap();
        let message = read_tables::<PileupOptions>(&[&path, &mixed]).unwrap_err().to_string();
        assert!(message.contains("different settings"), "{message}");
        let bare = dir.path().join("bare.tsv");
        std::fs::write(&bare, format!("{HEADER}\n")).unwrap();
        let message = read_tables::<PileupOptions>(&[&bare]).unwrap_err().to_string();
        assert!(message.contains("has no ##pileup_settings= line"), "{message}");
        let bad = dir.path().join("bad.tsv");
        std::fs::write(&bad, format!("{SETTINGS_PREFIX}default\n{HEADER}\nchr1\t1\tA\tG\t1\n"))
            .unwrap();
        let message = format!("{:#}", read_tables::<PileupOptions>(&[&bad]).unwrap_err());
        assert!(message.contains("bad.tsv:3") && message.contains("expected 14"), "{message}");
        let none: [&Path; 0] = [];
        assert!(read_tables::<PileupOptions>(&none).is_err());
    }

    /// The reads' alignment provenance is recorded in its own line, which the rows' reading skips
    /// and older tables lack; the tables given together must agree on it.
    #[test]
    fn the_alignment_provenance_is_recorded() {
        use crate::evidence::read_alignment;
        let dir = TempDir::new().unwrap();
        let rows = [PileupRow {
            chrom: "chr1".into(),
            pos: 10,
            reference: "A".into(),
            alt: "G".into(),
            n_reads: 1,
            counts: [[1, 0, 0], [0; 3], [0; 3]],
        }];
        let options = PileupOptions::default();
        let provenance = crate::testing::bwa_provenance;
        let primary = provenance("primary");
        let path = dir.path().join("p.tsv.gz");
        write_pileup_table(&path, &rows, options, Some(&primary)).unwrap();
        let unknown = dir.path().join("u.tsv");
        write_pileup_table(&unknown, &rows, options, None).unwrap();
        let tables = read_tables::<PileupOptions>(&[&path, &unknown]).unwrap();
        assert_eq!(tables.rows, rows);
        assert_eq!(tables.alignment.as_ref(), Some(&primary));
        assert_eq!(read_alignment(&[&path, &unknown]).unwrap(), Some(primary));
        assert_eq!(read_alignment(&[&unknown]).unwrap(), None);
        assert_eq!(read_tables::<PileupOptions>(&[&unknown]).unwrap().alignment, None);
        let other = dir.path().join("o.tsv");
        write_pileup_table(&other, &rows, options, Some(&provenance("keep-alt"))).unwrap();
        for message in [
            read_alignment(&[&path, &other]).unwrap_err().to_string(),
            read_tables::<PileupOptions>(&[&path, &other]).unwrap_err().to_string(),
        ] {
            assert!(message.contains("were aligned differently: alt-project: "), "{message}");
            assert!(message.contains("o.tsv keep-alt. "), "{message}");
        }
        // A malformed line names the table.
        let bad = dir.path().join("bad.tsv");
        std::fs::write(&bad, format!("{SETTINGS_PREFIX}default\n##alignment=[1]\n{HEADER}\n"))
            .unwrap();
        for error in [
            read_alignment(&[&bad]).unwrap_err(),
            read_tables::<PileupOptions>(&[&bad]).unwrap_err(),
        ] {
            let message = error.to_string();
            assert!(message.contains("bad.tsv has a malformed ##alignment= line"), "{message}");
        }
    }

    /// A table that is not a regular file (e.g. a pipe) is not read for its provenance before
    /// scoring, so that it is not consumed. Opening this pipe, which has no writer, would block,
    /// so the read runs in a child under a deadline: a regression fails rather than hangs.
    #[cfg(unix)]
    #[test]
    fn a_pipe_is_not_read_for_its_provenance() {
        let dir = TempDir::new().unwrap();
        let fifo = dir.path().join("pipe.tsv");
        let status = std::process::Command::new("mkfifo").arg(&fifo).status().unwrap();
        assert!(status.success());
        let log = dir.path().join("child.log");
        let mut processes = crate::testing::TestProcesses::default();
        let envs = [("WINNOWR_PILEUP_FIFO", &fifo)];
        processes.spawn_test("pileup::tests::fifo_provenance_child", envs, &log);
        processes.wait_for_success(std::time::Duration::from_secs(10));
    }

    /// Child of [`a_pipe_is_not_read_for_its_provenance`].
    #[cfg(unix)]
    #[test]
    fn fifo_provenance_child() {
        let Some(fifo) = std::env::var_os("WINNOWR_PILEUP_FIFO") else { return };
        assert_eq!(crate::evidence::read_alignment(&[Path::new(&fifo)]).unwrap(), None);
        crate::testing::child_body_ran();
    }

    /// Settings without `alleles=` (as older builds wrote them) mean the length reader, not
    /// whatever the default reader is.
    #[test]
    fn settings_without_alleles_mean_the_length_reader() {
        for text in ["mapq20,bq10,flank5", "default", "", "mapq30,flank2"] {
            let options: PileupOptions = text.parse().unwrap();
            assert_eq!(options.alleles, PileupAlleles::Length, "{text:?}");
        }
    }

    #[test]
    fn pileup_alleles_setting_round_trips() {
        let default = PileupOptions::default();
        assert_eq!(default.alleles, PileupAlleles::Length);
        let length: PileupOptions = "mapq20,bq10,flank5".parse().unwrap();
        assert_eq!(length, default);
        assert_eq!(length.to_string(), "mapq20,bq10,flank5");
        let explicit: PileupOptions = "alleles=length".parse().unwrap();
        assert_eq!(explicit, default);
        assert_eq!(explicit.to_string(), "mapq20,bq10,flank5");
        let haplotype: PileupOptions = "alleles=haplotype".parse().unwrap();
        assert_eq!(haplotype, PileupOptions { alleles: PileupAlleles::Haplotype, ..default });
        assert_eq!(haplotype.to_string(), "mapq20,bq10,flank5,alleles=haplotype");
        let other: PileupOptions = "flank2,alleles=haplotype,mapq30".parse().unwrap();
        assert_eq!(other.to_string(), "mapq30,bq10,flank2,alleles=haplotype");
        for options in [default, haplotype, other] {
            let json = serde_json::to_string(&options).unwrap();
            assert_eq!(serde_json::from_str::<PileupOptions>(&json).unwrap(), options);
        }
        assert_eq!(
            serde_json::to_string(&haplotype).unwrap(),
            "\"mapq20,bq10,flank5,alleles=haplotype\""
        );
    }

    #[rstest::rstest]
    #[case::unknown_reader(
        "alleles=foo",
        "bad allele reader in alleles=foo: expected length or haplotype"
    )]
    #[case::capitalised(
        "alleles=Haplotype",
        "bad allele reader in alleles=Haplotype: expected length or haplotype"
    )]
    #[case::upper_case(
        "alleles=HAPLOTYPE",
        "bad allele reader in alleles=HAPLOTYPE: expected length or haplotype"
    )]
    #[case::no_reader("alleles=", "bad allele reader in alleles=: expected length or haplotype")]
    #[case::twice(
        "alleles=haplotype,alleles=length",
        "the pileup setting alleles=length|haplotype is given twice ('alleles=haplotype' and \
         'alleles=length')"
    )]
    fn pileup_alleles_setting_errors(#[case] text: &str, #[case] expected: &str) {
        assert_eq!(text.parse::<PileupOptions>().unwrap_err().to_string(), expected);
    }

    #[test]
    fn pileup_tables_of_another_allele_reader_are_refused() {
        let model = Path::new("m.winnowr.json");
        let length = PileupOptions::default();
        let haplotype: PileupOptions = "alleles=haplotype".parse().unwrap();
        for (table, expected) in [(haplotype, length), (length, haplotype)] {
            let message = check_options(table, "pileup tables", expected, model).unwrap_err();
            let message = message.to_string();
            assert!(message.contains(&format!("--settings {expected}`")), "{message}");
        }
    }

    #[test]
    fn mismatched_settings_say_how_to_measure_again() {
        let model = Path::new("m.winnowr.json");
        let (new, other) = (PileupOptions::default(), "mapq30".parse().unwrap());
        assert!(check_options(new, "pileup tables", new, model).is_ok());
        let message = check_options(other, "pileup tables", new, model).unwrap_err();
        assert!(message.to_string().contains("--settings mapq20,bq10,flank5"), "{message}");
    }

    /// 80 bp of left flank ending in C, an A10 tract, and 80 bp of right flank (as in strlen's
    /// tests); the SNP below is at 0-based 122, a G.
    fn reference() -> String {
        format!("{}{}{}", "CGTC".repeat(20), "A".repeat(10), "GCTG".repeat(20))
    }

    fn read<'a>(name: &'a str, pos: i64, cigar: &'a str, mapq: u8) -> TestRead<'a> {
        TestRead { name, pos, cigar, flag: 0, mapq, qual: 30, quals: None, bases: None }
    }

    /// The bases of a 70-base read from 0-based 90 with base `base` at 0-based 122.
    fn snp_bases(base: char) -> String {
        let mut bases: Vec<u8> = reference().as_bytes()[90..160].to_vec();
        bases[32] = base as u8;
        String::from_utf8(bases).unwrap()
    }

    #[test]
    fn counts_snp_alleles_by_mapq() {
        let dir = TempDir::new().unwrap();
        let reference = reference();
        let options = PileupOptions::default();
        assert_eq!(&reference[122..123], "G");
        // Reference reads at MAPQ 0 (an ALT-projected or paralogous copy), alternate reads at
        // MAPQ 60, and reads that do not count.
        let specs: Vec<(String, String, u8, u16, u8)> = vec![
            ("r0a", 'G', 0, 0, 30),
            ("r0b", 'G', 0, 0, 30),
            ("r0c", 'G', 0, 0x10, 30),
            ("rlow", 'G', 7, 0, 30),
            ("a60a", 'T', 60, 0, 30),
            ("a60b", 'T', 60, 0, 30),
            ("a5", 'T', 5, 0, 30),
            ("other", 'C', 60, 0, 30),
            ("lowbq", 'T', 60, 0, 5),
            ("dup", 'T', 60, 0x400, 30),
            ("secondary", 'G', 0, 0x100, 30),
            ("supplementary", 'G', 0, 0x800, 30),
        ]
        .into_iter()
        .map(|(name, base, mapq, flag, qual)| (name.to_string(), snp_bases(base), mapq, flag, qual))
        .collect();
        let mut reads: Vec<TestRead<'_>> = specs
            .iter()
            .map(|(name, bases, mapq, flag, qual)| TestRead {
                flag: *flag,
                qual: *qual,
                bases: Some(bases),
                ..read(name, 90, "70M", *mapq)
            })
            .collect();
        // A read with the SNP base deleted does not count, but overlaps.
        let deleted: String = reference[90..122].to_string() + &reference[123..161];
        reads.push(TestRead { bases: Some(&deleted), ..read("deleted", 90, "32M1D38M", 60) });
        let bam = write_bam(dir.path(), "reads.bam", reference.len() as u64, &reads);
        let site = Site::of_record(reference.as_bytes(), 123, b"G", &["T"], &options).unwrap();
        assert_eq!(site.span, (122, 123));
        let mut reader = rust_htslib::bam::IndexedReader::from_path(&bam).unwrap();
        let counted = count_sites(&mut reader, 0, &[site], &options).unwrap();
        // All but the duplicate, secondary and supplementary overlap.
        assert_eq!(counted[0].n_reads, 10);
        assert_eq!(counted[0].counts, [[3, 1, 0], [0, 1, 2], [0, 0, 1]]);
    }

    #[test]
    fn counts_indel_alleles_across_the_tract() {
        let dir = TempDir::new().unwrap();
        let reference = reference();
        let options = PileupOptions::default();
        // A 1 bp deletion of the A10 tract ([80, 90)): the anchors are 75 and 94.
        let site = Site::of_record(reference.as_bytes(), 80, b"CA", &["C"], &options).unwrap();
        assert_eq!(site.span, (75, 95));
        let reads = vec![
            read("ref0", 50, "70M", 0),
            read("ref60", 50, "70M", 60),
            read("del0_left", 50, "31M1D38M", 0), // placed at the start of the tract
            read("del0_right", 50, "38M1D31M", 0), // placed at its end: the same allele
            read("del60", 50, "35M1D34M", 60),
            read("del2", 50, "35M2D33M", 25), // another length
            read("short", 78, "40M", 60),     // starts after the left anchor
        ];
        let bam = write_bam(dir.path(), "reads.bam", reference.len() as u64, &reads);
        let mut reader = rust_htslib::bam::IndexedReader::from_path(&bam).unwrap();
        let counted = count_sites(&mut reader, 0, &[site], &options).unwrap();
        assert_eq!(counted[0].n_reads, 7);
        assert_eq!(counted[0].counts, [[1, 0, 1], [2, 0, 1], [0, 0, 1]]);
    }

    /// The reference bases of a read from 0-based `start` to `end`, with `changes` (0-based
    /// position, base) substituted.
    fn bases_with(start: usize, end: usize, changes: &[(usize, char)]) -> String {
        let mut bases: Vec<u8> = reference().as_bytes()[start..end].to_vec();
        for &(at, base) in changes {
            bases[at - start] = base as u8;
        }
        String::from_utf8(bases).unwrap()
    }

    #[test]
    fn counts_padded_snp_alleles_at_every_substituted_base() {
        let dir = TempDir::new().unwrap();
        let options = PileupOptions::default();
        // GC>TC,GA at 0-based 122: the alternates substitute different bases.
        assert_eq!(&reference()[122..124], "GC");
        let reads: Vec<(&str, String)> = vec![
            ("ref", bases_with(90, 160, &[])),
            ("tc_a", bases_with(90, 160, &[(122, 'T')])),
            ("tc_b", bases_with(90, 160, &[(122, 'T')])),
            ("ga_a", bases_with(90, 160, &[(123, 'A')])),
            ("ga_b", bases_with(90, 160, &[(123, 'A')])),
            ("ta", bases_with(90, 160, &[(122, 'T'), (123, 'A')])),
        ];
        let mut reads: Vec<TestRead<'_>> = reads
            .iter()
            .map(|(name, bases)| TestRead { bases: Some(bases), ..read(name, 90, "70M", 60) })
            .collect();
        // Ends on the first substituted base, so cannot tell GC from GA: overlaps, not counted.
        let short = bases_with(60, 123, &[]);
        reads.push(TestRead { bases: Some(&short), ..read("short", 60, "63M", 60) });
        let bam = write_bam(dir.path(), "reads.bam", reference().len() as u64, &reads);
        let site =
            Site::of_record(reference().as_bytes(), 123, b"GC", &["TC", "GA"], &options).unwrap();
        let mut reader = rust_htslib::bam::IndexedReader::from_path(&bam).unwrap();
        let counted = count_sites(&mut reader, 0, &[site], &options).unwrap();
        assert_eq!(counted[0].n_reads, 7);
        assert_eq!(counted[0].counts, [[0, 0, 1], [0, 0, 4], [0, 0, 1]]);
    }

    #[test]
    fn counts_alleles_substituted_at_more_bases_than_fit_on_the_stack() {
        let dir = TempDir::new().unwrap();
        let options = PileupOptions::default();
        // Ten substituted bases at 0-based [122, 132), more than the 8 a read's bases hold on the
        // stack: the alternate changes every one.
        let positions: Vec<usize> = (122..132).collect();
        let change = |base: u8| match base {
            b'A' => 'C',
            b'C' => 'G',
            b'G' => 'T',
            _ => 'A',
        };
        let alt: Vec<(usize, char)> =
            positions.iter().map(|&at| (at, change(reference().as_bytes()[at]))).collect();
        let reads: Vec<(&str, String)> = vec![
            ("ref", bases_with(90, 160, &[])),
            ("alt", bases_with(90, 160, &alt)),
            // The alternate but for its last base.
            ("other", bases_with(90, 160, &alt[..alt.len() - 1])),
        ];
        let reads: Vec<TestRead<'_>> = reads
            .iter()
            .map(|(name, bases)| TestRead { bases: Some(bases), ..read(name, 90, "70M", 60) })
            .collect();
        let bam = write_bam(dir.path(), "reads.bam", reference().len() as u64, &reads);
        let substitutions = Substitutions {
            positions: positions.iter().map(|&at| at as i64).collect(),
            reference: reference().as_bytes()[122..132].to_vec(),
            alts: vec![alt.iter().map(|&(_, base)| base as u8).collect()],
        };
        let span = substitutions.span();
        let site = Site { kind: SiteKind::Snp(substitutions), span };
        let mut reader = rust_htslib::bam::IndexedReader::from_path(&bam).unwrap();
        let counted = count_sites(&mut reader, 0, &[site], &options).unwrap();
        assert_eq!(counted[0].n_reads, 3);
        assert_eq!(counted[0].counts, [[0, 0, 1], [0, 0, 1], [0, 0, 1]]);
    }

    #[test]
    fn counts_same_length_alleles_of_indel_records_by_their_bases() {
        let dir = TempDir::new().unwrap();
        let reference = reference();
        let options = PileupOptions::default();
        // CA>C,TA at 0-based 79: a deletion of the A10 tract, and a C>T substitution.
        assert_eq!(&reference[79..80], "C");
        let deleted = bases_with(50, 85, &[]) + &bases_with(86, 120, &[]);
        let reads: Vec<(&str, String, &str, u8)> = vec![
            ("ref", bases_with(50, 120, &[]), "70M", 60),
            ("snp_a", bases_with(50, 120, &[(79, 'T')]), "70M", 60),
            ("snp_b", bases_with(50, 120, &[(79, 'T')]), "70M", 0),
            ("other", bases_with(50, 120, &[(79, 'G')]), "70M", 60),
            ("del", deleted, "35M1D34M", 60),
        ];
        let mut reads: Vec<TestRead<'_>> = reads
            .iter()
            .map(|(name, bases, cigar, mapq)| TestRead {
                bases: Some(bases),
                ..read(name, 50, cigar, *mapq)
            })
            .collect();
        // A low-quality substituted base is not counted.
        let low = bases_with(50, 120, &[(79, 'T')]);
        reads.push(TestRead { qual: 5, bases: Some(&low), ..read("lowbq", 50, "70M", 60) });
        let bam = write_bam(dir.path(), "reads.bam", reference.len() as u64, &reads);
        let site =
            Site::of_record(reference.as_bytes(), 80, b"CA", &["C", "TA"], &options).unwrap();
        let mut reader = rust_htslib::bam::IndexedReader::from_path(&bam).unwrap();
        let counted = count_sites(&mut reader, 0, &[site], &options).unwrap();
        assert_eq!(counted[0].n_reads, 6);
        assert_eq!(counted[0].counts, [[0, 0, 1], [1, 0, 2], [0, 0, 1]]);
    }

    #[test]
    fn sites_of_records() {
        let reference = reference();
        let options = PileupOptions::default();
        let contig = reference.as_bytes();
        let substitutions = |positions: &[i64], reference: &str, alts: &[&str]| Substitutions {
            positions: positions.to_vec(),
            reference: reference.as_bytes().to_vec(),
            alts: alts.iter().map(|alt| alt.as_bytes().to_vec()).collect(),
        };
        // A multi-allelic SNP; an MNP-like record whose alternate differs at its second base.
        let site = Site::of_record(contig, 121, b"G", &["T", "c", "*"], &options).unwrap();
        assert_eq!(site.kind, SiteKind::Snp(substitutions(&[120], "G", &["T", "C"])));
        assert_eq!(site.span, (120, 121));
        let site = Site::of_record(contig, 120, b"CG", &["CT"], &options).unwrap();
        assert_eq!(site.kind, SiteKind::Snp(substitutions(&[120], "G", &["T"])));
        // A padded SNP whose alternates substitute different bases is read at both.
        let site = Site::of_record(contig, 120, b"CG", &["CT", "AG"], &options).unwrap();
        assert_eq!(site.kind, SiteKind::Snp(substitutions(&[119, 120], "CG", &["CT", "AG"])));
        assert_eq!(site.span, (119, 121));
        // A deletion and insertion with their deltas; a complex record is skipped.
        let Some(Site { kind: SiteKind::Indel { deltas, length, same_length, .. }, .. }) =
            Site::of_record(contig, 80, b"CAA", &["C", "CA", "CAAA"], &options)
        else {
            panic!("not an indel")
        };
        assert_eq!((deltas, length, same_length), (vec![-2, -1, 1], 10, None));
        // An indel record with a same-length alternate (as HaplotypeCaller writes at 1/2 sites).
        for (reference, alts) in [(&b"CA"[..], ["C", "TA"]), (b"C", ["T", "CA"])] {
            let Some(Site { kind: SiteKind::Indel { deltas, same_length, .. }, span }) =
                Site::of_record(contig, 80, reference, &alts, &options)
            else {
                panic!("not an indel")
            };
            let delta = if reference.len() == 2 { -1 } else { 1 };
            assert_eq!(deltas, vec![delta]);
            assert_eq!(same_length, Some(substitutions(&[79], "C", &["T"])));
            assert_eq!(span, (75, 95));
        }
        assert!(Site::of_record(contig, 80, b"CA", &["GT"], &options).is_none());
        // An indel record without a pure indel allele has a haplotype site under
        // `alleles=haplotype` alone; an MNP has none under either.
        assert!(pileup_target(contig, 80, b"CA", &["GTT"], &options).is_none());
        let target = pileup_target(contig, 80, b"CA", &["GTT"], &haplotype()).unwrap();
        assert_eq!(target.site.map(|site| site.kind), Some(SiteKind::Haplotype));
        assert!(pileup_target(contig, 80, b"CA", &["GT"], &haplotype()).is_none());
        assert!(Site::of_record(contig, 80, b"C", &["<NON_REF>"], &options).is_none());
    }

    #[test]
    fn measures_records_of_regions_end_to_end() {
        let dir = TempDir::new().unwrap();
        let reference = reference();
        let fasta =
            crate::testing::write_fasta(dir.path(), &[("chr1", &reference), ("chr2", "ACGT")]);
        let header = crate::testing::vcf_header(&[crate::testing::CALL_FIELDS], &["S1"]);
        let records = [
            "chr1\t80\t.\tCA\tC\t50\tPASS\t.\tGT\t0/1",
            "chr1\t123\t.\tG\tT\t50\tPASS\t.\tGT\t1/1",
            "chr1\t125\t.\tGCT\tAGA\t50\tLowQual\t.\tGT\t0/1", // an MNP: skipped
            "chr1\t130\t.\tG\tC\t10\tLowQual\t.\tGT\t0/1",
        ];
        let vcf = crate::testing::write_indexed_vcf(dir.path(), "in.vcf.gz", &header, &records);
        let (r0, a60) = (snp_bases('G'), snp_bases('T'));
        let reads = vec![
            TestRead { bases: Some(&r0), ..read("r0", 90, "70M", 0) },
            TestRead { bases: Some(&a60), ..read("a60", 90, "70M", 60) },
        ];
        let bam = write_bam(dir.path(), "reads.bam", reference.len() as u64, &reads);
        let inputs = ReadInputs::new(&vcf, &bam, &fasta);
        let options = PileupOptions::default();
        let rows = measure_pileup(&inputs, &["chr1", "chr2"], &options).unwrap();
        let summary: Vec<(u64, u64, AlleleCounts)> =
            rows.iter().map(|r| (r.pos, r.n_reads, r.counts)).collect();
        assert_eq!(
            summary,
            [
                // Overlapping the deletion's tract, but not spanning it with flanks.
                (80, 2, [[0; 3]; 3]),
                (123, 2, [[1, 0, 0], [0, 0, 1], [0, 0, 0]]),
                (130, 2, [[1, 0, 1], [0; 3], [0; 3]]),
            ]
        );
        let path = dir.path().join("pileup.tsv.gz");
        write_pileup_table(&path, &rows, options, None).unwrap();
        assert_eq!(
            read_tables::<PileupOptions>(&[&path]).unwrap().without_identities(),
            PileupTables::new(options, rows)
        );
    }

    /// Writes the read files of a VCF of `records` on [`reference`] and the reads.
    fn fixture(dir: &Path, records: &[&str], reads: &[TestRead<'_>]) -> ReadFiles {
        fixture_on(dir, &reference(), records, reads)
    }

    /// [`fixture`] on chr1 of `reference`.
    fn fixture_on(
        dir: &Path,
        reference: &str,
        records: &[&str],
        reads: &[TestRead<'_>],
    ) -> ReadFiles {
        ReadFiles::write(dir, &[("chr1", reference)], records, reads)
    }

    /// A deletion in the A10 tract, an indel record without a pure insertion or deletion allele,
    /// and the SNP at 0-based 122.
    const RECORDS: [&str; 3] = [
        "chr1\t80\t.\tCA\tC\t50\tPASS\t.\tGT\t0/1",
        "chr1\t100\t.\tCT\tGTT\t50\tPASS\t.\tGT\t0/1",
        "chr1\t123\t.\tG\tT\t50\tPASS\t.\tGT\t0/1",
    ];

    /// A read over the SNP at 0-based 122: its name, base there, MAPQ, flag and base quality.
    type SnpRead = (&'static str, char, u8, u16, u8);

    /// Reads over the SNP of [`RECORDS`].
    const SNP_READS: [SnpRead; 11] = [
        ("r0", 'G', 0, 0, 30),
        ("r10", 'G', 10, 0, 30),
        ("r60", 'G', 60, 0, 30),
        ("a60a", 'T', 60, 0, 30),
        ("a60b", 'T', 60, 0x10, 30),
        ("a20", 'T', 20, 0, 30),
        ("other", 'C', 30, 0, 30),
        ("lowbq", 'T', 60, 0, 5),
        ("duplicate", 'T', 60, 0x400, 30),
        ("supplementary", 'G', 60, 0x800, 30),
        ("unavailable", 'G', 255, 0, 30),
    ];

    /// The bases of each of `reads` (see [`snp_bases`]), which [`snp_reads`] borrows.
    fn bases_of(reads: &[SnpRead]) -> Vec<String> {
        reads.iter().map(|read| snp_bases(read.1)).collect()
    }

    /// `reads` as 70-base reads from 0-based 90, with their `bases` (see [`bases_of`]).
    fn snp_reads<'a>(reads: &[SnpRead], bases: &'a [String]) -> Vec<TestRead<'a>> {
        reads
            .iter()
            .zip(bases)
            .map(|(&(name, _, mapq, flag, qual), bases)| TestRead {
                flag,
                qual,
                bases: Some(bases),
                ..read(name, 90, "70M", mapq)
            })
            .collect()
    }

    /// Measures the reads at the records as `winnowr score` does when it writes the pileup too:
    /// the read annotations (`annotations`) and the allele counts of the pileup that shares their
    /// reads (see [`measure_sites`]), under `alleles=length`. [`measure_annotations`] builds no
    /// sites, so its sites have no counts; each site's sums are checked to be those of
    /// [`measure_annotations`].
    fn shared_sites(
        inputs: &ReadInputs<'_>,
        regions: &[&str],
        annotations: &ReadAnnotationOptions,
    ) -> Result<Vec<MeasuredSite>> {
        shared_sites_with(inputs, regions, annotations, PileupAlleles::Length)
    }

    /// [`shared_sites`], with the pileup reading indel alleles with `alleles`.
    fn shared_sites_with(
        inputs: &ReadInputs<'_>,
        regions: &[&str],
        annotations: &ReadAnnotationOptions,
        alleles: PileupAlleles,
    ) -> Result<Vec<MeasuredSite>> {
        Ok(alone_and_shared(inputs, regions, annotations, alleles)?.1)
    }

    /// The sites of the annotations' own pass ([`measure_annotations`]) and of
    /// [`shared_sites_with`], whose sums are checked to be the same.
    fn alone_and_shared(
        inputs: &ReadInputs<'_>,
        regions: &[&str],
        annotations: &ReadAnnotationOptions,
        alleles: PileupAlleles,
    ) -> Result<(Vec<MeasuredSite>, Vec<MeasuredSite>)> {
        let options = PileupOptions { alleles, ..PileupOptions::sharing_reads_with(annotations) };
        let shared = measure_sites(inputs, regions, &options, Pass::Both(annotations), "test")?;
        let alone = measure_annotations(inputs, regions, annotations)?;
        assert_eq!(sums_of(&alone), sums_of(&shared), "the annotations' own pass");
        Ok((alone, shared))
    }

    /// The position and sums of each site.
    fn sums_of(sites: &[MeasuredSite]) -> Vec<(u64, Option<MapqSums>)> {
        sites.iter().map(|site| (site.row.pos, site.mapq)).collect()
    }

    /// The rows of the counted sites.
    fn counted_rows(sites: &[MeasuredSite]) -> Vec<PileupRow> {
        sites.iter().filter(|site| site.counted).map(|site| site.row.clone()).collect()
    }

    /// Measures [`RECORDS`] with [`SNP_READS`] and reads beside the SNP, with read annotations
    /// in the pileup's pass; returns the sites and the rows of the pileup alone.
    fn measure_annotated(
        options: &PileupOptions,
        annotations: &ReadAnnotationOptions,
    ) -> (Vec<MeasuredSite>, Vec<PileupRow>) {
        let dir = TempDir::new().unwrap();
        let bases = bases_of(&SNP_READS);
        let mut reads = snp_reads(&SNP_READS, &bases);
        // Reads beside the SNP at 0-based 122: their last (or first) base is 5 or 6 bases away.
        // They have the reference's bases.
        let contig = reference();
        let beside: Vec<(&str, i64, String, String, u8)> = [
            ("left6", 57, 60, 60),
            ("left5", 58, 60, 40),
            ("right5", 127, 30, 40),
            ("right6", 128, 30, 60),
        ]
        .into_iter()
        .map(|(name, pos, len, mapq): (&str, usize, usize, u8)| {
            (name, pos as i64, format!("{len}M"), contig[pos..pos + len].to_string(), mapq)
        })
        .collect();
        reads.extend(beside.iter().map(|(name, pos, cigar, bases, mapq)| TestRead {
            bases: Some(bases),
            ..read(name, *pos, cigar, *mapq)
        }));
        let fixture = fixture(dir.path(), &RECORDS, &reads);
        let sites =
            measure_sites(&fixture.inputs(), &["chr1"], options, Pass::Both(annotations), "test")
                .unwrap();
        let rows = measure_pileup(&fixture.inputs(), &["chr1"], options).unwrap();
        (sites, rows)
    }

    /// The annotations' pass discards the pileup counts, so it builds no sites and counts no
    /// reads at them, and measures the same read annotations as the pass that counts both.
    #[rstest::rstest]
    fn annotation_only_pass_measures_no_pileup_counts(
        #[values(PileupAlleles::Length, PileupAlleles::Haplotype)] alleles: PileupAlleles,
    ) {
        let annotations = ReadAnnotationOptions::default();
        let pileup = PileupOptions { alleles, ..PileupOptions::sharing_reads_with(&annotations) };
        let dir = TempDir::new().unwrap();
        let bases = bases_of(&SNP_READS);
        let reads = snp_reads(&SNP_READS, &bases);
        let fixture = fixture(dir.path(), &RECORDS, &reads);
        let inputs = fixture.inputs();
        let alone = measure_annotations(&inputs, &["chr1"], &annotations).unwrap();
        let (shared, _) =
            measure_annotations_and_pileup(&inputs, &["chr1"], &annotations, Some(pileup)).unwrap();
        assert_eq!(alone.len(), RECORDS.len());
        assert!(shared.iter().any(|site| site.counted && site.row.n_reads > 0));
        for (site, counted) in alone.iter().zip(&shared) {
            assert!(!site.counted, "{site:?}");
            assert_eq!((site.row.n_reads, site.row.counts), (0, [[0; 3]; 3]), "{site:?}");
            assert_eq!(site.mapq, counted.mapq, "{site:?}");
            assert_eq!(site.row.pos, counted.row.pos);
        }
    }

    /// The sites of the annotations' own pass and of the pass that counts the pileup too (reading
    /// indel alleles with `alleles`), for one record measured with `reads`.
    fn both_passes(
        record: &str,
        reads: &[TestRead<'_>],
        alleles: PileupAlleles,
    ) -> (MeasuredSite, MeasuredSite) {
        let annotations = ReadAnnotationOptions::default();
        let dir = TempDir::new().unwrap();
        let contig = reference();
        let fixture = fixture_on(dir.path(), &contig, &[record], reads);
        let (alone, shared) =
            alone_and_shared(&fixture.inputs(), &["chr1"], &annotations, alleles).unwrap();
        let ([alone], [shared]) = (alone.as_slice(), shared.as_slice()) else { panic!() };
        (alone.clone(), shared.clone())
    }

    /// Under a cap below 600, the annotations' own pass reads only as many reads as the cap (it
    /// has no pileup to fill), where the pass that counts the pileup too reads until the pileup is
    /// full: the sums are the same, and only the shared pass has counts.
    #[test]
    fn annotation_only_pass_stops_at_the_cap_with_the_same_sums() {
        let cap = 50;
        let annotations: ReadAnnotationOptions = format!("maxreads{cap}").parse().unwrap();
        let dir = TempDir::new().unwrap();
        let bases = snp_bases('G');
        let names: Vec<String> = (0..700).map(|i| format!("r{i}")).collect();
        let reads: Vec<TestRead<'_>> = names
            .iter()
            .map(|name| TestRead { bases: Some(&bases), ..read(name, 90, "70M", 60) })
            .collect();
        let fixture = fixture(dir.path(), &RECORDS[2..], &reads);
        let alone = measure_annotations(&fixture.inputs(), &["chr1"], &annotations).unwrap();
        let shared = shared_sites(&fixture.inputs(), &["chr1"], &annotations).unwrap();
        let ([alone], [shared]) = (alone.as_slice(), shared.as_slice()) else { panic!() };
        let sums = MapqSums {
            n_reads: cap,
            sum_sq: cap * 3600,
            ref_sum_sq: cap * 3600,
            alt_sum_sq: 0,
            alleles_read: true,
        };
        assert_eq!((alone.mapq, shared.mapq), (Some(sums), Some(sums)));
        // The shared pass went on to fill the pileup (601 reads); the annotations' did not count
        // any, having stopped once its sums were full.
        assert_eq!(shared.row.n_reads, 601);
        assert_eq!((alone.counted, alone.row.n_reads), (false, 0));
    }

    /// Ties are dropped from the sums alike in both passes, whichever alleles tie and whichever
    /// way the shared pass's pileup reads indels: a read tied between two called ALTs (in
    /// `A>AT,AG` called `1/2`, a read inserting one low-quality base matches both exactly) and a
    /// read tied between REF and an ALT (in `A>T,AT` called `0/2`, a read inserting an A is one
    /// edit from REF and from `AT`) are in neither sum.
    ///
    /// The pileup counts the ALT/ALT tie as ALT under either reader. Of the REF/ALT case's reads
    /// (the tied read, and a read of the reference), `alleles=length` counts the tied read's
    /// inserted A as the ALT, and `alleles=haplotype` leaves it uncounted; the reference's read
    /// is REF under both.
    #[rstest::rstest]
    #[case::alt_and_alt(
        "A>AT,AG",
        "1/2",
        true,
        (1, 0, 0),
        high([0, 1, 0]),
        high([0, 1, 0])
    )]
    #[case::ref_and_alt(
        "A>T,AT",
        "0/2",
        false,
        (2, 900, 0),
        high([1, 1, 0]),
        high([1, 0, 0])
    )]
    fn a_tied_read_is_the_same_in_both_passes(
        #[case] alleles: &str,
        #[case] genotype: &str,
        #[case] low_quality: bool,
        #[case] expected: (u64, u64, u64),
        #[case] length_counts: AlleleCounts,
        #[case] haplotype_counts: AlleleCounts,
        #[values(PileupAlleles::Length, PileupAlleles::Haplotype)] reader: PileupAlleles,
    ) {
        let r = reference();
        let (reference_allele, alts) = alleles.split_once('>').unwrap();
        let record =
            format!("chr1\t90\t.\t{reference_allele}\t{alts}\t50\tPASS\t.\tGT\t{genotype}");
        let (bases, cigar) = if low_quality {
            (format!("{}C{}", &r[50..90], &r[90..120]), "40M1I30M")
        } else {
            (format!("{}A{}", &r[50..90], &r[90..119]), "40M1I29M")
        };
        let mut quals = vec![30; bases.len()];
        if low_quality {
            quals[40] = 5;
        }
        let tied =
            TestRead { quals: Some(&quals), bases: Some(&bases), ..read("tied", 50, cigar, 30) };
        let mut reads = vec![tied];
        if !low_quality {
            reads.push(TestRead { bases: Some(&r[50..120]), ..read("ref", 50, "70M", 30) });
        }
        // `both_passes` checks that the two passes' sums are the same.
        let (alone, shared) = both_passes(&record, &reads, reader);
        let sums = alone.mapq.unwrap();
        assert!(sums.alleles_read);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), expected);
        let counts = match reader {
            PileupAlleles::Length => length_counts,
            PileupAlleles::Haplotype => haplotype_counts,
        };
        assert!(shared.counted);
        assert_eq!((shared.row.n_reads, shared.row.counts), (reads.len() as u64, counts));
    }

    #[test]
    fn measures_mapq_sums_of_the_reads_over_each_record() {
        let (options, annotations) = (PileupOptions::default(), ReadAnnotationOptions::default());
        let contig = reference();
        assert!(Site::of_record(contig.as_bytes(), 100, b"CT", &["GTT"], &options).is_none());
        let (sites, _) = measure_annotated(&options, &annotations);
        let summary: Vec<(u64, bool, Option<MapqSums>)> =
            sites.iter().map(|site| (site.row.pos, site.counted, site.mapq)).collect();
        let sq = |mapq: u64| mapq * mapq;
        assert_eq!(
            summary,
            [
                // Only the reads left of the SNP reach the deletion, and span its tract.
                (
                    80,
                    true,
                    Some(MapqSums {
                        n_reads: 2,
                        sum_sq: sq(60) + sq(40),
                        ref_sum_sq: sq(60) + sq(40),
                        alt_sum_sq: 0,
                        alleles_read: true,
                    })
                ),
                // No pileup row, but the reads over the SNP with MAPQ from 20, and those left of
                // it, all have the reference's haplotype over the complex allele's window.
                (
                    100,
                    false,
                    Some(MapqSums {
                        n_reads: 8,
                        sum_sq: 4 * sq(60) + sq(20) + sq(30) + sq(60) + sq(40),
                        ref_sum_sq: 4 * sq(60) + sq(20) + sq(30) + sq(60) + sq(40),
                        alt_sum_sq: 0,
                        alleles_read: true,
                    })
                ),
                // Not the reads below MAPQ 20, the duplicate, the supplementary alignment, the
                // read without a MAPQ, or the reads ending 6 bases away. The read with another
                // base and the one with a low-quality base are in neither allele's sum.
                (
                    123,
                    true,
                    Some(MapqSums {
                        n_reads: 8,
                        sum_sq: 4 * sq(60) + sq(20) + sq(30) + 2 * sq(40),
                        ref_sum_sq: sq(60),
                        alt_sum_sq: 2 * sq(60) + sq(20),
                        alleles_read: true,
                    })
                ),
            ]
        );
        // The record without a pileup site has no counts; the SNP's are the pileup's, at any
        // MAPQ and over the SNP alone.
        assert_eq!((sites[1].row.n_reads, sites[1].row.counts), (0, [[0; 3]; 3]));
        assert_eq!(sites[2].row.n_reads, 9);
        assert_eq!(sites[2].row.counts, [[1, 1, 2], [0, 0, 3], [0, 0, 1]]);
    }

    #[rstest::rstest]
    #[case::defaults("default", "default")]
    #[case::any_mapq("default", "mapq0")]
    #[case::other_bins_and_mapq("mapq30", "mapq1")]
    #[case::narrow_flank("flank2", "flank2")]
    #[case::wide_flank_and_any_base("bq0,flank40", "mapq10,bq0,flank40")]
    #[case::haplotype("alleles=haplotype", "default")]
    #[case::haplotype_wide_flank("bq0,flank40,alleles=haplotype", "mapq10,bq0,flank40")]
    fn read_annotations_leave_the_pileup_rows_as_they_are(
        #[case] options: PileupOptions,
        #[case] annotations: ReadAnnotationOptions,
    ) {
        let (sites, rows) = measure_annotated(&options, &annotations);
        // The record without a pure indel allele has a row only under `alleles=haplotype`.
        let positions: &[u64] = match options.alleles {
            PileupAlleles::Length => &[80, 123],
            PileupAlleles::Haplotype => &[80, 100, 123],
        };
        assert_eq!(rows.iter().map(|row| row.pos).collect::<Vec<_>>(), positions);
        assert_eq!(counted_rows(&sites), rows);
        assert_eq!(sites.len(), 3);
        assert!(sites.iter().all(|site| site.mapq.is_some()));
    }

    #[rstest::rstest]
    #[case::length(PileupAlleles::Length, &[80, 123])]
    #[case::haplotype(PileupAlleles::Haplotype, &[80, 100, 123])]
    fn sites_without_read_annotations_are_the_pileup_rows(
        #[case] alleles: PileupAlleles,
        #[case] positions: &[u64],
    ) {
        let dir = TempDir::new().unwrap();
        let fixture = fixture(dir.path(), &RECORDS, &[read("r", 90, "70M", 60)]);
        let options = PileupOptions { alleles, ..PileupOptions::default() };
        let sites =
            measure_sites(&fixture.inputs(), &["chr1"], &options, Pass::Pileup, "test").unwrap();
        let summary: Vec<(u64, bool, Option<MapqSums>)> =
            sites.iter().map(|site| (site.row.pos, site.counted, site.mapq)).collect();
        let expected: Vec<(u64, bool, Option<MapqSums>)> =
            positions.iter().map(|&pos| (pos, true, None)).collect();
        assert_eq!(summary, expected);
    }

    #[test]
    fn pileup_settings_say_whether_they_read_alleles_as_annotations_do() {
        let annotations: ReadAnnotationOptions = "mapq1,bq7,flank3".parse().unwrap();
        let pileup = PileupOptions::sharing_reads_with(&annotations);
        assert_eq!(pileup, "mapq20,bq7,flank3".parse().unwrap());
        assert!(pileup.shares_reads_with(&annotations));
        // The MAPQs do not matter (they mean different things); the base quality and flank do.
        let reads_alike = |settings: &str| {
            settings.parse::<PileupOptions>().unwrap().shares_reads_with(&annotations)
        };
        assert!(reads_alike("mapq30,bq7,flank3"));
        assert!(!reads_alike("bq10,flank3"));
        assert!(!reads_alike("bq7,flank5"));
    }

    /// The sums' alternate allele is the one the genotype calls, where the pileup counts a read
    /// with any alternate allele of the record.
    #[rstest::rstest]
    #[case::first_alt_called("0/1", [1, 1, 0])]
    #[case::second_alt_called("0/2", [1, 0, 1])]
    #[case::hom_alt("2/2", [1, 0, 1])]
    #[case::both_called("1/2", [1, 1, 1])]
    #[case::hom_ref_counts_every_alt("0/0", [1, 1, 1])]
    #[case::missing_counts_every_alt("./.", [1, 1, 1])]
    fn allele_sums_are_of_the_called_alternate_alleles(
        #[case] genotype: &str,
        #[case] in_sums: [u64; 3],
    ) {
        let dir = TempDir::new().unwrap();
        // The reference base, each alternate allele's, and another, at MAPQs that tell them
        // apart in the sums.
        let reads: [SnpRead; 4] = [
            ("ref", 'G', 20, 0, 30),
            ("alt1", 'T', 30, 0, 30),
            ("alt2", 'C', 40, 0, 30),
            ("other", 'A', 50, 0, 30),
        ];
        let bases = bases_of(&reads);
        let record = format!("chr1\t123\t.\tG\tT,C\t50\tPASS\t.\tGT\t{genotype}");
        let fixture = fixture(dir.path(), &[&record], &snp_reads(&reads, &bases));
        let annotations = ReadAnnotationOptions::default();
        let sites = shared_sites(&fixture.inputs(), &["chr1"], &annotations).unwrap();
        let [site] = sites.as_slice() else { panic!("{sites:?}") };
        // The pileup counts both alternate alleles, whatever the genotype.
        assert_eq!(site.row.counts, [[0, 0, 1], [0, 0, 2], [0, 0, 1]]);
        let [in_ref, in_alt1, in_alt2] = in_sums;
        assert_eq!(
            site.mapq,
            Some(MapqSums {
                n_reads: 4,
                sum_sq: 400 + 900 + 1600 + 2500,
                ref_sum_sq: in_ref * 400,
                alt_sum_sq: in_alt1 * 900 + in_alt2 * 1600,
                alleles_read: true,
            })
        );
    }

    /// The allele sums of one record measured with `reads`, each its name, 0-based position,
    /// CIGAR, bases and MAPQ.
    fn sums_at(record: &str, reads: &[(&str, i64, &str, &str, u8)]) -> (MapqSums, AlleleCounts) {
        sums_on(&reference(), record, reads)
    }

    /// [`sums_at`] on the `reference` sequence: the sums, and the pileup row's counts.
    fn sums_on(
        reference: &str,
        record: &str,
        reads: &[(&str, i64, &str, &str, u8)],
    ) -> (MapqSums, AlleleCounts) {
        let reads: Vec<TestRead<'_>> = reads
            .iter()
            .map(|&(name, pos, cigar, bases, mapq)| TestRead {
                bases: Some(bases),
                ..read(name, pos, cigar, mapq)
            })
            .collect();
        sums_with(reference, record, &reads)
    }

    /// [`sums_on`] with the reads as given.
    fn sums_with(
        reference: &str,
        record: &str,
        reads: &[TestRead<'_>],
    ) -> (MapqSums, AlleleCounts) {
        let dir = TempDir::new().unwrap();
        let fixture = fixture_on(dir.path(), reference, &[record], reads);
        let annotations = ReadAnnotationOptions::default();
        let sites = shared_sites(&fixture.inputs(), &["chr1"], &annotations).unwrap();
        let [site] = sites.as_slice() else { panic!("{sites:?}") };
        (site.mapq.unwrap(), site.row.counts)
    }

    /// The reference from 0-based `start` to `end`, with `edits` (0-based position, base)
    /// substituted.
    fn edited(start: usize, end: usize, edits: &[(usize, u8)]) -> String {
        let mut bases = reference().as_bytes()[start..end].to_vec();
        for &(at, base) in edits {
            bases[at - start] = base;
        }
        String::from_utf8(bases).unwrap()
    }

    /// A read with an uncalled alternate allele is in neither allele's sum, though it shares the
    /// reference's bases where the called alleles differ: in `GC>TC,GA` called `0/1`, a `GA`
    /// read has the reference's `G` (GATK gives it to `GA`, which ReblockGVCF drops).
    #[test]
    fn reads_of_an_uncalled_alternate_are_in_neither_sum() {
        let record = "chr1\t123\t.\tGC\tTC,GA\t50\tPASS\t.\tGT\t0/1";
        let (gc, tc, ga) = (
            edited(90, 160, &[]),
            edited(90, 160, &[(122, b'T')]),
            edited(90, 160, &[(123, b'A')]),
        );
        let (sums, counts) = sums_at(
            record,
            &[("gc", 90, "70M", &gc, 20), ("tc", 90, "70M", &tc, 30), ("ga", 90, "70M", &ga, 40)],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (3, 400, 900));
        assert!(sums.alleles_read);
        // The pileup counts every alternate allele: `GA` too.
        assert_eq!(counts, [[0, 0, 1], [0, 0, 2], [0; 3]]);
    }

    /// The alleles of a record whose called alternate is of another kind than the record's are
    /// read as the record's are: in `A>T,AT` at the A10 tract, a read inserting `T` is not the
    /// reference when only `T` is called, and a `T` read is not the reference when only `AT` is.
    #[rstest::rstest]
    #[case::snp_called("0/1", 400, 900)]
    #[case::insertion_called("0/2", 400, 1600)]
    fn called_alternates_of_another_kind_than_the_record(
        #[case] genotype: &str,
        #[case] ref_sum_sq: u64,
        #[case] alt_sum_sq: u64,
    ) {
        let record = format!("chr1\t81\t.\tA\tT,AT\t50\tPASS\t.\tGT\t{genotype}");
        let (same, t) = (edited(50, 120, &[]), edited(50, 120, &[(80, b'T')]));
        let insertion = format!("{}T{}", edited(50, 81, &[]), edited(81, 120, &[]));
        let (sums, counts) = sums_at(
            &record,
            &[
                ("ref", 50, "70M", &same, 20),
                ("t", 50, "70M", &t, 30),
                ("ins", 50, "31M1I39M", &insertion, 40),
            ],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (3, ref_sum_sq, alt_sum_sq));
        assert!(sums.alleles_read);
        // The pileup counts both alternate alleles, whatever the genotype.
        assert_eq!(counts, [[0, 0, 1], [0, 0, 2], [0; 3]]);
    }

    /// The reference from 0-based 50 to 120 with `inserted` inserted before 0-based `at`.
    fn inserted(at: usize, inserted: &str) -> String {
        format!("{}{inserted}{}", edited(50, at, &[]), edited(at, 120, &[]))
    }

    /// A read of a called insertion's length is in the ALT sum only if it has the inserted bases
    /// across the tract, where the pileup counts it by its length: in `A>T,AT` called `0/2`, and
    /// in `A>AT` called `0/1`, a read inserting `A` (`AA`, not `AT`) is one edit from REF and from
    /// `AT`, and counts towards the depth only. A read inserting a `T` further along the A10 tract
    /// is one edit from REF and two from `AT`, so its nearest allele is REF.
    #[rstest::rstest]
    #[case::with_a_snp("chr1\t81\t.\tA\tT,AT\t50\tPASS\t.\tGT\t0/2")]
    #[case::alone("chr1\t81\t.\tA\tAT\t50\tPASS\t.\tGT\t0/1")]
    fn a_called_insertion_is_matched_by_its_bases(#[case] record: &str) {
        let same = edited(50, 120, &[]);
        let (t, a, t_later) = (inserted(81, "T"), inserted(81, "A"), inserted(84, "T"));
        let (sums, counts) = sums_at(
            record,
            &[
                ("ref", 50, "70M", &same, 20),
                ("t", 50, "31M1I39M", &t, 30),
                ("a", 50, "31M1I39M", &a, 40),
                ("t_later", 50, "34M1I36M", &t_later, 50),
            ],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (4, 400 + 2500, 900));
        assert!(sums.alleles_read);
        // The pileup counts every read of the insertion's length.
        assert_eq!(counts, [[0, 0, 1], [0, 0, 3], [0; 3]]);
    }

    /// A read's bases below the base quality, and its `N`s, match any of the allele's; its other
    /// bases are compared. In `A>T,AT` called `0/2`, the inserted base alone is low quality or
    /// `N`, and a read whose high-quality base before it is not the allele's is in neither sum.
    #[test]
    fn low_quality_and_n_bases_match_any_allele_base() {
        let record = "chr1\t81\t.\tA\tT,AT\t50\tPASS\t.\tGT\t0/2";
        let (a, n) = (inserted(81, "A"), inserted(81, "N"));
        // The padding base (0-based 80) is not the allele's `A`.
        let mismatched = format!("{}A{}", edited(50, 81, &[(80, b'G')]), edited(81, 120, &[]));
        // Only the inserted base (query position 31) is below the base quality.
        let mut quals = vec![30; a.len()];
        quals[31] = 5;
        let reads = [
            TestRead {
                bases: Some(&a),
                quals: Some(&quals),
                ..read("low_quality", 50, "31M1I39M", 30)
            },
            TestRead { bases: Some(&n), ..read("n", 50, "31M1I39M", 40) },
            TestRead { bases: Some(&a), ..read("a", 50, "31M1I39M", 50) },
            TestRead {
                bases: Some(&mismatched),
                quals: Some(&quals),
                ..read("mismatched", 50, "31M1I39M", 60)
            },
        ];
        let (sums, counts) = sums_with(&reference(), record, &reads);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (4, 0, 900 + 1600));
        assert_eq!(counts, [[0; 3], [0, 0, 4], [0; 3]]);
    }

    /// A long REF is read across its whole span: in `C G7 A4 > C G7 A3` the REF starts more than
    /// the flank before the A4 tract, and in `C A4 G10 > C A3 G10` it ends more than the flank
    /// after it. A read of the called deletion is in the ALT sum, as is a read of its length with
    /// another base inside the anchors (one edit from the deletion, two from REF).
    #[rstest::rstest]
    #[case::ref_before_the_tract(
        format!("{}CGGGGGGGAAAA{}", "CGTC".repeat(20), "CTCG".repeat(20)),
        "CGGGGGGGAAAA",
        "CGGGGGGGAAA",
        88,
        86
    )]
    #[case::ref_after_the_tract(
        format!("{}CAAAAGGGGGGGGGG{}", "CGTC".repeat(20), "CATG".repeat(20)),
        "CAAAAGGGGGGGGGG",
        "CAAAGGGGGGGGGG",
        81,
        87
    )]
    fn long_refs_are_read_across_their_whole_span(
        #[case] reference: String,
        #[case] ref_allele: &str,
        #[case] alt_allele: &str,
        #[case] deleted: usize,
        #[case] mismatch: usize,
    ) {
        let record = format!("chr1\t81\t.\t{ref_allele}\t{alt_allele}\t50\tPASS\t.\tGT\t0/1");
        let with_deletion = |edit: Option<usize>| -> String {
            let mut bases = reference.as_bytes()[50..120].to_vec();
            if let Some(at) = edit {
                bases[at - 50] = b'T';
            }
            bases.remove(deleted - 50);
            String::from_utf8(bases).unwrap()
        };
        let (called, other) = (with_deletion(None), with_deletion(Some(mismatch)));
        let cigar = format!("{}M1D{}M", deleted - 50, 120 - deleted - 1);
        let (sums, counts) = sums_on(
            &reference,
            &record,
            &[("called", 50, &cigar, &called, 30), ("other", 50, &cigar, &other, 40)],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (2, 0, 900 + 1600));
        assert_eq!(counts, [[0; 3], [0, 0, 2], [0; 3]]);
    }

    /// A complex allele with a length change is matched by its bases too: in `CA>C,GTT` called
    /// `1/2`, a read of `GTT` is in the ALT sum, and a read inserting a `C` in the A10 tract is
    /// one edit from REF, two from `C` and more from `GTT`, so its nearest allele is REF.
    #[test]
    fn a_complex_allele_is_matched_by_its_bases() {
        let record = "chr1\t80\t.\tCA\tC,GTT\t50\tPASS\t.\tGT\t1/2";
        let gtt = format!("{}GTT{}", edited(50, 79, &[]), edited(81, 120, &[]));
        let (sums, counts) = sums_at(
            record,
            &[("gtt", 50, "31M1I39M", &gtt, 30), ("c", 50, "31M1I39M", &inserted(81, "C"), 40)],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (2, 1600, 900));
        assert_eq!(counts, [[0; 3], [0, 0, 2], [0; 3]]);
    }

    /// A read's indels in the flanks are edits too: in `CA>C` called `0/1` at the A10 tract, a
    /// read deleting an A of the tract, inserting a G in the left flank and deleting a base of the
    /// right flank (its length changes cancel out) matches no allele, but is two edits from the A
    /// deletion and three from REF, so its nearest allele is the deletion. With another base
    /// deleted from the right flank, it is three edits from the deletion too, and in neither sum.
    #[test]
    fn indels_in_the_flanks_are_edits() {
        let record = "chr1\t80\t.\tCA\tC\t50\tPASS\t.\tGT\t0/1";
        let r = reference();
        let bases = format!("{}G{}{}{}", &r[50..77], &r[77..80], &r[81..92], &r[93..120]);
        let three = format!("{}G{}{}{}", &r[50..77], &r[77..80], &r[81..92], &r[94..120]);
        let (sums, counts) = sums_at(
            record,
            &[
                ("two", 50, "27M1I3M1D11M1D27M", &bases, 30),
                ("three", 50, "27M1I3M1D11M2D26M", &three, 40),
            ],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (2, 0, 900));
        assert_eq!(counts, [[0; 3], [0, 0, 1], [0, 0, 1]]);
    }

    /// The span's left edge is the read's base just before it: where the record's REF starts
    /// inside the tract (`AA>A` and `A>AA` at 0-based 84 of the A10 tract [80, 90)), a read
    /// deleting the tract's first base, or inserting before it, has the called bases.
    #[test]
    fn an_indel_at_the_left_edge_of_the_span_is_read() {
        let r = reference();
        let deleted = format!("{}{}", &r[50..80], &r[81..120]);
        let (sums, _) = sums_at(
            "chr1\t85\t.\tAA\tA\t50\tPASS\t.\tGT\t0/1",
            &[("left", 50, "30M1D39M", &deleted, 30), ("right", 50, "39M1D30M", &deleted, 40)],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (2, 0, 900 + 1600));
        let (a, g) = (inserted(80, "A"), inserted(85, "G"));
        let (sums, counts) = sums_at(
            "chr1\t85\t.\tA\tAA\t50\tPASS\t.\tGT\t0/1",
            &[
                ("left", 50, "30M1I40M", &a, 30),
                ("right", 50, "40M1I30M", &a, 40),
                ("middle", 50, "35M1I35M", &a, 50),
                ("g", 50, "35M1I35M", &g, 60),
            ],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (4, 0, 900 + 1600 + 2500));
        assert_eq!(counts, [[0; 3], [0, 0, 4], [0; 3]]);
    }

    /// An insertion is read at either end of the tract: in `C>CA` at the A10 tract, before its
    /// first base and after its last.
    #[test]
    fn an_insertion_at_either_end_of_the_tract_is_read() {
        let a = inserted(80, "A");
        let (sums, counts) = sums_at(
            "chr1\t80\t.\tC\tCA\t50\tPASS\t.\tGT\t0/1",
            &[("left", 50, "30M1I40M", &a, 30), ("right", 50, "40M1I30M", &a, 40)],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (2, 0, 900 + 1600));
        assert_eq!(counts, [[0; 3], [0, 0, 2], [0; 3]]);
    }

    /// A read without bases (SEQ `*`) is counted by its length in the pileup, and is in neither
    /// sum, whether of the reference's length or the called allele's; at a SNP it has no allele.
    /// Under `alleles=haplotype`, the pileup counts it among the reads but at no allele.
    #[test]
    fn a_read_without_bases_is_in_neither_sum() {
        let record = "chr1\t80\t.\tCA\tC\t50\tPASS\t.\tGT\t0/1";
        let without_bases =
            [("ref_length", 50, "70M", "*", 30), ("deletion", 50, "30M1D39M", "*", 30)];
        let (sums, counts) = sums_at(record, &without_bases);
        assert_eq!((sums.n_reads, sums.sum_sq, sums.ref_sum_sq, sums.alt_sum_sq), (2, 1800, 0, 0));
        assert!(sums.alleles_read);
        assert_eq!(counts, [[0, 0, 1], [0, 0, 1], [0; 3]]);
        let reads = test_reads(&without_bases);
        assert_eq!(counts_with(&reference(), record, &reads, &haplotype()), (2, [[0; 3]; 3]));
        let snp = "chr1\t123\t.\tG\tT\t50\tPASS\t.\tGT\t0/1";
        let (sums, counts) = sums_at(snp, &[("snp", 90, "70M", "*", 30)]);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (1, 0, 0));
        assert_eq!(counts, [[0; 3]; 3]);
    }

    /// A read's indel between the window and an anchor changes its bases: in `CA>C` called `0/1`
    /// on A5 T A4 (the A5 tract's anchors reach into the A4), a read deleting the T is one edit
    /// from REF and from the A deletion, so in neither sum, and a read deleting an A of the A4 is
    /// one edit from REF and two from the A deletion, so its nearest allele is REF.
    #[test]
    fn an_indel_between_the_window_and_an_anchor_is_another_allele() {
        let reference = format!("{}AAAAATAAAA{}", "CGTC".repeat(20), "GCTG".repeat(20));
        let record = "chr1\t80\t.\tCA\tC\t50\tPASS\t.\tGT\t0/1";
        let deleted = |at: usize| format!("{}{}", &reference[50..at], &reference[at + 1..120]);
        let (a, t, a4) = (deleted(80), deleted(85), deleted(87));
        let (sums, counts) = sums_on(
            &reference,
            record,
            &[
                ("a", 50, "30M1D39M", &a, 30),
                ("t", 50, "35M1D34M", &t, 40),
                ("a4", 50, "37M1D32M", &a4, 50),
            ],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (3, 2500, 900));
        // The pileup counts each of them by its length.
        assert_eq!(counts, [[0; 3], [0, 0, 3], [0; 3]]);
    }

    /// A deletion of the called length elsewhere in an impure repeat is another allele: in
    /// `CAAAAATAAAA>CAAAATAAAA` (an A deleted from the A5 run of A5 T A4) called `0/1`, a read
    /// with the T deleted is in neither sum.
    #[test]
    fn a_deletion_of_other_bases_in_an_impure_repeat_is_in_neither_sum() {
        let reference = format!("{}AAAAATAAAA{}", "CGTC".repeat(20), "GCTG".repeat(20));
        let record = "chr1\t80\t.\tCAAAAATAAAA\tCAAAATAAAA\t50\tPASS\t.\tGT\t0/1";
        let deleted = |at: usize| format!("{}{}", &reference[50..at], &reference[at + 1..120]);
        let (a, t) = (deleted(80), deleted(85));
        let (sums, counts) = sums_on(
            &reference,
            record,
            &[("a", 50, "30M1D39M", &a, 30), ("t", 50, "35M1D34M", &t, 40)],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (2, 0, 900));
        assert_eq!(counts, [[0; 3], [0, 0, 2], [0; 3]]);
    }

    /// A deletion read has the called allele's bases wherever the deletion is in a perfect
    /// repeat tract: in `CA>C` at the A10 tract, at either end of it.
    #[test]
    fn a_called_deletion_is_matched_at_either_end_of_its_tract() {
        let record = "chr1\t80\t.\tCA\tC\t50\tPASS\t.\tGT\t0/1";
        let deleted = |at: usize| format!("{}{}", edited(50, at, &[]), edited(at + 1, 120, &[]));
        let (left, right) = (deleted(80), deleted(89));
        let (sums, counts) = sums_at(
            record,
            &[("left", 50, "30M1D39M", &left, 30), ("right", 50, "39M1D30M", &right, 40)],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (2, 0, 900 + 1600));
        assert_eq!(counts, [[0; 3], [0, 0, 2], [0; 3]]);
    }

    /// A reference skip (`N`) is not a deletion in the sums: in `CA>C` at the A10 tract, a read
    /// skipping an A has the called length change and bases, but is in neither sum, while the
    /// pileup counts it by its length.
    #[test]
    fn a_reference_skip_is_in_neither_sum() {
        let record = "chr1\t80\t.\tCA\tC\t50\tPASS\t.\tGT\t0/1";
        let deleted = format!("{}{}", edited(50, 80, &[]), edited(81, 120, &[]));
        let (sums, counts) = sums_at(
            record,
            &[("skip", 50, "30M1N39M", &deleted, 30), ("deletion", 50, "30M1D39M", &deleted, 40)],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (2, 0, 1600));
        assert_eq!(counts, [[0; 3], [0, 0, 2], [0; 3]]);
    }

    #[rstest::rstest]
    #[case::snp("chr1\t71\t.\tT\tG\t50\tPASS\t.\tGT\t0/1", "70M", 0, OTHER)]
    #[case::indel_reference("chr1\t80\t.\tCA\tC\t50\tPASS\t.\tGT\t0/1", "70M", 0, REF)]
    #[case::deletion("chr1\t80\t.\tCA\tC\t50\tPASS\t.\tGT\t0/1", "30M1D39M", 900, ALT)]
    fn reference_equal_bases_are_resolved_for_annotations(
        #[case] record: &str,
        #[case] cigar: &str,
        #[case] alt_sum: u64,
        #[case] encoded_counted: usize,
    ) {
        let literal = if alt_sum == 0 {
            edited(50, 120, &[])
        } else {
            format!("{}{}", edited(50, 80, &[]), edited(81, 120, &[]))
        };
        for (encoded, bases) in
            [literal.as_str(), &"=".repeat(literal.len())].into_iter().enumerate()
        {
            let dir = TempDir::new().unwrap();
            let fixture = fixture(
                dir.path(),
                &[record],
                &[TestRead { bases: Some(bases), ..read("read", 50, cigar, 30) }],
            );
            let annotations = ReadAnnotationOptions::default();
            let sites = shared_sites(&fixture.inputs(), &["chr1"], &annotations).unwrap();
            let sums = sites[0].mapq.unwrap();
            assert_eq!(
                (sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq),
                (1, 900 - alt_sum, alt_sum)
            );
            let counted = if encoded == 1 {
                encoded_counted
            } else if alt_sum > 0 {
                ALT
            } else {
                REF
            };
            let mut counts = [[0; 3]; 3];
            counts[counted][2] = 1;
            assert_eq!(sites[0].row.counts, counts);
            let pileup = measure_pileup(
                &fixture.inputs(),
                &["chr1"],
                &PileupOptions::sharing_reads_with(&annotations),
            )
            .unwrap();
            assert_eq!(sites[0].row, pileup[0]);
        }
    }

    #[test]
    fn reference_equal_is_not_an_inserted_base_wildcard() {
        let record = "chr1\t80\t.\tC\tCT\t50\tPASS\t.\tGT\t0/1";
        let (sums, _) = sums_at(record, &[("read", 50, "30M1I40M", &"=".repeat(71), 30)]);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (1, 0, 0));
    }

    #[rstest::rstest]
    #[case::insertion_right(false, "GA", 1, 5, 2500)]
    #[case::insertion_left(false, "GCC", -2, 5, 2500)]
    #[case::deletion_right(true, "GA", 1, 5, 2500)]
    #[case::deletion_left(true, "GCC", -2, 5, 2500)]
    #[case::narrow_flank(false, "GA", 1, 1, 2500)]
    #[case::two_flank(false, "GA", 1, 2, 2500)]
    #[case::left_narrow_flank(false, "GCC", -2, 1, 2500)]
    #[case::left_two_flank(false, "GCC", -2, 2, 2500)]
    fn rotated_indel_placements_have_the_same_annotation(
        #[case] deletion: bool,
        #[case] motif: &str,
        #[case] shift: i64,
        #[case] flank: u64,
        #[case] alt_sum: u64,
    ) {
        let dir = TempDir::new().unwrap();
        let mut reference = reference();
        if deletion {
            reference.replace_range(61..61 + motif.len(), motif);
            if shift > 0 {
                reference.replace_range(61 + motif.len()..62 + motif.len(), &motif[..1]);
            }
        }
        let (ref_allele, alt) = if deletion {
            (format!("C{motif}"), "C".to_string())
        } else {
            ("C".to_string(), format!("C{motif}"))
        };
        let record = format!("chr1\t61\t.\t{ref_allele}\t{alt}\t50\tPASS\t.\tGT\t0/1");
        let bases = if deletion {
            format!("{}{}", &reference[50..61], &reference[61 + motif.len()..120])
        } else {
            format!("{}{motif}{}", &reference[50..61], &reference[61..120])
        };
        let deleted = if deletion { motif.len() as i64 } else { 0 };
        let cigar = |shift| {
            format!(
                "{}M{}{}{}M",
                11 + shift,
                motif.len(),
                if deletion { 'D' } else { 'I' },
                59 - shift - deleted
            )
        };
        let (original, shifted) = (cigar(0), cigar(shift));
        let fixture = fixture_on(
            dir.path(),
            &reference,
            &[&record],
            &[
                TestRead { bases: Some(&bases), ..read("original", 50, &original, 30) },
                TestRead { bases: Some(&bases), ..read("shifted", 50, &shifted, 40) },
            ],
        );
        let options: ReadAnnotationOptions = format!("flank{flank}").parse().unwrap();
        let sites = shared_sites(&fixture.inputs(), &["chr1"], &options).unwrap();
        assert_eq!(sites.len(), 1);
        let sums = sites[0].mapq.unwrap();
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (2, 0, alt_sum));
        assert!(sums.alleles_read);
        if flank > 1 {
            assert_eq!(sites[0].row.counts, [[0; 3], [0, 0, 2], [0; 3]]);
        }
        let pileup = measure_pileup(
            &fixture.inputs(),
            &["chr1"],
            &PileupOptions::sharing_reads_with(&options),
        )
        .unwrap();
        assert_eq!(pileup.len(), 1);
        assert_eq!(sites[0].row, pileup[0]);
    }

    /// An uncalled alternate does not hide a called one whose haplotype differs: in `C>CT,CGA`
    /// called `0/1` with a flank of 1, a read inserting `T` is `CT`.
    #[test]
    fn an_uncalled_alternate_does_not_hide_the_called_one() {
        let dir = TempDir::new().unwrap();
        let bases = inserted(61, "T");
        let fixture = fixture(
            dir.path(),
            &["chr1\t61\t.\tC\tCT,CGA\t50\tPASS\t.\tGT\t0/1"],
            &[TestRead { bases: Some(&bases), ..read("called", 50, "11M1I59M", 40) }],
        );
        let options: ReadAnnotationOptions = "flank1".parse().unwrap();
        let sites = shared_sites(&fixture.inputs(), &["chr1"], &options).unwrap();
        let sums = sites[0].mapq.unwrap();
        assert_eq!(
            (sums.n_reads, sums.sum_sq, sums.ref_sum_sq, sums.alt_sum_sq),
            (1, 1600, 0, 1600)
        );
        assert!(sums.alleles_read);
        let pileup = measure_pileup(
            &fixture.inputs(),
            &["chr1"],
            &PileupOptions::sharing_reads_with(&options),
        )
        .unwrap();
        assert_eq!(sites[0].row, pileup[0]);
    }

    #[rstest::rstest]
    #[case::partial_right(71, 70, "6N20M", 0)]
    #[case::partial_right_aligned(71, 70, "1M5N20M", 1)]
    #[case::partial_left(71, 44, "20M6N", 0)]
    #[case::partial_left_aligned(71, 44, "20M5N1M", 1)]
    #[case::split_right(71, 70, "3N3N20M", 0)]
    #[case::split_right_insertion(71, 70, "3N1I3N20M", 0)]
    #[case::split_left(71, 44, "20M3N3N", 0)]
    #[case::split_left_insertion(71, 44, "20M3N1I3N", 0)]
    #[case::split_with_deletion(71, 70, "3N1D2N20M", 1)]
    #[case::left_skipped(1, 0, "6N20M", 0)]
    #[case::left_aligned(1, 0, "1M5N20M", 1)]
    #[case::right_skipped(170, 144, "20M6N", 0)]
    #[case::right_aligned(170, 144, "20M5N1M", 1)]
    fn annotation_windows_are_clipped_to_the_contig(
        #[case] pos: u64,
        #[case] start: i64,
        #[case] cigar: &str,
        #[case] expected: u64,
    ) {
        let dir = TempDir::new().unwrap();
        let base = reference().as_bytes()[(pos - 1) as usize] as char;
        let record = format!("chr1\t{pos}\t.\t{base}\tA\t50\tPASS\t.\tGT\t0/1");
        let fixture = fixture(dir.path(), &[&record], &[read("read", start, cigar, 60)]);
        let options = ReadAnnotationOptions::default();
        let sites = shared_sites(&fixture.inputs(), &["chr1"], &options).unwrap();
        assert_eq!(sites.len(), 1);
        let sums = sites[0].mapq.unwrap();
        assert_eq!((sums.n_reads, sums.sum_sq), (expected, 3600 * expected));
        let pileup = measure_pileup(
            &fixture.inputs(),
            &["chr1"],
            &PileupOptions::sharing_reads_with(&options),
        )
        .unwrap();
        assert_eq!(pileup.len(), 1);
        assert_eq!(sites[0].row, pileup[0]);
    }

    #[test]
    fn reference_equal_cache_preserves_multiple_reads_and_sites() {
        let dir = TempDir::new().unwrap();
        let positions = [70, 79, 100];
        let reference = reference();
        let edits: Vec<(usize, u8)> = positions
            .iter()
            .map(|&at| (at, if reference.as_bytes()[at] == b'A' { b'G' } else { b'A' }))
            .collect();
        let records: Vec<String> = edits
            .iter()
            .map(|&(at, alt)| {
                format!(
                    "chr1\t{}\t.\t{}\t{}\t50\tPASS\t.\tGT\t0/1",
                    at + 1,
                    reference.as_bytes()[at] as char,
                    alt as char
                )
            })
            .collect();
        let (equal, alt, literal) = ("=".repeat(70), edited(50, 120, &edits), edited(60, 120, &[]));
        let fixture = fixture(
            dir.path(),
            &records.iter().map(String::as_str).collect::<Vec<_>>(),
            &[
                TestRead { bases: Some(&equal), ..read("cache_equal1", 50, "70M", 30) },
                TestRead { bases: Some(&alt), ..read("cache_alt", 50, "70M", 40) },
                TestRead { bases: Some(&equal[..60]), ..read("cache_equal2", 60, "60M", 50) },
                TestRead { bases: Some(&literal), ..read("cache_literal", 60, "60M", 60) },
            ],
        );
        let options = ReadAnnotationOptions::default();
        let sites = shared_sites(&fixture.inputs(), &["chr1"], &options).unwrap();
        let pileup = measure_pileup(
            &fixture.inputs(),
            &["chr1"],
            &PileupOptions::sharing_reads_with(&options),
        )
        .unwrap();
        assert_eq!(sites.len(), 3);
        assert_eq!(pileup.len(), sites.len());
        for (site, row) in sites.iter().zip(pileup) {
            let sums = site.mapq.unwrap();
            assert_eq!(
                (sums.n_reads, sums.sum_sq, sums.ref_sum_sq, sums.alt_sum_sq),
                (4, 8600, 7000, 1600)
            );
            assert_eq!(site.row.counts, [[0, 0, 1], [0, 0, 1], [0, 0, 2]]);
            assert_eq!(site.row, row);
        }
    }

    #[test]
    fn a_read_without_a_cigar_does_not_contribute_annotations() {
        let dir = TempDir::new().unwrap();
        let fixture = fixture(
            dir.path(),
            &["chr1\t71\t.\tT\tG\t50\tPASS\t.\tGT\t0/1"],
            &[read("aligned", 50, "70M", 30), read("no_cigar", 70, "", 60)],
        );
        let options = ReadAnnotationOptions::default();
        let sites = shared_sites(&fixture.inputs(), &["chr1"], &options).unwrap();
        let sums = sites[0].mapq.unwrap();
        assert_eq!((sums.n_reads, sums.sum_sq), (1, 900));
        let pileup = measure_pileup(
            &fixture.inputs(),
            &["chr1"],
            &PileupOptions::sharing_reads_with(&options),
        )
        .unwrap();
        assert_eq!(sites[0].row, pileup[0]);
    }

    #[rstest::rstest]
    #[case::skip_all("20M100N20M", 0)]
    #[case::split_skip("20M50N50N20M", 0)]
    #[case::split_skip_with_insertion("20M50N1I50N20M", 0)]
    #[case::split_skip_with_deletion("20M50N1D49N20M", 1)]
    #[case::exact_window("65M11N64M", 0)]
    #[case::left_flank("66M54N20M", 1)]
    #[case::right_flank("20M55N65M", 1)]
    #[case::deletion("20M100D20M", 1)]
    fn only_skipping_the_entire_annotation_window_excludes_depth(
        #[case] cigar: &str,
        #[case] expected: u64,
    ) {
        let dir = TempDir::new().unwrap();
        let fixture = fixture(
            dir.path(),
            &["chr1\t71\t.\tC\tG\t50\tPASS\t.\tGT\t0/1"],
            &[read("read", 0, cigar, 60)],
        );
        let options = ReadAnnotationOptions::default();
        let sites = shared_sites(&fixture.inputs(), &["chr1"], &options).unwrap();
        let sums = sites[0].mapq.unwrap();
        assert_eq!((sums.n_reads, sums.sum_sq), (expected, 3600 * expected));
        let pileup = measure_pileup(
            &fixture.inputs(),
            &["chr1"],
            &PileupOptions::sharing_reads_with(&options),
        )
        .unwrap();
        assert_eq!(sites[0].row, pileup[0]);
    }

    /// An indel record without a pure insertion or deletion allele has no pileup row, but its
    /// alleles are read by their haplotypes: in `CA>GTT,GA` called `0/2`, a `GTT` read has the `G`
    /// of `GA`, but is `GTT`, uncalled, and in neither sum.
    #[test]
    fn a_record_without_a_pure_indel_allele_has_allele_sums() {
        let record = "chr1\t80\t.\tCA\tGTT,GA\t50\tPASS\t.\tGT\t0/2";
        let (same, ga) = (edited(50, 120, &[]), edited(50, 120, &[(79, b'G')]));
        let gtt = format!("{}GTT{}", edited(50, 79, &[]), edited(81, 120, &[]));
        let (sums, counts) = sums_at(
            record,
            &[
                ("ref", 50, "70M", &same, 20),
                ("ga", 50, "70M", &ga, 30),
                ("gtt", 50, "31M1I39M", &gtt, 40),
            ],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (3, 400, 900));
        assert!(sums.alleles_read);
        assert_eq!(counts, [[0; 3]; 3]);
        // Under `alleles=haplotype`, the pileup counts it: `GA` and `GTT` are both ALT.
        let reads = test_reads(&[
            ("ref", 50, "70M", &same, 20),
            ("ga", 50, "70M", &ga, 30),
            ("gtt", 50, "31M1I39M", &gtt, 40),
        ]);
        assert_eq!(counts_with(&reference(), record, &reads, &haplotype()), (3, high([1, 2, 0])));
    }

    /// The window takes in every ALT's run: in `CAAAAGT>CAAAGT,CAAAA` (an A deleted from an A4
    /// run, and a GT from the GT6 run after it) called `0/2`, a read with the last GT deleted
    /// has the called allele, as does a read with a TG deleted inside the run (the same bases),
    /// and a read with an A deleted (the uncalled ALT) is in neither sum.
    #[test]
    fn a_called_indel_is_read_across_its_whole_run() {
        let reference = format!("{}AAAA{}{}", "CGTC".repeat(20), "GT".repeat(6), "CATG".repeat(20));
        let record = "chr1\t80\t.\tCAAAAGT\tCAAAGT,CAAAA\t50\tPASS\t.\tGT\t0/2";
        let bases = |ranges: &[(usize, usize)]| -> String {
            ranges.iter().map(|&(start, end)| &reference[start..end]).collect()
        };
        let (same, gt, a) =
            (bases(&[(40, 140)]), bases(&[(40, 94), (96, 140)]), bases(&[(40, 80), (81, 140)]));
        let tg = bases(&[(40, 85), (87, 140)]);
        assert_eq!(tg, gt);
        let (sums, _) = sums_on(
            &reference,
            record,
            &[
                ("ref", 40, "100M", &same, 20),
                ("gt", 40, "54M2D44M", &gt, 30),
                ("a", 40, "40M1D59M", &a, 40),
                ("tg", 40, "45M2D53M", &tg, 50),
            ],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (4, 400, 900 + 2500));
        assert!(sums.alleles_read);
    }

    /// A read that has a called allele's bases, and also an uncalled allele's of the same length
    /// change, is in neither sum: in `A>AT,AG` called `0/1`, a read inserting a low-quality base
    /// or an `N` could be either. A read inserting `G` is `AG`, uncalled.
    #[test]
    fn a_read_matching_an_uncalled_allele_too_is_in_neither_sum() {
        let record = "chr1\t81\t.\tA\tAT,AG\t50\tPASS\t.\tGT\t0/1";
        let (t, g, n) = (inserted(81, "T"), inserted(81, "G"), inserted(81, "N"));
        // Only the inserted base (query position 31) is below the base quality.
        let mut quals = vec![30; t.len()];
        quals[31] = 5;
        let reads = [
            TestRead { bases: Some(&t), ..read("t", 50, "31M1I39M", 20) },
            TestRead { bases: Some(&g), quals: Some(&quals), ..read("low_g", 50, "31M1I39M", 30) },
            TestRead { bases: Some(&n), ..read("n", 50, "31M1I39M", 40) },
            TestRead { bases: Some(&g), ..read("g", 50, "31M1I39M", 50) },
        ];
        let (sums, counts) = sums_with(&reference(), record, &reads);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (4, 0, 400));
        assert_eq!(sums.sum_sq, 400 + 900 + 1600 + 2500);
        assert_eq!(counts, [[0; 3], [0, 0, 4], [0; 3]]);
    }

    /// A read of the reference's length is in the REF sum by its bases between the anchors,
    /// whatever its CIGAR: in `CA>C` at the A10 tract, a read deleting the first A and inserting
    /// an A further along has the reference's bases, and is REF. One deleting the first A and
    /// inserting a T is one edit from REF and from `C`, as is one with a high-quality `G` in the
    /// tract, and both are in neither sum. A low-quality base matches any. The pileup counts all
    /// of them as the reference.
    #[test]
    fn a_read_of_the_reference_length_is_matched_by_its_bases() {
        let record = "chr1\t80\t.\tCA\tC\t50\tPASS\t.\tGT\t0/1";
        let r = reference();
        let same = edited(50, 120, &[]);
        let indels = |base: &str| format!("{}{}{base}{}", &r[50..80], &r[81..84], &r[84..120]);
        let (with_t, with_a) = (indels("T"), indels("A"));
        let mismatched = edited(50, 120, &[(85, b'G')]);
        let mut quals = vec![30; mismatched.len()];
        quals[85 - 50] = 5;
        let high = edited(50, 120, &[(85, b'G')]);
        let reads = [
            TestRead { bases: Some(&same), ..read("ref", 50, "70M", 20) },
            TestRead { bases: Some(&with_t), ..read("t", 50, "30M1D3M1I36M", 30) },
            TestRead { bases: Some(&with_a), ..read("a", 50, "30M1D3M1I36M", 40) },
            TestRead {
                bases: Some(&mismatched),
                quals: Some(&quals),
                ..read("low_quality", 50, "70M", 50)
            },
            TestRead { bases: Some(&high), ..read("high_quality", 50, "70M", 60) },
        ];
        let (sums, counts) = sums_with(&reference(), record, &reads);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (5, 400 + 1600 + 2500, 0));
        assert_eq!(counts, [[0, 0, 5], [0; 3], [0; 3]]);
        // With a same-length alternate (`CA>C,GA` called `1/2`), the reference's and the
        // alternate's reads are theirs whatever their CIGAR (here, a deletion and an insertion
        // that leave the bases as they are).
        let record = "chr1\t80\t.\tCA\tC,GA\t50\tPASS\t.\tGT\t1/2";
        let ga = edited(50, 120, &[(79, b'G')]);
        let pair = "32M1D1M1I36M";
        let reads = [
            TestRead { bases: Some(&same), ..read("ref", 50, "70M", 20) },
            TestRead { bases: Some(&same), ..read("ref_pair", 50, pair, 30) },
            TestRead { bases: Some(&ga), ..read("ga", 50, "70M", 40) },
            TestRead { bases: Some(&ga), ..read("ga_pair", 50, pair, 50) },
        ];
        let (sums, counts) = sums_with(&reference(), record, &reads);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (4, 400 + 900, 1600 + 2500));
        assert_eq!(counts, [[0, 0, 2], [0, 0, 2], [0; 3]]);
    }

    /// A read of a same-length alternate's substituted bases is matched across the window: in
    /// `CA>C,GA` called `1/2`, a read with the `G` of `GA` and a low-quality `G` in the A10 tract
    /// matches `GA` (a low-quality base matches any). One with a high-quality `G` there matches no
    /// allele, but is one edit from `GA` and two from the others, so its nearest allele is `GA`.
    #[test]
    fn a_same_length_alternate_is_matched_by_its_bases_across_the_tract() {
        let record = "chr1\t80\t.\tCA\tC,GA\t50\tPASS\t.\tGT\t1/2";
        let ga = edited(50, 120, &[(79, b'G')]);
        let with_g = edited(50, 120, &[(79, b'G'), (85, b'G')]);
        let mut quals = vec![30; with_g.len()];
        quals[85 - 50] = 5;
        let reads = [
            TestRead { bases: Some(&ga), ..read("ga", 50, "70M", 20) },
            TestRead { bases: Some(&with_g), ..read("high_g", 50, "70M", 30) },
            TestRead { bases: Some(&with_g), quals: Some(&quals), ..read("low_g", 50, "70M", 40) },
        ];
        let (sums, counts) = sums_with(&reference(), record, &reads);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (3, 0, 400 + 900 + 1600));
        assert_eq!(counts, [[0; 3], [0, 0, 3], [0; 3]]);
    }

    /// The bases of an indel record's alleles are compared across every alternate's tract
    /// within the anchors, not only the REF and the called alleles' tract: in
    /// `CAAAAGT>CAAAGT,CAAAA` called `1/2` with a flank of 13, the anchors of the A deletion take
    /// in the GT6 run, and a read deleting its last GT has `CAAAA`'s bases, as does one deleting
    /// its first.
    #[test]
    fn indel_bases_are_compared_across_every_alternates_tract() {
        let reference = two_tracts();
        let record = "chr1\t80\t.\tCAAAAGT\tCAAAGT,CAAAA\t50\tPASS\t.\tGT\t1/2";
        let bases = |ranges: &[(usize, usize)]| -> String {
            ranges.iter().map(|&(start, end)| &reference[start..end]).collect()
        };
        let (same, last_gt, first_gt, a) = (
            bases(&[(40, 140)]),
            bases(&[(40, 94), (96, 140)]),
            bases(&[(40, 84), (86, 140)]),
            bases(&[(40, 80), (81, 140)]),
        );
        let reads: Vec<TestRead<'_>> = [
            ("ref", "100M", same.as_str(), 20),
            ("last_gt", "54M2D44M", last_gt.as_str(), 30),
            ("first_gt", "44M2D54M", first_gt.as_str(), 40),
            ("a", "40M1D59M", a.as_str(), 50),
        ]
        .into_iter()
        .map(|(name, cigar, bases, mapq)| TestRead {
            bases: Some(bases),
            ..read(name, 40, cigar, mapq)
        })
        .collect();
        let dir = TempDir::new().unwrap();
        let fixture = fixture_on(dir.path(), &reference, &[record], &reads);
        let annotations: ReadAnnotationOptions = "flank13".parse().unwrap();
        let sites = measure_annotations(&fixture.inputs(), &["chr1"], &annotations).unwrap();
        let [site] = sites.as_slice() else { panic!("{sites:?}") };
        let sums = site.mapq.unwrap();
        assert!(sums.alleles_read);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (4, 400, 900 + 1600 + 2500));
    }

    /// An insertion outside the anchors changes no allele: with a flank of 1, in `CA>C` at the
    /// A10 tract, a read inserting a G before the padding base (the first anchor) is the
    /// reference, in the pileup and in the sums.
    #[test]
    fn an_insertion_outside_the_anchors_is_not_an_indel_of_the_tract() {
        let r = reference();
        let bases = format!("{}G{}", &r[50..79], &r[79..119]);
        let reads = [TestRead { bases: Some(&bases), ..read("ins", 50, "29M1I40M", 30) }];
        let dir = TempDir::new().unwrap();
        let record = "chr1\t80\t.\tCA\tC\t50\tPASS\t.\tGT\t0/1";
        let fixture = fixture_on(dir.path(), &r, &[record], &reads);
        let annotations: ReadAnnotationOptions = "flank1".parse().unwrap();
        let sites = shared_sites(&fixture.inputs(), &["chr1"], &annotations).unwrap();
        let [site] = sites.as_slice() else { panic!("{sites:?}") };
        let sums = site.mapq.unwrap();
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (1, 900, 0));
        assert_eq!(site.row.counts, [[0, 0, 1], [0; 3], [0; 3]]);
    }

    /// A read of a complex allele, or of that allele with its first base changed to `C`, has the
    /// same sums wherever its CIGAR places the length change. The changed read is one edit from
    /// the complex allele and from another allele (in neither sum), or one edit from the complex
    /// allele alone (its nearest allele).
    #[rstest::rstest]
    #[case::insertion("CA", "C,GAT", "GAT", "31M1I39M", "32M1I38M", (true, 900), ("CATTT", 5))]
    #[case::changed_insertion("CA", "C,GAT", "GAT", "31M1I39M", "32M1I38M", (false, 0), ("CATTT", 5))]
    #[case::deletion("CATT", "CAT,GA", "GA", "31M2D37M", "32M2D36M", (true, 900), ("CATTT", 5))]
    #[case::changed_deletion("CATT", "CAT,GA", "GA", "31M2D37M", "32M2D36M", (false, 0), ("CATTT", 5))]
    #[case::left_insertion("CA", "C,AGTGA", "AGTGA", "29M3I41M", "27M3I43M", (true, 900), ("CATTT", 5))]
    #[case::changed_left_insertion("CA", "C,AGTGA", "AGTGA", "29M3I41M", "27M3I43M", (false, 900), ("CATTT", 5))]
    #[case::left_deletion("AGTCA", "AGTC,GA", "GA", "29M3D38M", "27M3D40M", (true, 900), ("AGTCA", 13))]
    #[case::changed_left_deletion("AGTCA", "AGTC,GA", "GA", "29M3D38M", "27M3D40M", (false, 900), ("AGTCA", 13))]
    fn complex_indel_placements_have_identical_annotation_sums(
        #[case] ref_allele: &str,
        #[case] alts: &str,
        #[case] complex: &str,
        #[case] original: &str,
        #[case] shifted: &str,
        #[case] (correct, alt_sum): (bool, u64),
        #[case] context: (&str, u64),
    ) {
        let mut reference = reference();
        reference.replace_range(79..84, context.0);
        let allele = if correct { complex.to_string() } else { format!("C{}", &complex[1..]) };
        let bases =
            format!("{}{}{}", &reference[50..79], allele, &reference[79 + ref_allele.len()..120]);
        let record = format!("chr1\t80\t.\t{ref_allele}\t{alts}\t50\tPASS\t.\tGT\t1/2");
        for cigar in [original, shifted] {
            let dir = TempDir::new().unwrap();
            let fixture = fixture_on(
                dir.path(),
                &reference,
                &[&record],
                &[TestRead { bases: Some(&bases), ..read("read", 50, cigar, 30) }],
            );
            let options: ReadAnnotationOptions = format!("flank{}", context.1).parse().unwrap();
            let sites = shared_sites(&fixture.inputs(), &["chr1"], &options).unwrap();
            assert_eq!(sites.len(), 1);
            let sums = sites[0].mapq.unwrap();
            assert_eq!(
                (sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq),
                (1, 0, alt_sum),
                "{cigar}"
            );
            let rows = measure_pileup(
                &fixture.inputs(),
                &["chr1"],
                &PileupOptions::sharing_reads_with(&options),
            )
            .unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(sites[0].row, rows[0]);
        }
    }

    /// The sums of `CAAAAGT>CAAAGT,CAAAA` do not depend on the ALTs' order. With a flank of 13,
    /// the read deleting an A is aligned at neither of the window's anchors, and is in neither sum.
    #[rstest::rstest]
    #[case::all(5, "1/2", "1/2", 2500)]
    #[case::only_a(5, "0/1", "0/2", 900)]
    #[case::only_gt(5, "0/2", "0/1", 1600)]
    #[case::narrow_flank(1, "1/2", "1/2", 2500)]
    #[case::wide_flank(13, "1/2", "1/2", 1600)]
    fn annotation_sums_do_not_depend_on_alt_order(
        #[case] flank: u64,
        #[case] gt: &str,
        #[case] swapped_gt: &str,
        #[case] alt_sum: u64,
    ) {
        let reference = two_tracts();
        // With a flank of 13 the A deletion read spans 67..97, inside both anchors (66 and 108).
        let start = if flank == 13 { 67 } else { 50 };
        let end = if flank == 13 { 97 } else { 120 };
        let a = format!("{}{}", &reference[start..80], &reference[81..end]);
        let a_cigar = format!("{}M1D{}M", 80 - start, end - 81);
        let gt_bases = format!("{}{}", &reference[50..94], &reference[96..120]);
        let options: ReadAnnotationOptions = format!("flank{flank}").parse().unwrap();
        let mut measured = Vec::new();
        for (alts, called) in [("CAAAGT,CAAAA", gt), ("CAAAA,CAAAGT", swapped_gt)] {
            let dir = TempDir::new().unwrap();
            let record = format!("chr1\t80\t.\tCAAAAGT\t{alts}\t50\tPASS\t.\tGT\t{called}");
            let fixture = fixture_on(
                dir.path(),
                &reference,
                &[&record],
                &[
                    TestRead { bases: Some(&a), ..read("a", start as i64, &a_cigar, 30) },
                    TestRead { bases: Some(&gt_bases), ..read("gt", 50, "44M2D24M", 40) },
                ],
            );
            let sites = shared_sites(&fixture.inputs(), &["chr1"], &options).unwrap();
            assert_eq!(sites.len(), 1);
            let sums = sites[0].mapq.unwrap();
            assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (2, 0, alt_sum), "{alts}");
            assert!(sums.alleles_read);
            let rows = measure_pileup(
                &fixture.inputs(),
                &["chr1"],
                &PileupOptions::sharing_reads_with(&options),
            )
            .unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(sites[0].row, rows[0]);
            measured.push(sums);
        }
        assert_eq!(measured[0], measured[1]);
    }

    /// The `CAAAAGT>CAAAGT,CAAAA` reference: an A4 run, then a GT6 run.
    fn two_tracts() -> String {
        format!("{}AAAA{}{}", "CGTC".repeat(20), "GT".repeat(6), "CATG".repeat(20))
    }

    /// The reference of a REF starting more than the flank before an A4 tract: `C G7 A4`.
    fn g7_a4() -> String {
        format!("{}CGGGGGGGAAAA{}", "CGTC".repeat(20), "CTCG".repeat(20))
    }

    /// Measuring the read annotations leaves the pileup row of a multi-tract record as the pileup
    /// alone counts it (by the first ALT's tract), while the sums read both runs.
    #[test]
    fn a_multi_tract_record_keeps_its_pileup_row() {
        let reference = two_tracts();
        let record = "chr1\t80\t.\tCAAAAGT\tCAAAGT,CAAAA\t50\tPASS\t.\tGT\t1/2";
        let (same, gt) = (
            reference[40..140].to_string(),
            format!("{}{}", &reference[40..94], &reference[96..140]),
        );
        let reads =
            [("ref", 40, "100M", same.as_str(), 20), ("gt", 40, "54M2D44M", gt.as_str(), 30)];
        let (sums, counts) = sums_on(&reference, record, &reads);
        assert!(sums.alleles_read);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (2, 400, 900));
        let dir = TempDir::new().unwrap();
        let reads: Vec<TestRead<'_>> = reads
            .iter()
            .map(|&(name, pos, cigar, bases, mapq)| TestRead {
                bases: Some(bases),
                ..read(name, pos, cigar, mapq)
            })
            .collect();
        let fixture = fixture_on(dir.path(), &reference, &[record], &reads);
        let rows = measure_pileup(&fixture.inputs(), &["chr1"], &PileupOptions::default()).unwrap();
        let [row] = rows.as_slice() else { panic!("{rows:?}") };
        assert_eq!(counts, row.counts);
    }

    /// Reads of uncalled alternates are in neither sum: in `CAA>C,CA` called `0/2`, a read
    /// deleting one A is the called allele and one deleting two (`C`) is in neither sum; in
    /// `CA>C,GTT` called `0/1`, a `GTT` read is in neither sum.
    #[test]
    fn uncalled_alternates_are_in_neither_sum() {
        let r = reference();
        let deleted = |len: usize| format!("{}{}", &r[50..80], &r[80 + len..120]);
        let (one, two) = (deleted(1), deleted(2));
        let (sums, _) = sums_at(
            "chr1\t80\t.\tCAA\tC,CA\t50\tPASS\t.\tGT\t0/2",
            &[("one", 50, "30M1D39M", &one, 30), ("two", 50, "30M2D38M", &two, 40)],
        );
        assert!(sums.alleles_read);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (2, 0, 900));
        let gtt = format!("{}GTT{}", &r[50..79], &r[81..120]);
        let (sums, _) = sums_at(
            "chr1\t80\t.\tCA\tC,GTT\t50\tPASS\t.\tGT\t0/1",
            &[("c", 50, "30M1D39M", &one, 30), ("gtt", 50, "31M1I39M", &gtt, 40)],
        );
        assert!(sums.alleles_read);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (2, 0, 900));
    }

    /// A complex alternate far from the called allele is read too, as the window takes in the
    /// whole REF: in `CGGGGGGGAAAA>CGGGGGGGAAA,TGGGGGGAAAA` called `0/1`, the `TG` replacing
    /// `CGG` lies before the A4 run. A reference read is REF, an A deletion read the called ALT,
    /// and a read of the uncalled complex allele is in neither sum.
    #[test]
    fn a_complex_alternate_far_from_the_called_allele_is_read() {
        let reference = g7_a4();
        let record = "chr1\t81\t.\tCGGGGGGGAAAA\tCGGGGGGGAAA,TGGGGGGAAAA\t50\tPASS\t.\tGT\t0/1";
        let same = reference[50..120].to_string();
        let deletion = format!("{}{}", &reference[50..88], &reference[89..120]);
        let complex = format!("{}TG{}", &reference[50..80], &reference[83..120]);
        let (sums, _) = sums_on(
            &reference,
            record,
            &[
                ("ref", 50, "70M", &same, 20),
                ("a", 50, "38M1D31M", &deletion, 30),
                ("tg", 50, "30M1D39M", &complex, 40),
            ],
        );
        assert!(sums.alleles_read);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (3, 400, 900));
    }

    /// A called complex allele is read, while the record's pure deletion gives it a pileup row:
    /// in `CA>C,GTT` called `0/2`, a `GTT` read is in the ALT sum, a read deleting an A (the
    /// uncalled `C`) is in neither, and a read whose bases are all `A` (matching no allele, and
    /// far from all) is in neither.
    #[test]
    fn a_called_complex_allele_is_read() {
        let record = "chr1\t80\t.\tCA\tC,GTT\t50\tPASS\t.\tGT\t0/2";
        let r = reference();
        let (same, deleted) = (edited(50, 120, &[]), format!("{}{}", &r[50..85], &r[86..120]));
        let gtt = format!("{}GTT{}", &r[50..79], &r[81..120]);
        let reads = [
            TestRead { bases: Some(&same), ..read("ref", 50, "70M", 20) },
            TestRead { bases: Some(&deleted), ..read("del", 50, "35M1D34M", 30) },
            TestRead { bases: Some(&gtt), ..read("gtt", 50, "31M1I39M", 40) },
            read("all_a", 50, "70M", 50),
        ];
        let (sums, counts) = sums_with(&r, record, &reads);
        assert!(sums.alleles_read);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (4, 400, 1600));
        // The pileup counts reads by their length.
        assert_eq!(counts, [[0, 0, 2], [0, 0, 2], [0; 3]]);
    }

    /// One pass measures both when the pileup shares the annotations' reads; otherwise the
    /// pileup rows are measured apart, with their own settings.
    #[rstest::rstest]
    #[case::no_pileup("mapq20,bq10,flank5", None, false)]
    #[case::one_pass("mapq1,bq10,flank5", Some("mapq30,bq10,flank5"), false)]
    #[case::a_pass_each_for_another_base_quality("mapq20,bq10,flank5", Some("bq20"), true)]
    #[case::a_pass_each_for_another_flank("mapq20,bq10,flank5", Some("flank3"), true)]
    fn annotations_and_pileup_are_those_measured_alone(
        #[case] annotations: ReadAnnotationOptions,
        #[case] pileup: Option<&str>,
        #[case] separate: bool,
        #[values(PileupAlleles::Length, PileupAlleles::Haplotype)] alleles: PileupAlleles,
    ) {
        let pileup: Option<PileupOptions> =
            pileup.map(|settings| PileupOptions { alleles, ..settings.parse().unwrap() });
        let dir = TempDir::new().unwrap();
        // Reads that the settings count differently: a SNP base of quality 15 (counted from
        // bq10, not from bq20), and a read with 4 bases left of the tract (spanning it with a
        // flank of 3, not of 5).
        let extra: [SnpRead; 1] = [("bq15", 'T', 60, 0, 15)];
        let bases = bases_of(&[&SNP_READS[..], &extra[..]].concat());
        let mut reads = snp_reads(&[&SNP_READS[..], &extra[..]].concat(), &bases);
        reads.extend([read("left", 50, "70M", 60), read("near", 76, "50M", 60)]);
        let fixture = fixture(dir.path(), &RECORDS, &reads);
        let inputs = fixture.inputs();
        let (sites, measured) =
            measure_annotations_and_pileup(&inputs, &["chr1"], &annotations, pileup).unwrap();
        let alone = measure_annotations(&inputs, &["chr1"], &annotations).unwrap();
        assert_eq!(sums_of(&sites), sums_of(&alone));
        assert_eq!(sites.len(), 3);
        let rows_of =
            |options: &PileupOptions| measure_pileup(&inputs, &["chr1"], options).unwrap();
        match (pileup, measured) {
            (None, None) => {}
            (Some(options), Some(tables)) => {
                let rows = rows_of(&options);
                assert_eq!(tables, PileupTables::new(options, rows.clone()));
                if separate {
                    // The rows are not those a pass counting with the annotations' settings
                    // gives (the annotations' own pass counts none): compared at the records
                    // both readers count (`alleles=haplotype` also counts the record at 100,
                    // which `alleles=length` does not).
                    let of_both = |rows: Vec<PileupRow>| -> Vec<PileupRow> {
                        rows.into_iter().filter(|row| row.pos != 100).collect()
                    };
                    let annotated = PileupOptions {
                        alleles,
                        ..PileupOptions::sharing_reads_with(&annotations)
                    };
                    assert_ne!(of_both(rows.clone()), of_both(rows_of(&annotated)));
                } else {
                    assert_eq!(rows, counted_rows(&sites));
                }
            }
            other => panic!("{other:?}"),
        }
    }

    /// Measures the SNP of [`RECORDS`] with `reads` over it, as (base at the SNP, MAPQ, number
    /// of reads), in order; returns its site and the pileup's row.
    fn measure_deep_snp(reads: &[(char, u8, usize)]) -> (MeasuredSite, PileupRow) {
        measure_deep_snp_with(reads, &ReadAnnotationOptions::default())
    }

    /// Measures the deep SNP with independent annotation settings, preserving the pileup oracle.
    fn measure_deep_snp_with(
        reads: &[(char, u8, usize)],
        annotations: &ReadAnnotationOptions,
    ) -> (MeasuredSite, PileupRow) {
        let (mut sites, mut rows) =
            measure_deep_records(reads, annotations, &RECORDS[2..], &PileupOptions::default());
        assert_eq!((sites.len(), rows.len()), (1, 1));
        (sites.remove(0), rows.remove(0))
    }

    /// Measures selected fixture records at high depth with an independently measured pileup of
    /// `options`.
    fn measure_deep_records(
        reads: &[(char, u8, usize)],
        annotations: &ReadAnnotationOptions,
        records: &[&str],
        options: &PileupOptions,
    ) -> (Vec<MeasuredSite>, Vec<PileupRow>) {
        let dir = TempDir::new().unwrap();
        let specs: Vec<(String, String, u8)> = reads
            .iter()
            .enumerate()
            .flat_map(|(group, &(base, mapq, count))| {
                (0..count).map(move |i| (format!("g{group}_{i}"), snp_bases(base), mapq))
            })
            .collect();
        let reads: Vec<TestRead<'_>> = specs
            .iter()
            .map(|(name, bases, mapq)| TestRead {
                bases: Some(bases),
                ..read(name, 90, "70M", *mapq)
            })
            .collect();
        let fixture = fixture(dir.path(), records, &reads);
        let sites =
            measure_sites(&fixture.inputs(), &["chr1"], options, Pass::Both(annotations), "test")
                .unwrap();
        let rows = measure_pileup(&fixture.inputs(), &["chr1"], options).unwrap();
        (sites, rows)
    }

    #[rstest::rstest]
    #[case::tiny(1)]
    #[case::two(2)]
    #[case::below_legacy(599)]
    #[case::legacy(600)]
    #[case::past_legacy(601)]
    #[case::deep(1200)]
    #[case::above_depth(2000)]
    fn maxreads_annotations_and_pileup_have_independent_caps(#[case] cap: u64) {
        let annotations: ReadAnnotationOptions = format!("maxreads{cap}").parse().unwrap();
        let (site, row) = measure_deep_snp_with(&[('G', 60, 1500)], &annotations);
        assert_eq!(site.row, row);
        assert_eq!((row.n_reads, row.counts), (601, [[0, 0, 600], [0; 3], [0; 3]]));
        let counted = cap.min(1500);
        assert_eq!(
            site.mapq.unwrap(),
            MapqSums {
                n_reads: counted,
                sum_sq: counted * 3600,
                ref_sum_sq: counted * 3600,
                alt_sum_sq: 0,
                alleles_read: true,
            }
        );
    }

    /// The cap is the annotations' alone: the pileup's settings have none.
    #[test]
    fn maxreads_is_not_a_pileup_setting() {
        let error = "maxreads1200".parse::<PileupOptions>().unwrap_err().to_string();
        assert_eq!(
            error,
            "unknown pileup setting 'maxreads1200' (expected mapqN, bqN, flankN, \
             alleles=length|haplotype or default)"
        );
    }

    #[rstest::rstest]
    #[case::tiny(1)]
    #[case::boundary(601)]
    #[case::deep(1200)]
    #[case::above_depth(2000)]
    fn maxreads_caps_counted_and_annotation_only_records(
        #[case] cap: u64,
        #[values(PileupAlleles::Length, PileupAlleles::Haplotype)] alleles: PileupAlleles,
    ) {
        let annotations: ReadAnnotationOptions = format!("maxreads{cap}").parse().unwrap();
        let options = PileupOptions { alleles, ..PileupOptions::default() };
        let (sites, rows) =
            measure_deep_records(&[('G', 60, 1300)], &annotations, &RECORDS[1..], &options);
        let identities: Vec<_> = sites.iter().map(|site| (site.row.pos, site.counted)).collect();
        // The record without a pure indel allele is counted only under `alleles=haplotype`, with
        // the reference reads over it.
        let haplotype = alleles == PileupAlleles::Haplotype;
        assert_eq!(identities, [(100, haplotype), (123, true)]);
        assert_eq!(counted_rows(&sites), rows);
        assert_eq!(rows.len(), if haplotype { 2 } else { 1 });
        assert_eq!(sites[1].row, rows[rows.len() - 1]);
        assert_eq!(sites[1].row.pos, 123);
        assert_eq!(sites[1].row.n_reads, 601);
        assert_eq!(sites[1].row.counts, [[0, 0, 600], [0; 3], [0; 3]]);
        let complex_row = (sites[0].row.n_reads, sites[0].row.counts);
        if haplotype {
            assert_eq!(complex_row, (601, [[0, 0, 600], [0; 3], [0; 3]]));
        } else {
            assert_eq!(complex_row, (0, [[0; 3]; 3]));
        }
        let counted = cap.min(1300);
        let complex = sites[0].mapq.unwrap();
        assert_eq!(complex.n_reads, counted);
        assert_eq!(complex.sum_sq, counted * 3600);
        assert!(complex.alleles_read);
        assert_eq!((complex.ref_sum_sq, complex.alt_sum_sq), (counted * 3600, 0));
        let snp = sites[1].mapq.unwrap();
        assert_eq!(snp.n_reads, counted);
        assert_eq!(snp.ref_sum_sq, counted * 3600);
    }

    #[test]
    fn maxreads_tiny_cap_still_reaches_reads_after_a_low_mapq_pileup() {
        let annotations: ReadAnnotationOptions = "maxreads2".parse().unwrap();
        let (site, row) =
            measure_deep_snp_with(&[('G', 0, 650), ('T', 60, 100), ('G', 30, 20)], &annotations);
        assert_eq!(site.row, row);
        assert_eq!((row.n_reads, row.counts), (601, [[600, 0, 0], [0; 3], [0; 3]]));
        let sums = site.mapq.unwrap();
        assert_eq!(sums.n_reads, 2);
        assert_eq!((sums.sum_sq, sums.ref_sum_sq, sums.alt_sum_sq), (7200, 0, 7200));
    }

    #[test]
    fn maxreads_excludes_unavailable_mapq_and_sums_the_highest_available_mapq() {
        let annotations: ReadAnnotationOptions = "maxreads1200".parse().unwrap();
        let (site, row) = measure_deep_snp_with(&[('G', 255, 10), ('T', 254, 1300)], &annotations);
        assert_eq!(site.row, row);
        assert_eq!(row.n_reads, 601);
        let sums = site.mapq.unwrap();
        assert_eq!(sums.n_reads, 1200);
        assert_eq!(sums.sum_sq, 1200 * 254 * 254);
        assert_eq!(sums.ref_sum_sq, 0);
        assert_eq!(sums.alt_sum_sq, sums.sum_sq);
    }

    #[test]
    fn deep_sites_are_capped() {
        // More reads than are measured: the pileup counts one read past the cap (but not at its
        // allele), and the sums stop at the cap.
        let (site, row) = measure_deep_snp(&[('G', 60, 700)]);
        assert_eq!(site.row, row);
        assert_eq!((row.n_reads, row.counts), (MAX_READS + 1, [[0, 0, MAX_READS], [0; 3], [0; 3]]));
        let sum_sq = MAX_READS * 3600;
        let sums = site.mapq.unwrap();
        assert_eq!(
            sums,
            MapqSums {
                n_reads: MAX_READS,
                sum_sq,
                ref_sum_sq: sum_sq,
                alt_sum_sq: 0,
                alleles_read: true
            }
        );
        assert!(sums.is_full(LEGACY_MAX_READS));
    }

    #[test]
    fn sums_are_read_past_a_pileup_filled_by_low_mapq_reads() {
        // The MAPQ-0 reads fill the pileup, and are not in the sums: the reads after them are
        // still read at their alleles for the sums.
        let (site, row) = measure_deep_snp(&[('G', 0, 650), ('T', 60, 100), ('G', 30, 20)]);
        assert_eq!(site.row, row);
        assert_eq!((row.n_reads, row.counts), (MAX_READS + 1, [[MAX_READS, 0, 0], [0; 3], [0; 3]]));
        let sums = site.mapq.unwrap();
        assert_eq!(
            sums,
            MapqSums {
                n_reads: 120,
                sum_sq: 100 * 3600 + 20 * 900,
                ref_sum_sq: 20 * 900,
                alt_sum_sq: 100 * 3600,
                alleles_read: true
            }
        );
        assert!(!sums.is_full(LEGACY_MAX_READS));
    }

    /// One read sequence of `CAAAAGT>CAAAGT,CAAAA` called `1/2` (a GT deleted from the GT6 run
    /// after the A4 run), written three ways: deleting the first GT (`44M2D54M`), a TG inside the
    /// run (`45M2D53M`), and the last GT (`54M2D44M`). The window takes in both runs, so each is
    /// the called `CAAAA`.
    #[test]
    fn one_read_of_a_multi_tract_record_is_one_allele_however_written() {
        let reference = two_tracts();
        let record = "chr1\t80\t.\tCAAAAGT\tCAAAGT,CAAAA\t50\tPASS\t.\tGT\t1/2";
        let deleted = format!("{}{}", &reference[40..84], &reference[86..140]);
        for cigar in ["44M2D54M", "45M2D53M", "54M2D44M"] {
            let (sums, _) = sums_on(&reference, record, &[("gt", 40, cigar, &deleted, 30)]);
            assert!(sums.alleles_read, "{cigar}");
            assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (1, 0, 900), "{cigar}");
        }
        // Called `0/1`, the GT deletion is uncalled: in neither sum, however it is written.
        let record = "chr1\t80\t.\tCAAAAGT\tCAAAGT,CAAAA\t50\tPASS\t.\tGT\t0/1";
        for cigar in ["44M2D54M", "45M2D53M", "54M2D44M"] {
            let (sums, _) = sums_on(&reference, record, &[("gt", 40, cigar, &deleted, 30)]);
            assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (1, 0, 0), "{cigar}");
        }
    }

    /// An insertion of `CA` before a `C`, with no repeat tract: `T>TCA` at 0-based 62 of
    /// `...CGTC|CGTC...` can also be written as `AC` inserted after the `C`, just past the REF.
    /// Its roll interval takes in that placement, so both are the called allele, with any flank.
    #[rstest::rstest]
    #[case::flank1(1)]
    #[case::flank5(5)]
    fn an_insertion_rolled_past_the_ref_is_read(#[case] flank: u64) {
        let r = reference();
        assert_eq!(&r[62..65], "TCC");
        let bases = format!("{}CA{}", &r[50..63], &r[63..120]);
        let reads = [
            TestRead { bases: Some(&bases), ..read("before", 50, "13M2I57M", 30) },
            TestRead { bases: Some(&bases), ..read("after", 50, "14M2I56M", 40) },
        ];
        let dir = TempDir::new().unwrap();
        let record = "chr1\t63\t.\tT\tTCA\t50\tPASS\t.\tGT\t0/1";
        let fixture = fixture_on(dir.path(), &r, &[record], &reads);
        let options: ReadAnnotationOptions = format!("flank{flank}").parse().unwrap();
        let sites = measure_annotations(&fixture.inputs(), &["chr1"], &options).unwrap();
        let sums = sites[0].mapq.unwrap();
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (2, 0, 900 + 1600));
    }

    /// An MNP allele is read by its bases: in `CA>C,GT` called `1/2` at the A10 tract, a `GT`
    /// read and a deletion read are in the ALT sum, and a reference read in the REF sum. A read
    /// with only the `G` is one edit from REF and from `GT`, and in neither.
    #[test]
    fn an_mnp_allele_is_read() {
        let record = "chr1\t80\t.\tCA\tC,GT\t50\tPASS\t.\tGT\t1/2";
        let r = reference();
        let same = edited(50, 120, &[]);
        let gt = edited(50, 120, &[(79, b'G'), (80, b'T')]);
        let g = edited(50, 120, &[(79, b'G')]);
        let deleted = format!("{}{}", &r[50..85], &r[86..120]);
        let (sums, _) = sums_at(
            record,
            &[
                ("ref", 50, "70M", &same, 20),
                ("gt", 50, "70M", &gt, 30),
                ("del", 50, "35M1D34M", &deleted, 40),
                ("g", 50, "70M", &g, 50),
            ],
        );
        assert!(sums.alleles_read);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (4, 400, 900 + 1600));
    }

    /// Stutter reads are their nearest allele: in `CA>C` called `0/1` at the A10 tract, a read
    /// deleting two As is one edit from the deletion and two from REF, and a read inserting an A
    /// one edit from REF and two from the deletion. A read deleting three As is two edits from
    /// the deletion and three from REF, and is the deletion too; one deleting five is in neither.
    #[test]
    fn stutter_reads_are_their_nearest_allele() {
        let record = "chr1\t80\t.\tCA\tC\t50\tPASS\t.\tGT\t0/1";
        let r = reference();
        let deleted = |n: usize| format!("{}{}", &r[50..80], &r[80 + n..120]);
        let (two, three, five) = (deleted(2), deleted(3), deleted(5));
        let inserted_a = inserted(80, "A");
        let (sums, counts) = sums_at(
            record,
            &[
                ("two", 50, "30M2D38M", &two, 20),
                ("plus_one", 50, "30M1I40M", &inserted_a, 30),
                ("three", 50, "30M3D37M", &three, 40),
                ("five", 50, "30M5D35M", &five, 50),
            ],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (4, 900, 400 + 1600));
        // The pileup counts only the called length change as ALT.
        assert_eq!(counts, [[0; 3], [0; 3], [0, 0, 4]]);
    }

    /// A read that ends between the anchors is read over the bases it has: in `CA>C` called `0/1`
    /// at the A10 tract (anchors 74 and 94), deletion reads starting at 75, or ending at 93, are
    /// in the ALT sum as the read aligned at both anchors is, and a reference read starting at 76
    /// is in the REF sum.
    #[test]
    fn reads_ending_in_a_flank_are_read() {
        let record = "chr1\t80\t.\tCA\tC\t50\tPASS\t.\tGT\t0/1";
        let r = reference();
        let (late, early) =
            (format!("{}{}", &r[75..80], &r[81..140]), format!("{}{}", &r[30..80], &r[81..94]));
        let anchored = format!("{}{}", &r[74..80], &r[81..95]);
        let (sums, _) = sums_at(
            record,
            &[
                ("late", 75, "5M1D59M", &late, 20),
                ("early", 30, "50M1D13M", &early, 30),
                ("anchored", 74, "6M1D14M", &anchored, 40),
                ("reference", 76, "64M", &r[76..140], 50),
            ],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (4, 2500, 400 + 900 + 1600));
    }

    /// A read ending inside a repeat cannot tell its lengths apart, and is in neither sum: in
    /// `CA>C` called `0/1` at the A10 tract (0-based 80 to 89), a read ending after six of the As,
    /// a read starting with the last five, and a read starting with nine As (the deletion's
    /// number, but the reference has as many after its first). A read starting with all ten As
    /// is the reference: the deletion has a `C` before its ninth A from the end.
    #[test]
    fn a_read_ending_inside_a_repeat_is_uninformative() {
        let record = "chr1\t80\t.\tCA\tC\t50\tPASS\t.\tGT\t0/1";
        let r = reference();
        // A deletion read from inside the run is aligned without a gap, four As in.
        let deletion_from_inside = format!("{}{}", "A".repeat(5), &r[90..140]);
        let (sums, _) = sums_at(
            record,
            &[
                ("ends_inside", 30, "56M", &r[30..86], 20),
                ("starts_inside", 85, "55M", &deletion_from_inside, 30),
                ("nine", 81, "59M", &r[81..140], 40),
                ("ten", 80, "60M", &r[80..140], 50),
            ],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (4, 2500, 0));
    }

    /// A read ending beside a SNP is read, as HaplotypeCaller reads it: in `G>T` at 0-based 122
    /// (anchors 117 and 127), a `T` read starting at the SNP or two bases before it, and a
    /// reference read ending at the SNP. A read starting after the SNP, or lying between the
    /// anchors, counts towards the depth only.
    #[test]
    fn a_read_ending_beside_a_snp_is_read() {
        let record = "chr1\t123\t.\tG\tT\t50\tPASS\t.\tGT\t0/1";
        let r = reference();
        let (from_snp, before_snp) =
            (edited(122, 160, &[(122, b'T')]), edited(120, 160, &[(122, b'T')]));
        let between = edited(119, 126, &[(122, b'T')]);
        let (sums, counts) = sums_at(
            record,
            &[
                ("from_snp", 122, "38M", &from_snp, 20),
                ("before_snp", 120, "40M", &before_snp, 30),
                ("to_snp", 90, "33M", &r[90..123], 40),
                ("after_snp", 123, "37M", &r[123..160], 50),
                ("between", 119, "7M", &between, 60),
            ],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (5, 1600, 400 + 900));
        // The pileup reads the base at the SNP.
        assert_eq!(counts, [[0, 0, 1], [0, 0, 3], [0; 3]]);
    }

    /// The soft-clipped bases of a read whose alignment ends between the anchors are compared: in
    /// `CA>C` called `0/1` at the A10 tract, a deletion read ending four bases past the tract is
    /// aligned without a gap, and clipped where it differs from the tenth A. With `GCTG` clipped
    /// (the bases after the tract) it is the deletion; with `TTTT` it is more than two edits from
    /// both alleles. The same holds for a read clipped before the tract: with the bases before
    /// the tract clipped it is the deletion, and with `GGGG` it has no allele.
    #[test]
    fn soft_clipped_bases_are_compared() {
        let record = "chr1\t80\t.\tCA\tC\t50\tPASS\t.\tGT\t0/1";
        let r = reference();
        let clipped_after = |clip: &str| format!("{}{}{clip}", &r[60..80], "A".repeat(9));
        let (deletion, other) = (clipped_after(&r[90..94]), clipped_after("TTTT"));
        // Clipped before: the bases before the tract, then nine As aligned to its last nine.
        let clipped_before = format!("{}{}", &r[77..80], &r[81..140]);
        let other_before = format!("GGGG{}", &r[81..140]);
        let (sums, _) = sums_at(
            record,
            &[
                ("deletion", 60, "29M4S", &deletion, 20),
                ("other", 60, "29M4S", &other, 30),
                ("before", 81, "3S59M", &clipped_before, 40),
                ("other_before", 81, "4S59M", &other_before, 50),
            ],
        );
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (4, 0, 400 + 1600));
    }

    /// A deletion over an anchor leaves the read free at that end: in `G>T` at 0-based 122
    /// (anchors 117 and 127), a `T` read deleting 125 to 129 is in the ALT sum.
    #[test]
    fn a_deletion_over_an_anchor_ends_the_read_there() {
        let record = "chr1\t123\t.\tG\tT\t50\tPASS\t.\tGT\t0/1";
        let r = reference();
        let deleting = format!("{}{}", edited(90, 125, &[(122, b'T')]), &r[130..165]);
        let (sums, _) = sums_at(record, &[("deleting", 90, "35M5D35M", &deleting, 30)]);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (1, 0, 900));
    }

    /// A record whose anchor lies past an end of the contig is read from its other anchor: a SNP
    /// at the contig's third base (the first anchor would be before its start) by a read from
    /// the contig's first base, and a SNP at its third base from the end by a read to its last.
    #[rstest::rstest]
    #[case::contig_start(3, 0, 40)]
    #[case::contig_end(168, 130, 40)]
    fn a_record_beside_a_contig_end_is_read(
        #[case] pos: usize,
        #[case] start: usize,
        #[case] length: usize,
    ) {
        let r = reference();
        assert_eq!(r.len(), 170);
        let base = r.as_bytes()[pos - 1];
        let alt = if base == b'T' { b'A' } else { b'T' };
        let record =
            format!("chr1\t{pos}\t.\t{}\t{}\t50\tPASS\t.\tGT\t0/1", base as char, alt as char);
        let alternate = edited(start, start + length, &[(pos - 1, alt)]);
        let cigar = format!("{length}M");
        let (sums, _) = sums_at(
            &record,
            &[
                ("reference", start as i64, &cigar, &r[start..start + length], 30),
                ("alternate", start as i64, &cigar, &alternate, 40),
            ],
        );
        assert!(sums.alleles_read);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (2, 900, 1600));
    }

    /// A spanning deletion (`*`) is not a candidate: in `G>T,*` called `1/2`, a `T` read is in
    /// the ALT sum, and a read deleting the SNP base (the upstream deletion `*` stands for)
    /// matches no candidate, and is one edit from both, so in neither sum.
    #[test]
    fn a_spanning_deletion_is_not_a_candidate() {
        let record = "chr1\t123\t.\tG\tT,*\t50\tPASS\t.\tGT\t1/2";
        let r = reference();
        let t = snp_bases('T');
        let deleted = format!("{}{}", &r[90..122], &r[123..160]);
        let (sums, counts) =
            sums_at(record, &[("t", 90, "70M", &t, 30), ("star", 90, "32M1D37M", &deleted, 40)]);
        assert!(sums.alleles_read);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (2, 0, 900));
        // The pileup does not read the deleted base.
        assert_eq!(counts, [[0; 3], [0, 0, 1], [0; 3]]);
    }

    /// The sums do not depend on where in its repeat an aligner placed an indel: every placement
    /// of one read sequence (a unit deleted from, or inserted into, a homopolymer, dinucleotide or
    /// trinucleotide run) is the called allele.
    #[rstest::rstest]
    #[case::homopolymer_deletion("A", 10, true)]
    #[case::homopolymer_insertion("A", 10, false)]
    #[case::dinucleotide_deletion("GT", 6, true)]
    #[case::dinucleotide_insertion("GT", 6, false)]
    #[case::trinucleotide_deletion("CAG", 5, true)]
    #[case::trinucleotide_insertion("CAG", 5, false)]
    fn every_placement_of_an_indel_in_its_repeat_is_the_same_allele(
        #[case] unit: &str,
        #[case] copies: usize,
        #[case] deletion: bool,
    ) {
        // A flank that is no rotation of the unit on either side, then the run from 0-based 80.
        let reference =
            format!("{}{}{}", "CGTC".repeat(20), unit.repeat(copies), "TTCG".repeat(20));
        let (start, end, period) = (80, 80 + unit.len() * copies, unit.len());
        let padding = &reference[79..80];
        let record = if deletion {
            format!("chr1\t80\t.\t{padding}{unit}\t{padding}\t50\tPASS\t.\tGT\t0/1")
        } else {
            format!("chr1\t80\t.\t{padding}\t{padding}{unit}\t50\tPASS\t.\tGT\t0/1")
        };
        let read_end = end + 40;
        let bases = if deletion {
            format!("{}{}", &reference[40..start], &reference[start + period..read_end])
        } else {
            format!("{}{unit}{}", &reference[40..start], &reference[start..read_end])
        };
        // Every placement: deleting the bases at, or inserting before, each position of the run.
        let placements: Vec<usize> =
            if deletion { (start..=end - period).collect() } else { (start..=end).collect() };
        let cigars: Vec<String> = placements
            .iter()
            .map(|&at| {
                let (before, op) = (at - 40, if deletion { 'D' } else { 'I' });
                let after = if deletion { read_end - at - period } else { read_end - at };
                format!("{before}M{period}{op}{after}M")
            })
            .collect();
        let names: Vec<String> = (0..cigars.len()).map(|i| format!("read{i}")).collect();
        let reads: Vec<TestRead<'_>> = names
            .iter()
            .zip(&cigars)
            .map(|(name, cigar)| TestRead { bases: Some(&bases), ..read(name, 40, cigar, 60) })
            .collect();
        let (sums, counts) = sums_with(&reference, &record, &reads);
        let n = reads.len() as u64;
        assert!(sums.alleles_read);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (n, 0, n * 3600));
        // The pileup counts every placement as the allele too.
        assert_eq!(counts, [[0; 3], [0, 0, n], [0; 3]]);
    }

    /// A record whose window is longer than the cap has no allele sums, but its reads count
    /// towards its depth: `CA>C` at a run of 300 As (a window of the padding C and the run).
    #[test]
    fn a_record_with_a_window_past_the_cap_has_no_allele_sums() {
        let length = crate::haplotype_alleles::MAX_WINDOW as usize;
        let reference = format!("{}{}{}", "CGTC".repeat(20), "A".repeat(length), "GCTG".repeat(20));
        let bases = &reference[50..120];
        let record = "chr1\t80\t.\tCA\tC\t50\tPASS\t.\tGT\t0/1";
        let (sums, _) = sums_on(&reference, record, &[("ref", 50, "70M", bases, 30)]);
        assert!(!sums.alleles_read);
        assert_eq!((sums.n_reads, sums.sum_sq, sums.ref_sum_sq, sums.alt_sum_sq), (1, 900, 0, 0));
        // One A fewer, and the window fits.
        let reference =
            format!("{}{}{}", "CGTC".repeat(20), "A".repeat(length - 1), "GCTG".repeat(20));
        let (sums, _) = sums_on(&reference, record, &[("ref", 50, "70M", &reference[50..120], 30)]);
        assert!(sums.alleles_read);
    }

    /// Some of a complex allele's inserted bases can be written as their own gap: in
    /// `CTTTT>AAAG` after an A10 run, one read sequence written with the three As inserted
    /// beside the `C>G` (`40M3I1M4D30M`), or nine bases before it in the run, outside the anchor
    /// a flank of 5 would put beside the REF (`31M3I10M4D30M`). Both are the ALT.
    #[test]
    fn a_complex_allele_with_some_bases_in_another_gap_is_read() {
        let reference =
            format!("{}{}CTTTTGGG{}", "CGTC".repeat(20), "A".repeat(10), "TCGA".repeat(20));
        let bases = format!("{}AAAG{}", &reference[50..90], &reference[95..125]);
        let record = "chr1\t91\t.\tCTTTT\tAAAG\t50\tPASS\t.\tGT\t0/1";
        let (sums, _) = sums_on(
            &reference,
            record,
            &[
                ("beside", 50, "40M3I1M4D30M", &bases, 30),
                ("in_the_run", 50, "31M3I10M4D30M", &bases, 40),
                ("reference", 50, "75M", &reference[50..125], 50),
            ],
        );
        assert!(sums.alleles_read);
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (3, 2500, 900 + 1600));
    }

    /// A complex allele as long as the reference can be written with gaps too: in
    /// `CTTT>AAAG,CTT` called `0/1` after an A4 run, one read sequence written with three As
    /// inserted beside the `C>G` and the Ts deleted (`35M3I1M3D31M`), or with the As inserted at
    /// the start of the run (`31M3I5M3D31M`). Both are the ALT, even with a flank of 1.
    #[test]
    fn a_complex_allele_as_long_as_the_reference_is_read_with_its_gaps_moved() {
        let reference = format!("{}GAAAACTTTGGG{}", "CGTC".repeat(20), "TCGA".repeat(20));
        let bases = format!("{}AAAG{}", &reference[50..85], &reference[89..120]);
        let reads = [
            TestRead { bases: Some(&bases), ..read("beside", 50, "35M3I1M3D31M", 30) },
            TestRead { bases: Some(&bases), ..read("in_the_run", 50, "31M3I5M3D31M", 40) },
        ];
        let dir = TempDir::new().unwrap();
        let record = "chr1\t86\t.\tCTTT\tAAAG,CTT\t50\tPASS\t.\tGT\t0/1";
        let fixture = fixture_on(dir.path(), &reference, &[record], &reads);
        let options: ReadAnnotationOptions = "flank1".parse().unwrap();
        let sites = measure_annotations(&fixture.inputs(), &["chr1"], &options).unwrap();
        let sums = sites[0].mapq.unwrap();
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (2, 0, 900 + 1600));
    }

    /// A complex allele's inserted bases can be written as their own gap, rolled into a run
    /// before it: `CTTTT>AAAA` after an A4 run, one read sequence written as `C>A`, three As
    /// inserted and the Ts deleted (`36M3I4D30M`), or with the three As inserted inside the run
    /// (`32M3I4M4D30M`). Both are the ALT, even with a flank of 1.
    #[test]
    fn a_complex_allele_written_as_separate_gaps_is_read() {
        let reference = format!("{}GAAAACTTTTGGG{}", "CGTC".repeat(20), "TCGA".repeat(20));
        let bases = format!("{}AAAA{}", &reference[50..85], &reference[90..120]);
        let reads = [
            TestRead { bases: Some(&bases), ..read("after", 50, "36M3I4D30M", 30) },
            TestRead { bases: Some(&bases), ..read("inside", 50, "32M3I4M4D30M", 40) },
        ];
        let dir = TempDir::new().unwrap();
        let record = "chr1\t86\t.\tCTTTT\tAAAA\t50\tPASS\t.\tGT\t0/1";
        let fixture = fixture_on(dir.path(), &reference, &[record], &reads);
        let options: ReadAnnotationOptions = "flank1".parse().unwrap();
        let sites = measure_annotations(&fixture.inputs(), &["chr1"], &options).unwrap();
        let sums = sites[0].mapq.unwrap();
        assert_eq!((sums.n_reads, sums.ref_sum_sq, sums.alt_sum_sq), (2, 0, 900 + 1600));
    }

    /// The target of a record in a pileup-only pass (which reads no genotype).
    fn pileup_target<S: AsRef<[u8]>>(
        contig: &[u8],
        pos: u64,
        reference: &[u8],
        alts: &[S],
        options: &PileupOptions,
    ) -> Option<Target> {
        let no_genotype = || unreachable!("a pileup-only pass reads no genotype");
        Target::of_record(contig, pos, reference, alts, no_genotype, options, Pass::Pileup)
    }

    /// The default settings, reading indel alleles with the haplotype reader.
    fn haplotype() -> PileupOptions {
        PileupOptions { alleles: PileupAlleles::Haplotype, ..PileupOptions::default() }
    }

    /// Reads as (name, 0-based position, CIGAR, bases, MAPQ), with base quality 30.
    fn test_reads<'a>(reads: &[(&'a str, i64, &'a str, &'a str, u8)]) -> Vec<TestRead<'a>> {
        reads
            .iter()
            .map(|&(name, pos, cigar, bases, mapq)| TestRead {
                bases: Some(bases),
                ..read(name, pos, cigar, mapq)
            })
            .collect()
    }

    /// The pileup row of one record on chr1 of `reference`, measured with `options` from
    /// `reads`: its read count and allele counts.
    fn counts_with(
        reference: &str,
        record: &str,
        reads: &[TestRead<'_>],
        options: &PileupOptions,
    ) -> (u64, AlleleCounts) {
        let dir = TempDir::new().unwrap();
        let fixture = fixture_on(dir.path(), reference, &[record], reads);
        let rows = measure_pileup(&fixture.inputs(), &["chr1"], options).unwrap();
        let [row] = rows.as_slice() else { panic!("{rows:?}") };
        (row.n_reads, row.counts)
    }

    /// Counts of one read per allele (REF, ALT, OTHER) at MAPQ 60.
    fn high(alleles: [u64; 3]) -> AlleleCounts {
        alleles.map(|count| [0, 0, count])
    }

    /// The pileup reads a classification as its classes: a single candidate or a tie among
    /// candidates of one class (exact or nearest alike) is that class, a tie between REF and an
    /// ALT is not counted, nor is a read that matches nothing unless it is aligned at both
    /// anchors (OTHER), nor one whose allele cannot be read.
    #[rstest::rstest]
    #[case::exact_ref(ReadAllele::Exact(smallvec::smallvec![0]), Some(REF))]
    #[case::exact_alt(ReadAllele::Exact(smallvec::smallvec![2]), Some(ALT))]
    #[case::exact_alt_tie(ReadAllele::Exact(smallvec::smallvec![1, 2]), Some(ALT))]
    #[case::exact_ref_alt_tie(ReadAllele::Exact(smallvec::smallvec![0, 1]), None)]
    #[case::exact_ref_alts_tie(ReadAllele::Exact(smallvec::smallvec![0, 1, 3]), None)]
    #[case::nearest_ref(ReadAllele::Nearest(smallvec::smallvec![0]), Some(REF))]
    #[case::nearest_alt(ReadAllele::Nearest(smallvec::smallvec![1]), Some(ALT))]
    #[case::nearest_alt_tie(ReadAllele::Nearest(smallvec::smallvec![1, 3]), Some(ALT))]
    #[case::nearest_ref_alt_tie(ReadAllele::Nearest(smallvec::smallvec![0, 2]), None)]
    #[case::anchored_no_match(ReadAllele::NoMatch { anchored: true }, Some(OTHER))]
    #[case::free_no_match(ReadAllele::NoMatch { anchored: false }, None)]
    #[case::not_read(ReadAllele::NotRead, None)]
    fn pileup_allele_maps_every_read_allele_shape(
        #[case] allele: ReadAllele,
        #[case] expected: Option<usize>,
    ) {
        assert_eq!(pileup_allele(&allele), expected);
    }

    /// An indel read of the ALT's length but other bases: in `C>CTTT` outside a repeat (0-based
    /// 43), a read inserting `AAA` is three edits from every candidate, so OTHER, where the
    /// length reader counts its length change as the ALT.
    #[test]
    fn haplotype_counts_an_indel_read_of_other_bases_as_other() {
        let r = reference();
        let record = "chr1\t44\t.\tC\tCTTT\t50\tPASS\t.\tGT\t0/1";
        let (ttt, aaa) = (
            format!("{}TTT{}", &r[20..44], &r[44..90]),
            format!("{}AAA{}", &r[20..44], &r[44..90]),
        );
        let reads =
            test_reads(&[("ttt", 20, "24M3I46M", &ttt, 60), ("aaa", 20, "24M3I46M", &aaa, 60)]);
        assert_eq!(counts_with(&r, record, &reads, &haplotype()), (2, high([0, 1, 1])));
        assert_eq!(
            counts_with(&r, record, &reads, &PileupOptions::default()),
            (2, high([0, 2, 0]))
        );
    }

    /// An indel read of the ALT's length but another base, within two edits of REF and the ALT
    /// alike, is not counted: in `C>CT` outside a repeat (0-based 43), a read inserting `G` is one
    /// edit from REF (the `G` deleted) and one from the ALT (the `G` for the `T`), so tied, where
    /// the length reader counts its length change as the ALT. This is in keeping with GATK's
    /// `DepthPerAlleleBySample`, which leaves a read informative of no single allele out of `AD`.
    #[test]
    fn haplotype_leaves_a_read_tied_between_ref_and_the_alt_uncounted() {
        let r = reference();
        let record = "chr1\t44\t.\tC\tCT\t50\tPASS\t.\tGT\t0/1";
        let g = format!("{}G{}", &r[20..44], &r[44..90]);
        let reads = test_reads(&[("g", 20, "24M1I46M", &g, 60)]);
        assert_eq!(counts_with(&r, record, &reads, &haplotype()), (1, [[0; 3]; 3]));
        assert_eq!(
            counts_with(&r, record, &reads, &PileupOptions::default()),
            (1, high([0, 1, 0]))
        );
    }

    /// A stutter read is its nearer allele: in `C>CA` at the A10 run, a read inserting two As is
    /// one edit from the ALT and two from REF, so ALT, where the length reader counts it OTHER.
    #[test]
    fn haplotype_counts_a_stutter_read_as_the_nearer_allele() {
        let r = reference();
        let record = "chr1\t80\t.\tC\tCA\t50\tPASS\t.\tGT\t0/1";
        let plus2 = format!("{}AA{}", &r[50..80], &r[80..120]);
        let reads = test_reads(&[("plus2", 50, "30M2I40M", &plus2, 60)]);
        assert_eq!(counts_with(&r, record, &reads, &haplotype()), (1, high([0, 1, 0])));
        assert_eq!(
            counts_with(&r, record, &reads, &PileupOptions::default()),
            (1, high([0, 0, 1]))
        );
    }

    /// A read tied between two ALTs is ALT: in `A>AT,AG` at the last A of the A10 run (0-based
    /// 89), a read inserting one low-quality base (which matches any) matches both ALTs exactly.
    #[test]
    fn haplotype_counts_a_read_tied_between_two_alts_as_alt() {
        let r = reference();
        let record = "chr1\t90\t.\tA\tAT,AG\t50\tPASS\t.\tGT\t1/2";
        let bases = format!("{}C{}", &r[50..90], &r[90..120]);
        let mut quals = vec![30; bases.len()];
        quals[40] = 5;
        let reads = [TestRead {
            quals: Some(&quals),
            bases: Some(&bases),
            ..read("x", 50, "40M1I30M", 60)
        }];
        assert_eq!(counts_with(&r, record, &reads, &haplotype()), (1, high([0, 1, 0])));
    }

    /// A read tied between REF and an ALT is not counted: in `A>T,AT` at 0-based 89, a read
    /// inserting an A is one edit from REF and from `AT` (nearest); in `CA>C` at the A10 run, a
    /// read ending inside the run matches both exactly.
    #[test]
    fn haplotype_does_not_count_a_read_tied_between_ref_and_alt() {
        let r = reference();
        let record = "chr1\t90\t.\tA\tT,AT\t50\tPASS\t.\tGT\t0/2";
        let inserted = format!("{}A{}", &r[50..90], &r[90..119]);
        let reads = test_reads(&[
            ("ref", 50, "70M", &r[50..120], 60),
            ("inserted", 50, "40M1I29M", &inserted, 60),
        ]);
        assert_eq!(counts_with(&r, record, &reads, &haplotype()), (2, high([1, 0, 0])));
        let record = "chr1\t80\t.\tCA\tC\t50\tPASS\t.\tGT\t0/1";
        let reads = test_reads(&[("ending", 50, "35M", &r[50..85], 60)]);
        assert_eq!(counts_with(&r, record, &reads, &haplotype()), (1, [[0; 3]; 3]));
    }

    /// A read free at one end that matches nothing is not counted, where one aligned at both
    /// anchors with the same bases is OTHER: in `C>CA` at the A10 run, reads with Ts from 0-based
    /// 83, soft-clipped or aligned.
    #[test]
    fn haplotype_does_not_count_a_free_end_read_matching_nothing() {
        let r = reference();
        let record = "chr1\t80\t.\tC\tCA\t50\tPASS\t.\tGT\t0/1";
        let bases = format!("{}{}", &r[50..83], "T".repeat(37));
        let clipped = test_reads(&[("clipped", 50, "33M37S", &bases, 60)]);
        assert_eq!(counts_with(&r, record, &clipped, &haplotype()), (1, [[0; 3]; 3]));
        let aligned = test_reads(&[("aligned", 50, "70M", &bases, 60)]);
        assert_eq!(counts_with(&r, record, &aligned, &haplotype()), (1, high([0, 0, 1])));
    }

    /// A read deleted over one anchor is free at that end, and is the ALT its bases from the
    /// other anchor match: `C>CA` at the A10 run, a read inserting an A and deleting over the
    /// last anchor.
    #[test]
    fn haplotype_counts_a_read_deleted_over_one_anchor() {
        let r = reference();
        let record = "chr1\t80\t.\tC\tCA\t50\tPASS\t.\tGT\t0/1";
        let alleles = HaplotypeAlleles::of_record(r.as_bytes(), 80, b"C", &["CA"], FLANK).unwrap();
        let last = alleles.anchors().1 as usize;
        let bases = format!("{}A{}{}", &r[50..80], &r[80..last - 1], &r[last + 3..last + 23]);
        let cigar = format!("30M1I{}M4D20M", last - 1 - 80);
        let reads = test_reads(&[("deleting", 50, &cigar, &bases, 60)]);
        assert_eq!(counts_with(&r, record, &reads, &haplotype()), (1, high([0, 1, 0])));
        // The length reader needs it aligned at both anchors.
        assert_eq!(counts_with(&r, record, &reads, &PileupOptions::default()), (1, [[0; 3]; 3]));
    }

    /// A base below the base quality matches any: `C>CA` at the A10 run, a read inserting an A
    /// with three other bases in the run is ALT when they are of low quality, and OTHER (three
    /// edits from the ALT) otherwise.
    #[test]
    fn haplotype_wildcards_low_quality_bases() {
        let r = reference();
        let record = "chr1\t80\t.\tC\tCA\t50\tPASS\t.\tGT\t0/1";
        let mut bases = format!("{}A{}", &r[50..80], &r[80..120]).into_bytes();
        let changed = [82 - 50 + 1, 84 - 50 + 1, 86 - 50 + 1];
        for &at in &changed {
            bases[at] = b'C';
        }
        let bases = String::from_utf8(bases).unwrap();
        let mut quals = vec![30; bases.len()];
        for &at in &changed {
            quals[at] = 5;
        }
        let low = [TestRead {
            quals: Some(&quals),
            bases: Some(&bases),
            ..read("low", 50, "30M1I40M", 60)
        }];
        assert_eq!(counts_with(&r, record, &low, &haplotype()), (1, high([0, 1, 0])));
        let high_quality = test_reads(&[("high", 50, "30M1I40M", &bases, 60)]);
        assert_eq!(counts_with(&r, record, &high_quality, &haplotype()), (1, high([0, 0, 1])));
    }

    /// SEQ `=` bases are the reference's under `haplotype`: in `CA>C,TA`, a read of `=` is REF;
    /// the length reader compares its literal `=` with the same-length ALT's base, so OTHER, as
    /// before.
    #[test]
    fn haplotype_resolves_equals_bases() {
        let r = reference();
        let record = "chr1\t80\t.\tCA\tC,TA\t50\tPASS\t.\tGT\t0/1";
        let equals = "=".repeat(70);
        let reads = test_reads(&[("equals", 50, "70M", &equals, 60)]);
        assert_eq!(counts_with(&r, record, &reads, &haplotype()), (1, high([1, 0, 0])));
        assert_eq!(
            counts_with(&r, record, &reads, &PileupOptions::default()),
            (1, high([0, 0, 1]))
        );
    }

    /// An indel record without a pure insertion or deletion allele (`CT>GTT` of [`RECORDS`]) is
    /// counted under `haplotype`, and not under `length`.
    #[test]
    fn haplotype_counts_an_indel_record_without_a_tract() {
        let r = reference();
        let gtt = format!("{}GTT{}", &r[70..99], &r[101..140]);
        let reads =
            test_reads(&[("ref", 70, "70M", &r[70..140], 60), ("gtt", 70, "31M1I39M", &gtt, 60)]);
        let dir = TempDir::new().unwrap();
        let fixture = fixture(dir.path(), &RECORDS[1..2], &reads);
        let annotations = ReadAnnotationOptions::default();
        let measure = |options: &PileupOptions| {
            let sites = measure_sites(
                &fixture.inputs(),
                &["chr1"],
                options,
                Pass::Both(&annotations),
                "test",
            )
            .unwrap();
            let [site] = sites.as_slice() else { panic!("{sites:?}") };
            (site.counted, site.row.n_reads, site.row.counts)
        };
        assert_eq!(measure(&haplotype()), (true, 2, high([1, 1, 0])));
        assert_eq!(measure(&PileupOptions::default()), (false, 0, [[0; 3]; 3]));
    }

    /// A record whose window is longer than [`crate::haplotype_alleles::MAX_WINDOW`] is read by
    /// its length under `haplotype` too: `CA>C` at a run of 300 As.
    #[test]
    fn haplotype_falls_back_to_length_over_a_long_window() {
        let length = crate::haplotype_alleles::MAX_WINDOW as usize;
        let r = format!("{}{}{}", "CGTC".repeat(20), "A".repeat(length), "GCTG".repeat(20));
        let record = "chr1\t80\t.\tCA\tC\t50\tPASS\t.\tGT\t0/1";
        let deleted = format!("{}{}", &r[50..150], &r[151..420]);
        let reads = test_reads(&[
            ("ref", 50, "370M", &r[50..420], 60),
            ("del", 50, "100M1D269M", &deleted, 60),
        ]);
        let target = pileup_target(r.as_bytes(), 80, b"CA", &["C"], &haplotype()).unwrap();
        assert!(matches!(target.site.map(|site| site.kind), Some(SiteKind::Indel { .. })));
        let counts = counts_with(&r, record, &reads, &haplotype());
        assert_eq!(counts, (2, high([1, 1, 0])));
        assert_eq!(counts, counts_with(&r, record, &reads, &PileupOptions::default()));
    }

    /// SNP records are counted alike under both settings, `=` bases included (a mismatch).
    #[test]
    fn haplotype_leaves_snp_counts_unchanged() {
        let dir = TempDir::new().unwrap();
        let bases = bases_of(&SNP_READS);
        let mut reads = snp_reads(&SNP_READS, &bases);
        let equals = "=".repeat(70);
        reads.push(TestRead { bases: Some(&equals), ..read("equals", 90, "70M", 60) });
        let records = [RECORDS[2], "chr1\t128\t.\tCT\tCA,GT\t50\tPASS\t.\tGT\t1/2"];
        let fixture = fixture(dir.path(), &records, &reads);
        let rows = |options: &PileupOptions| {
            measure_pileup(&fixture.inputs(), &["chr1"], options).unwrap()
        };
        let length = rows(&PileupOptions::default());
        assert_eq!(length.len(), 2);
        assert_eq!(length[0].counts, [[1, 1, 2], [0, 0, 3], [0, 0, 2]]);
        assert_eq!(rows(&haplotype()), length);
    }

    /// A same-length ALT of an indel record is a candidate: in `A>T,AT` at 0-based 89, a read
    /// with a `T` there is ALT.
    #[test]
    fn haplotype_reads_a_same_length_alt_of_an_indel_record() {
        let r = reference();
        let record = "chr1\t90\t.\tA\tT,AT\t50\tPASS\t.\tGT\t1/2";
        let t = format!("{}T{}", &r[50..89], &r[90..120]);
        let reads = test_reads(&[("ref", 50, "70M", &r[50..120], 60), ("t", 50, "70M", &t, 60)]);
        let target = pileup_target(r.as_bytes(), 90, b"A", &["T", "AT"], &haplotype()).unwrap();
        assert_eq!(target.site.map(|site| site.kind), Some(SiteKind::Haplotype));
        assert_eq!(counts_with(&r, record, &reads, &haplotype()), (2, high([1, 1, 0])));
    }

    /// The counts of `record` (`pos`, `reference`, `alts`) on `contig` from `reads`, as its
    /// target with `options` reads them, and the target's site kind. Unlike [`counts_with`], it
    /// measures records [`measure_sites`] refuses (a REF past the contig's end) and settings
    /// that do not parse (`flank0`).
    fn target_counts(
        contig: &str,
        (pos, reference, alts): (u64, &[u8], &[&str]),
        reads: &[TestRead<'_>],
        options: &PileupOptions,
    ) -> (Option<SiteKind>, u64, AlleleCounts) {
        let dir = TempDir::new().unwrap();
        let bam = write_bam(dir.path(), "reads.bam", contig.len() as u64, reads);
        let mut reader = rust_htslib::bam::IndexedReader::from_path(&bam).unwrap();
        let target = pileup_target(contig.as_bytes(), pos, reference, alts, options).unwrap();
        let kind = target.site.as_ref().map(|site| site.kind.clone());
        let targets = [target];
        let measured = measure_targets(
            &mut reader,
            0,
            &targets,
            options,
            None,
            contig.as_bytes(),
            CLUSTER_GAP,
        )
        .unwrap();
        let [(accumulator, _)] = measured.as_slice() else { panic!("{measured:?}") };
        (kind, accumulator.n_reads, accumulator.counts)
    }

    /// The reader cannot read a record whose REF runs past the contig's end, nor any with a
    /// flank of 0: both fall back to the length site under `alleles=haplotype`, with its counts.
    #[rstest::rstest]
    #[case::ref_past_the_contig_end(true)]
    #[case::flank_0(false)]
    fn haplotype_falls_back_to_length_when_the_reader_cannot_read_the_record(
        #[case] past_the_end: bool,
    ) {
        let r = reference();
        // `CA>C` at the A10 run; or, on the contig cut after its fifth A, a deletion of one A
        // whose REF runs on past the cut.
        let (contig, flank) = if past_the_end { (&r[..85], FLANK) } else { (&r[..], 0) };
        let record: (u64, &[u8], &[&str]) =
            if past_the_end { (80, b"CAAAAAA", &["CAAAAA"]) } else { (80, b"CA", &["C"]) };
        assert!(
            HaplotypeAlleles::of_record(contig.as_bytes(), record.0, record.1, record.2, flank)
                .is_none()
        );
        let deleted = format!("{}{}", &r[50..85], &r[86..120]);
        let reads: Vec<TestRead<'_>> = if past_the_end {
            test_reads(&[("ref", 40, "45M", &r[40..85], 60)])
        } else {
            test_reads(&[
                ("ref", 50, "70M", &r[50..120], 60),
                ("del", 50, "35M1D34M", &deleted, 60),
            ])
        };
        let length = PileupOptions { flank, ..PileupOptions::default() };
        let haplotype = PileupOptions { alleles: PileupAlleles::Haplotype, ..length };
        let counts = target_counts(contig, record, &reads, &haplotype);
        assert!(matches!(counts.0, Some(SiteKind::Indel { .. })), "{counts:?}");
        // Past the end, no read is aligned at the last anchor; with a flank of 0, both count.
        let read = if past_the_end { (1, [[0; 3]; 3]) } else { (2, high([1, 1, 0])) };
        assert_eq!((counts.1, counts.2), read);
        assert_eq!(counts, target_counts(contig, record, &reads, &length));
    }

    /// A haplotype site counts the reads overlapping its anchors, flank-only reads too, up to
    /// one past [`MAX_READS`]: `C>CA` at the A10 run.
    #[test]
    fn haplotype_site_counts_reads_over_its_anchor_span() {
        let r = reference();
        let record = "chr1\t80\t.\tC\tCA\t50\tPASS\t.\tGT\t0/1";
        let alleles = HaplotypeAlleles::of_record(r.as_bytes(), 80, b"C", &["CA"], FLANK).unwrap();
        let (first, last) = alleles.anchors();
        let target = pileup_target(r.as_bytes(), 80, b"C", &["CA"], &haplotype()).unwrap();
        assert_eq!(
            target.site.map(|site| (site.kind, site.span)),
            Some((SiteKind::Haplotype, (first, last + 1)))
        );
        let (first, last) = (first as usize, last as usize);
        // Reads ending at, or starting from, each anchor overlap it; those beside them do not.
        let bounds = [
            ("before", first - 20, 20),
            ("at_first", first - 19, 20),
            ("at_last", last, 20),
            ("after", last + 1, 20),
        ];
        let cigars: Vec<String> = bounds.iter().map(|&(_, _, len)| format!("{len}M")).collect();
        let reads: Vec<TestRead<'_>> = bounds
            .iter()
            .zip(&cigars)
            .map(|(&(name, start, len), cigar)| TestRead {
                bases: Some(&r[start..start + len]),
                ..read(name, start as i64, cigar, 60)
            })
            .collect();
        assert_eq!(counts_with(&r, record, &reads, &haplotype()), (2, [[0; 3]; 3]));
        // Reads over the first anchor alone use up the cap before the ALT reads after them.
        let names: Vec<String> = (0..MAX_READS + 100).map(|i| format!("flank{i}")).collect();
        let alt = format!("{}A{}", &r[50..80], &r[80..120]);
        let mut reads: Vec<TestRead<'_>> = names
            .iter()
            .map(|name| TestRead {
                bases: Some(&r[first - 34..first + 1]),
                ..read(name, (first - 34) as i64, "35M", 60)
            })
            .collect();
        reads.extend(
            (0..10).map(|_| TestRead { bases: Some(&alt), ..read("alt", 50, "30M1I40M", 60) }),
        );
        let counts = counts_with(&r, record, &reads, &haplotype());
        assert_eq!(counts, (MAX_READS + 1, [[0; 3]; 3]));
    }

    /// A haplotype site's span is clipped to the contig, and a read free at the contig's end is
    /// read from its other anchor: `AAA` inserted after a C at 0-based 3, and at 0-based 167.
    #[rstest::rstest]
    #[case::contig_start(4, 0, "4M3I66M")]
    #[case::contig_end(168, 100, "68M3I2M")]
    fn haplotype_site_at_a_contig_end(#[case] pos: u64, #[case] start: usize, #[case] cigar: &str) {
        let r = reference();
        let at = pos as usize;
        assert_eq!(&r[at - 1..at], "C");
        let record = format!("chr1\t{pos}\t.\tC\tCAAA\t50\tPASS\t.\tGT\t0/1");
        let target = pileup_target(r.as_bytes(), pos, b"C", &["CAAA"], &haplotype()).unwrap();
        let (first, last) = HaplotypeAlleles::of_record(r.as_bytes(), pos, b"C", &["CAAA"], FLANK)
            .unwrap()
            .anchors();
        assert!(first < 0 || last >= r.len() as i64);
        let span = (first.max(0), (last + 1).min(r.len() as i64));
        assert_eq!(target.site.map(|site| site.span), Some(span));
        let end = start + 70;
        let bases = format!("{}AAA{}", &r[start..at], &r[at..end]);
        let reads = test_reads(&[("alt", start as i64, cigar, &bases, 60)]);
        assert_eq!(counts_with(&r, &record, &reads, &haplotype()), (1, high([0, 1, 0])));
    }
}
