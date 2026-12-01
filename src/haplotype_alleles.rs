//! The allele of a read, read by matching the read against every allele's haplotype over the
//! record's equivalence window, for the read annotations' allele sums (see
//! [`crate::read_annotations::MapqSums`]). GATK's `AS_RAW_MQ`, which those sums approximate,
//! assigns a read to an allele by comparing it with whole haplotypes; this does the same with an
//! exact match, then an edit distance, in place of the pair-HMM.
//!
//! - **Window.** Each sequence ALT, trimmed of the bases it shares with REF, is an event that can
//!   often be placed elsewhere without changing the haplotype (an indel in a repeat). Its *roll
//!   interval* is the reference span of all its placements. The window is the union of every
//!   ALT's roll interval and the REF span; a record whose window is longer than [`MAX_WINDOW`] is
//!   not read.
//! - **Haplotypes.** Each candidate allele (REF and every sequence ALT, called or not; `*` and
//!   symbolic alleles are not candidates) has one: its bases strictly between the anchors, which
//!   are `flank` bases outside the window on each side.
//! - **Read segment.** A read's bases strictly between the anchors are compared, however its
//!   aligner placed an indel among them. A read aligned (`M`, `=` or `X`) at both anchors is
//!   compared with each candidate's whole haplotype. A read that is not aligned at one anchor
//!   (its alignment ends, is soft-clipped, or has a deletion there) is *free* at that end: its
//!   bases from the other anchor on, soft-clipped ones included, are compared with as much of
//!   each haplotype as they cover. So a read ending two bases past a SNP is read, as
//!   HaplotypeCaller reads it, and a read ending inside a repeat is uninformative if its bases
//!   match more than one candidate's (it has more of the repeat than a shorter allele only if
//!   it matches a longer one alone). A read free at both ends, or with a reference skip (`N`)
//!   at or between the anchors, has no allele; so has one free at an end that does not reach
//!   the window from its anchor.
//! - **Assignment.** A read that matches exactly one candidate (a base below the base quality, or
//!   `N`, matches any base) has that allele, and one that matches several has none (it is
//!   uninformative). Otherwise, the candidate at the strictly smallest edit distance, if within
//!   [`MAX_EDIT_DISTANCE`], is its allele ([`NEAREST_ALLELE`]); otherwise it has none. At a free
//!   end, the distance is to the part of the haplotype the read reaches. [`ReadAllele`] keeps
//!   the candidates a read is tied between, and the genotype maps a single one to a sum.
//!
//! With unit costs, a read can be as near to two alleles where the pair-HMM would prefer one: in
//! `A>T,AT`, a read inserting `A` is one edit from both REF and `AT`, and has neither allele.

use rust_htslib::bam::record::Cigar;
use smallvec::SmallVec;

use crate::alleles::{is_sequence_allele, trim_alleles};

// `MAX_WINDOW`, `MAX_EDIT_DISTANCE` and `NEAREST_ALLELE` define what `alleles=haplotype` reads
// as a read's allele: changing one changes recorded evidence, and needs a new value of that
// setting (cf. `crate::read_pass::MAX_READS`).

/// The longest window (in reference bases) a record is read over: a record whose ALTs can be
/// placed across a longer span (a long repeat) has no allele sums.
pub const MAX_WINDOW: i64 = 300;

/// The largest edit distance at which a read is its nearest allele.
pub const MAX_EDIT_DISTANCE: usize = 2;

/// Whether a read matching no allele exactly is its nearest allele (see the module docs). Without
/// it, agreement with the gVCF's `AS_RAW_MQ` on HG002 30x indels was lower (see the feature
/// sources guide).
pub const NEAREST_ALLELE: bool = true;

/// Which allele sum a candidate allele's reads go to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sum {
    /// The reference allele's.
    Ref,
    /// The called alternate alleles'.
    Alt,
    /// Neither: an alternate allele the genotype does not call.
    Neither,
}

/// A read's allele among a record's candidates (see the module docs), by record allele index: 0
/// for REF, then each sequence ALT's 1-based index in the record's ALTs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadAllele {
    /// No allele can be read: the read has no bases, skips reference at or between the anchors,
    /// is free at both ends, or does not reach the window.
    NotRead,
    /// The candidates the read matches exactly (one or more; several are tied).
    Exact(SmallVec<[u32; 2]>),
    /// The candidates at the strictly smallest edit distance within [`MAX_EDIT_DISTANCE`], when
    /// it matches none exactly (one or more; several are tied).
    Nearest(SmallVec<[u32; 2]>),
    /// The read matches no candidate; `anchored` if it is aligned at both anchors (free at
    /// neither end).
    NoMatch {
        /// True if the read is free at neither end.
        anchored: bool,
    },
}

impl ReadAllele {
    /// The read annotations' sum the read goes to, where `called` tells which ALTs (by 1-based
    /// index) go to the ALT sum: for one candidate, exact or nearest, REF's sum for index 0, the
    /// ALT sum for a called ALT and neither for another; `None` for no candidate or a tie.
    pub fn sum(&self, called: impl Fn(u32) -> bool) -> Option<Sum> {
        match self {
            ReadAllele::Exact(candidates) | ReadAllele::Nearest(candidates) => {
                match candidates.as_slice() {
                    [0] => Some(Sum::Ref),
                    &[index] => Some(if called(index) { Sum::Alt } else { Sum::Neither }),
                    _ => None,
                }
            }
            ReadAllele::NotRead | ReadAllele::NoMatch { .. } => None,
        }
    }
}

/// The candidate alleles of a record over its equivalence window, for reading the allele of a
/// read (see the module docs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HaplotypeAlleles {
    /// The 0-based first anchor (`flank` bases before the window; may be negative).
    first: i64,
    /// The 0-based last anchor (`flank` bases after the window's last base).
    last: i64,
    /// The 0-based, half-open window.
    window: (i64, i64),
    /// Each candidate's bases over the window (upper case), and its record allele index (see
    /// [`ReadAllele`]): REF first, then the sequence ALTs in record order. The flank bases
    /// between the window and the anchors, the same in every candidate, are read from the contig
    /// when a read is compared, so that a wide flank is not copied into every candidate.
    haplotypes: Vec<(Vec<u8>, u32)>,
}

impl HaplotypeAlleles {
    /// The candidate alleles of a record at 1-based `pos` with `reference` and `alts`, read
    /// `flank` bases outside the window; or `None` if the record cannot be read: its window is
    /// longer than [`MAX_WINDOW`], the contig does not hold its REF, or `flank` is 0.
    pub fn of_record<S: AsRef<[u8]>>(
        contig: &[u8],
        pos: u64,
        reference: &[u8],
        alts: &[S],
        flank: u64,
    ) -> Option<HaplotypeAlleles> {
        let start = i64::try_from(pos.checked_sub(1)?).ok()?;
        let ref_end = start + reference.len() as i64;
        if ref_end > contig.len() as i64 {
            return None;
        }
        let sequence_alts = || {
            (1u32..)
                .zip(alts)
                .map(|(index, alt)| (index, alt.as_ref()))
                .filter(|(_, alt)| is_sequence_allele(alt) && !alt.eq_ignore_ascii_case(reference))
        };
        let (mut beg, mut end) = (start, ref_end);
        for (_, alt) in sequence_alts() {
            if end - beg > MAX_WINDOW {
                return None;
            }
            let (roll_beg, roll_end) = roll_interval(contig, start, reference, alt);
            (beg, end) = (beg.min(roll_beg), end.max(roll_end));
        }
        if end - beg > MAX_WINDOW {
            return None;
        }
        // A flank of at least 1 keeps the anchors outside the window (settings require one).
        let flank = i64::try_from(flank).ok().filter(|&flank| flank >= 1)?;
        let (first, last) = (beg - flank, end - 1 + flank);
        // The window holds the REF, and rolls stop at the contig's ends, so it is in the contig.
        let (before, after) =
            (&contig[beg as usize..start as usize], &contig[ref_end as usize..end as usize]);
        let haplotype = |allele: &[u8]| -> Vec<u8> {
            before.iter().chain(allele).chain(after).map(u8::to_ascii_uppercase).collect()
        };
        let mut haplotypes = vec![(haplotype(&contig[start as usize..ref_end as usize]), 0)];
        haplotypes.extend(sequence_alts().map(|(index, alt)| (haplotype(alt), index)));
        Some(HaplotypeAlleles { first, last, window: (beg, end), haplotypes })
    }

    /// The 0-based anchors (first, last): `flank` bases outside the window on each side (the
    /// first may be negative, and the last past the contig's end).
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "the pileup's haplotype alleles will read it")
    )]
    pub fn anchors(&self) -> (i64, i64) {
        (self.first, self.last)
    }

    /// The flank bases of `contig` strictly between each anchor and the window, cut at the
    /// contig's ends: a read cannot be aligned at an anchor past either end, so it is free there
    /// (see [`HaplotypeAlleles::assign`]), and is compared over the bases the contig has. So at
    /// an indel in a repeat that runs to an end of the contig, no read can tell the alleles
    /// apart.
    fn flanks<'a>(&self, contig: &'a [u8]) -> (&'a [u8], &'a [u8]) {
        let (beg, end) = self.window;
        let (lo, hi) = ((self.first + 1).max(0), self.last.min(contig.len() as i64));
        (&contig[lo as usize..beg as usize], &contig[end as usize..hi.max(end) as usize])
    }

    /// The allele of a read (see the module docs): [`ReadAllele::NotRead`] if it is aligned at
    /// neither anchor, skips reference at or between them, has no bases (SEQ `*`), or does not
    /// reach the window; else the candidates it matches exactly, else those it is nearest to,
    /// else none. `bases` are the read's bases with any `=` resolved against `contig`, the
    /// record's contig; a base below `min_base_quality`, or `N`, matches any.
    pub fn classify(
        &self,
        record: &rust_htslib::bam::Record,
        bases: &[u8],
        cigar: &[Cigar],
        contig: &[u8],
        min_base_quality: u8,
    ) -> ReadAllele {
        self.classify_with(record, bases, cigar, contig, min_base_quality, NEAREST_ALLELE)
    }

    /// [`HaplotypeAlleles::classify`], reading the nearest allele of a read matching none
    /// exactly only with `nearest`.
    fn classify_with(
        &self,
        record: &rust_htslib::bam::Record,
        bases: &[u8],
        cigar: &[Cigar],
        contig: &[u8],
        min_base_quality: u8,
        nearest: bool,
    ) -> ReadAllele {
        if bases.is_empty() {
            return ReadAllele::NotRead;
        }
        let Some(Segment { query: segment, span, free_left, free_right }) =
            Segment::between(cigar, record.pos(), self.first, self.last)
        else {
            return ReadAllele::NotRead;
        };
        if free_left && free_right {
            return ReadAllele::NotRead;
        }
        // A read that stops in the flank beside its anchor has the bases every candidate has.
        let (window_beg, window_end) = self.window;
        if (free_left && span.0 >= window_end) || (free_right && span.1 <= window_beg) {
            return ReadAllele::NotRead;
        }
        let qualities = record.qual();
        let Some(read) = bases.get(segment.clone()) else {
            return ReadAllele::NotRead;
        };
        // A missing quality string is stored as 0xff, and does not make a base match any.
        let wild: SmallVec<[bool; 128]> = segment
            .zip(read)
            .map(|(query, &base)| {
                let quality = qualities.get(query).copied().unwrap_or(0xff);
                base.eq_ignore_ascii_case(&b'N') || (quality < min_base_quality && quality != 0xff)
            })
            .collect();
        let flanks = self.flanks(contig);
        let index = |positions: Positions| -> SmallVec<[u32; 2]> {
            positions.iter().map(|&position| self.haplotypes[position].1).collect()
        };
        match self.assign(read, &wild, flanks, nearest, (free_left, free_right)) {
            Assignment::Exact(positions) => ReadAllele::Exact(index(positions)),
            Assignment::Nearest(positions) => ReadAllele::Nearest(index(positions)),
            Assignment::None => ReadAllele::NoMatch { anchored: !(free_left || free_right) },
        }
    }

    /// The candidates a read segment `read` is, by their positions in the candidates, where
    /// `wild` marks the bases that match any, and each candidate is its bases over the window
    /// between the `flanks` (see [`HaplotypeAlleles::flanks`]): every one it matches exactly;
    /// else, with `nearest`, every one at the smallest edit distance within
    /// [`MAX_EDIT_DISTANCE`]; else none.
    ///
    /// The read is `free` at its left or right end (not both) if it is not aligned at that
    /// anchor. It is then lined up with each candidate at its other end, and compared over the
    /// bases the two share: it matches a candidate exactly if one is a prefix (suffix, at a free
    /// left end) of the other, and its edit distance is the smallest to any such part of the
    /// candidate.
    fn assign(
        &self,
        read: &[u8],
        wild: &[bool],
        (left, right): (&[u8], &[u8]),
        nearest: bool,
        (free_left, free_right): (bool, bool),
    ) -> Assignment {
        // Whether the read's bases from `at` on (up to `end`, backwards) are `bases`, as far as
        // both reach.
        let same =
            |(base, wild): (&u8, &bool), other: &u8| *wild || base.eq_ignore_ascii_case(other);
        let from = |at: usize, bases: &[u8]| {
            let at = at.min(read.len());
            read[at..].iter().zip(&wild[at..]).zip(bases).all(|(read, base)| same(read, base))
        };
        let back_from = |end: usize, bases: &[u8]| {
            let read = read[..end].iter().zip(&wild[..end]).rev();
            read.zip(bases.iter().rev()).all(|(read, base)| same(read, base))
        };
        let matches = |haplotype: &[u8]| {
            let (window, length) = (left.len() + haplotype.len(), read.len());
            if free_left {
                back_from(length, right)
                    && back_from(length.saturating_sub(right.len()), haplotype)
                    && back_from(length.saturating_sub(right.len() + haplotype.len()), left)
            } else {
                (free_right || length == window + right.len())
                    && from(0, left)
                    && from(left.len(), haplotype)
                    && from(window, right)
            }
        };
        let exact: Positions = self
            .haplotypes
            .iter()
            .enumerate()
            .filter(|(_, (haplotype, _))| matches(haplotype))
            .map(|(position, _)| position)
            .collect();
        // A read matching several exactly is tied between them, and is not compared further.
        if !exact.is_empty() {
            return Assignment::Exact(exact);
        }
        if !nearest {
            return Assignment::None;
        }
        // A read free at its left end is compared from its right end backwards.
        let reversed: Option<(Vec<u8>, Vec<bool>)> = free_left
            .then(|| (read.iter().rev().copied().collect(), wild.iter().rev().copied().collect()));
        let (read, wild) = reversed
            .as_ref()
            .map_or((read, wild), |(read, wild)| (read.as_slice(), wild.as_slice()));
        let mut best: Option<usize> = None;
        let mut nearest = Positions::new();
        let mut whole = Vec::new();
        for (candidate, (haplotype, _)) in self.haplotypes.iter().enumerate() {
            whole.clear();
            whole.extend(left.iter().chain(haplotype).chain(right).map(u8::to_ascii_uppercase));
            if free_left {
                whole.reverse();
            }
            let Some(distance) = edit_distance_within(read, wild, &whole, free_left || free_right)
            else {
                continue;
            };
            match best {
                Some(smallest) if distance > smallest => {}
                Some(smallest) if distance == smallest => nearest.push(candidate),
                _ => {
                    best = Some(distance);
                    nearest.clear();
                    nearest.push(candidate);
                }
            }
        }
        if nearest.is_empty() { Assignment::None } else { Assignment::Nearest(nearest) }
    }

    /// The single candidate (by position) [`HaplotypeAlleles::assign`] gives a read segment, or
    /// `None` if it gives none or several.
    #[cfg(test)]
    fn assigned(
        &self,
        read: &[u8],
        wild: &[bool],
        flanks: (&[u8], &[u8]),
        nearest: bool,
        free: (bool, bool),
    ) -> Option<usize> {
        match self.assign(read, wild, flanks, nearest, free) {
            Assignment::Exact(positions) | Assignment::Nearest(positions) => {
                match positions.as_slice() {
                    &[position] => Some(position),
                    _ => None,
                }
            }
            Assignment::None => None,
        }
    }
}

/// Positions in [`HaplotypeAlleles`]'s candidates, which are not record allele indices (see
/// [`ReadAllele`]): `*`, symbolic and REF-equal ALTs are not candidates.
type Positions = SmallVec<[usize; 2]>;

/// The candidates a read segment is, by position (see [`HaplotypeAlleles::assign`]), which
/// [`HaplotypeAlleles::classify`] reads as a [`ReadAllele`] by record allele index.
enum Assignment {
    /// The candidates it matches exactly (one or more).
    Exact(Positions),
    /// The candidates at the smallest edit distance within [`MAX_EDIT_DISTANCE`] (one or more).
    Nearest(Positions),
    /// No candidate.
    None,
}

/// The part of a read between the anchors of a record's candidate alleles.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Segment {
    /// The query range of the read's bases strictly between the anchors: those aligned or
    /// inserted there and, where the alignment ends there, the soft-clipped bases beyond it.
    query: std::ops::Range<usize>,
    /// The 0-based, half-open reference span of those bases: of the aligned ones, extended by
    /// the soft-clipped ones as if they were aligned without a gap, and by the base on either
    /// side of any inserted ones.
    span: (i64, i64),
    /// True if the read is not aligned (`M`, `=` or `X`) at the first anchor.
    free_left: bool,
    /// True if the read is not aligned at the last anchor.
    free_right: bool,
}

impl Segment {
    /// The segment of a read aligned from 0-based `start` with `cigar` between the 0-based
    /// anchors `first` and `last`, or `None` if the read skips reference (`N`) at or between the
    /// anchors (a skip, unlike a deletion, is no allele), or has no base between them (unless it
    /// is aligned at both, and deletes every base between).
    fn between(
        cigar: &[rust_htslib::bam::record::Cigar],
        start: i64,
        first: i64,
        last: i64,
    ) -> Option<Segment> {
        use rust_htslib::bam::record::Cigar;
        let (mut reference, mut query) = (start, 0usize);
        let mut range: Option<(usize, usize)> = None;
        let mut span = (i64::MAX, i64::MIN);
        let (mut free_left, mut free_right) = (true, true);
        // Takes in the query bases `from..to`, which follow those taken in so far.
        let mut take = |from: usize, to: usize| {
            range = Some((range.map_or(from, |(begin, _)| begin), to));
        };
        for op in cigar {
            // Whether bases the operation adds here (inserted or clipped) lie between the anchors.
            let inside = first < reference && reference <= last;
            match *op {
                Cigar::Match(len) | Cigar::Equal(len) | Cigar::Diff(len) => {
                    let op_end = reference + i64::from(len);
                    if (reference..op_end).contains(&first) {
                        free_left = false;
                    }
                    // The bases of the operation after the first anchor and before the last.
                    let from = (first + 1).max(reference);
                    let to = last.min(op_end);
                    if from <= to && !(free_left && from == to) {
                        take(
                            query + (from - reference) as usize,
                            query + (to - reference) as usize,
                        );
                    }
                    if from < to {
                        span = (span.0.min(from), span.1.max(to));
                    }
                    if (reference..op_end).contains(&last) {
                        free_right = false;
                        break;
                    }
                    reference = op_end;
                    query += len as usize;
                }
                Cigar::Ins(len) => {
                    if inside {
                        take(query, query + len as usize);
                        // Inserted bases lie beside the bases on either side of them.
                        span = (span.0.min(reference - 1), span.1.max(reference + 1));
                    }
                    query += len as usize;
                }
                Cigar::SoftClip(len) => {
                    if inside {
                        take(query, query + len as usize);
                        // Before the alignment, the clipped bases end where it starts.
                        let clipped = i64::from(len);
                        let (beg, end) = if reference == start {
                            (reference - clipped, reference)
                        } else {
                            (reference, reference + clipped)
                        };
                        span = (span.0.min(beg), span.1.max(end));
                    }
                    query += len as usize;
                }
                Cigar::Del(len) => reference += i64::from(len),
                Cigar::RefSkip(len) => {
                    if reference <= last && reference + i64::from(len) > first {
                        return None;
                    }
                    reference += i64::from(len);
                }
                Cigar::HardClip(_) | Cigar::Pad(_) => {}
            }
            if reference > last {
                break;
            }
        }
        range
            .filter(|(begin, end)| begin < end || !(free_left || free_right))
            .map(|(begin, end)| Segment { query: begin..end, span, free_left, free_right })
    }
}

/// The 0-based, half-open reference span over which the event of `alt` (trimmed of the bases it
/// shares with `reference`, the REF of a record at 0-based `start`) can be placed without
/// changing the haplotype: from its leftmost placement's start to its rightmost's end. An
/// insertion's placements are the points it is inserted before. A single substituted base
/// cannot move; an MNP is a complex allele, as long as the reference. A complex allele's length
/// change can be written at either edge of its substitutions (e.g. `CA>GAA` as `C>G` and an `A`
/// inserted anywhere in the A run after it), and its inserted and deleted bases can be written
/// as separate gaps, as can any of the first or last of them (e.g. `CTTTT>AAAA` after an A run
/// as some of its As inserted in the run, and so the three As of `CTTTT>AAAG`, or of
/// `CTTT>AAAG`), so its interval extends as far as any of those rolls from either edge. The
/// scan stops past [`MAX_WINDOW`] bases (the record is then not read).
fn roll_interval(contig: &[u8], start: i64, reference: &[u8], alt: &[u8]) -> (i64, i64) {
    let (offset, deleted, inserted) = trim_alleles(reference, alt);
    let at = start + offset as i64;
    let deleted_end = at + deleted.len() as i64;
    // A single substituted base cannot move.
    if deleted.len() == 1 && inserted.len() == 1 {
        return (at, deleted_end);
    }
    let same = |position: i64, unit: &[u8], phase: usize| {
        usize::try_from(position)
            .ok()
            .and_then(|position| contig.get(position))
            .is_some_and(|base| base.eq_ignore_ascii_case(&unit[phase]))
    };
    // How far `unit`, as a gap at the event's left (right) edge, rolls left (right).
    let roll_left = |unit: &[u8]| {
        let mut left = 0;
        while left <= MAX_WINDOW
            && same(at - left - 1, unit, unit.len() - 1 - left as usize % unit.len())
        {
            left += 1;
        }
        left
    };
    let roll_right = |unit: &[u8]| {
        let mut right = 0;
        while right <= MAX_WINDOW && same(deleted_end + right, unit, right as usize % unit.len()) {
            right += 1;
        }
        right
    };
    // A pure insertion or deletion rolls whole.
    if inserted.is_empty() || deleted.is_empty() {
        let unit = if deleted.is_empty() { inserted } else { deleted };
        return (at - roll_left(unit), deleted_end + roll_right(unit));
    }
    // A complex allele's inserted and deleted bases can each be written as gaps of their own,
    // and so can any of the first (last) of them, at the left (right) edge of the event: those
    // of its length change, among them.
    let (mut left, mut right) = (0, 0);
    for unit in [inserted, deleted] {
        for gap in 1..=unit.len() {
            left = left.max(roll_left(&unit[..gap]));
            right = right.max(roll_right(&unit[unit.len() - gap..]));
        }
    }
    (at - left, deleted_end + right)
}

/// The edit distance (unit-cost substitutions, insertions and deletions) between a read segment
/// `read` and a `haplotype`, where a read base marked `wild` matches any base, or `None` if it is
/// more than [`MAX_EDIT_DISTANCE`]. With `free_end`, the two start together and either may stop
/// before the other: the distance is the smallest between the whole read and a prefix of the
/// haplotype, or a prefix of the read and the whole haplotype. Only the band of the dynamic
/// programme within the bound of the diagonal is computed.
fn edit_distance_within(
    read: &[u8],
    wild: &[bool],
    haplotype: &[u8],
    free_end: bool,
) -> Option<usize> {
    const BOUND: usize = MAX_EDIT_DISTANCE;
    const WIDTH: usize = 2 * BOUND + 1;
    const OVER: usize = BOUND + 1;
    let (mut n, mut m) = (read.len(), haplotype.len());
    // With a free end, the longer of the two is cut where the other cannot reach within the
    // bound; one that was cut is not used up at its last base.
    let (read_ends, haplotype_ends) = (n <= m + BOUND, m <= n + BOUND);
    if free_end {
        (n, m) = (n.min(m + BOUND), m.min(n + BOUND));
    } else if n.abs_diff(m) > BOUND {
        return None;
    }
    // The smallest distance, so far, at which the haplotype is used up (with a free end).
    let mut best = OVER;
    // `row[d]` is the distance between the read's first `i` bases and the haplotype's first
    // `i + d - BOUND` (capped at OVER), for the current row `i`.
    let column = |i: usize, d: usize| (i + d).checked_sub(BOUND).filter(|&j| j <= m);
    let mut row = [OVER; WIDTH];
    for (d, cell) in row.iter_mut().enumerate() {
        if let Some(j) = column(0, d) {
            *cell = j.min(OVER);
        }
    }
    let at_haplotype_end = |i: usize, row: &[usize; WIDTH]| {
        (m + BOUND).checked_sub(i).filter(|&d| d < WIDTH).map_or(OVER, |d| row[d])
    };
    if free_end && haplotype_ends {
        best = best.min(at_haplotype_end(0, &row));
    }
    for i in 1..=n {
        let mut next = [OVER; WIDTH];
        for d in 0..WIDTH {
            let Some(j) = column(i, d) else { continue };
            next[d] = if j == 0 {
                i.min(OVER)
            } else {
                let matches = wild[i - 1] || read[i - 1].eq_ignore_ascii_case(&haplotype[j - 1]);
                let diagonal = row[d] + usize::from(!matches);
                let up = row.get(d + 1).map_or(OVER, |&cell| cell + 1);
                let left = d.checked_sub(1).map_or(OVER, |left| next[left] + 1);
                diagonal.min(up).min(left).min(OVER)
            };
        }
        if free_end && haplotype_ends {
            best = best.min(at_haplotype_end(i, &next));
        }
        if next.iter().all(|&cell| cell >= OVER) {
            return Some(best).filter(|&distance| distance <= BOUND);
        }
        row = next;
    }
    if !free_end {
        best = row[m + BOUND - n];
    } else if read_ends {
        let valid = (0..WIDTH).filter(|&d| column(n, d).is_some()).map(|d| row[d]);
        best = best.min(valid.min().unwrap_or(OVER));
    }
    Some(best).filter(|&distance| distance <= BOUND)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::vcf_source::counts_allele;

    /// The alleles of a record on `contig` given as `REF>ALT1,ALT2`.
    fn alleles(contig: &str, pos: u64, record: &str, flank: u64) -> HaplotypeAlleles {
        let (reference, alts) = record.split_once('>').unwrap();
        let alts: Vec<&str> = alts.split(',').collect();
        HaplotypeAlleles::of_record(contig.as_bytes(), pos, reference.as_bytes(), &alts, flank)
            .unwrap()
    }

    /// The candidate a read segment of `read` (no wildcards) on `contig`, aligned at both anchors,
    /// is assigned.
    fn assigned(
        alleles: &HaplotypeAlleles,
        contig: &str,
        read: &str,
        nearest: bool,
    ) -> Option<usize> {
        assigned_free(alleles, contig, read, nearest, (false, false))
    }

    /// [`assigned`] for a read `free` at its left or right end.
    fn assigned_free(
        alleles: &HaplotypeAlleles,
        contig: &str,
        read: &str,
        nearest: bool,
        free: (bool, bool),
    ) -> Option<usize> {
        let flanks = alleles.flanks(contig.as_bytes());
        alleles.assigned(read.as_bytes(), &vec![false; read.len()], flanks, nearest, free)
    }

    /// A candidate's bases strictly between the anchors, its flank bases included.
    fn whole(alleles: &HaplotypeAlleles, contig: &str, index: usize) -> String {
        let (left, right) = alleles.flanks(contig.as_bytes());
        let bases: Vec<u8> =
            left.iter().chain(&alleles.haplotypes[index].0).chain(right).copied().collect();
        String::from_utf8(bases).unwrap()
    }

    #[rstest]
    // A deletion of one A from C A4 G: placements from the first A to the last.
    #[case::deletion_in_a_run("CAAAAG", 1, "CA", "C", (1, 5))]
    // An insertion of A: the points before each A and before the G.
    #[case::insertion_in_a_run("CAAAAG", 1, "C", "CA", (1, 5))]
    // A SNP and an MNP cannot move.
    #[case::snp("CAGTG", 3, "G", "T", (2, 3))]
    // An MNP is read as a complex allele: here the inserted TC can also be written before the C
    // as CT, or after the T as CT.
    #[case::mnp("CAGTG", 2, "AG", "TC", (0, 4))]
    #[case::mnp_between_other_bases("CAGCC", 2, "AG", "TT", (1, 3))]
    // A complex allele as long as the reference, of which some bases can move as gaps.
    #[case::complex_balanced_gaps("GAAAACTTTGGG", 6, "CTTT", "AAAG", (1, 12))]
    // A dinucleotide deletion in a GT run.
    #[case::dinucleotide("AGTGTGTC", 1, "AGT", "A", (1, 7))]
    // An insertion of CA before a C, with no tract: it can also be placed after the C, as AC.
    #[case::insertion_before_a_base("TGCTT", 2, "G", "GCA", (2, 3))]
    // A complex allele whose length change can move: CA>GAA is a G for the C and an inserted A.
    #[case::complex("TCAAT", 2, "CA", "GAA", (1, 4))]
    // A complex allele whose inserted As can be written as a gap in the A run before it.
    #[case::complex_gaps("GAAAACTTTTGGG", 6, "CTTTT", "AAAA", (1, 10))]
    // A complex allele of which only some inserted bases can move: the three As of AAAG into the
    // A run before it, and its G into the G run after it.
    #[case::complex_partial_gaps("GAAAACTTTTGGG", 6, "CTTTT", "AAAG", (1, 13))]
    // Some deleted bases can move too: the As of AAAG>CTT are deleted anywhere in the A run.
    // (The inserted CTT before a C can also be written after it, as TTC.)
    #[case::complex_partial_deletion("GAAAAAAAGCC", 6, "AAAG", "CTT", (1, 10))]
    fn roll_intervals(
        #[case] contig: &str,
        #[case] pos: i64,
        #[case] reference: &str,
        #[case] alt: &str,
        #[case] expected: (i64, i64),
    ) {
        let interval =
            roll_interval(contig.as_bytes(), pos - 1, reference.as_bytes(), alt.as_bytes());
        assert_eq!(interval, expected);
    }

    /// The window is the union of the ALTs' roll intervals and the REF span, and is capped.
    #[test]
    fn windows_take_in_every_alt_and_are_capped() {
        // CAAAAGT>CAAAGT,CAAAA over C A4 (GT)6: the A deletion's run and the GT deletion's.
        let contig = format!("{}CAAAA{}{}", "CGTC".repeat(5), "GT".repeat(6), "CATG".repeat(5));
        // The A run is [21, 25), the GT run [25, 37): the window is [20, 37).
        let both = alleles(&contig, 21, "CAAAAGT>CAAAGT,CAAAA", 1);
        assert_eq!(both.anchors(), (19, 37));
        assert_eq!(both.haplotypes.len(), 3);
        // A run of MAX_WINDOW As: the window (the padding C and the run) is one base too long.
        let long = format!("C{}G", "A".repeat(MAX_WINDOW as usize));
        let record = HaplotypeAlleles::of_record(long.as_bytes(), 1, b"CA", &["C"], 5);
        assert!(record.is_none());
        let fits = format!("C{}G", "A".repeat(MAX_WINDOW as usize - 1));
        assert!(HaplotypeAlleles::of_record(fits.as_bytes(), 1, b"CA", &["C"], 5).is_some());
        // A flank of 0 would put the anchors inside the window.
        assert!(HaplotypeAlleles::of_record(b"CAGTG", 3, b"G", &["T"], 0).is_none());
    }

    /// `*` and symbolic alleles are not candidates; called ALTs go to the ALT sum.
    #[test]
    fn candidates_are_the_sequence_alleles() {
        let contig = "CGTCAGTCCGTC";
        let record = alleles(contig, 6, "G>T,*,<NON_REF>,C", 2);
        // Each candidate is held by its index in the record: the C is the fourth ALT.
        let indices: Vec<u32> = record.haplotypes.iter().map(|(_, index)| *index).collect();
        assert_eq!(indices, [0, 1, 4]);
        let called = |index: u32| [1, 2].contains(&index);
        let sums: Vec<Option<Sum>> = indices
            .iter()
            .map(|&index| ReadAllele::Exact(smallvec::smallvec![index]).sum(called))
            .collect();
        assert_eq!(sums, [Some(Sum::Ref), Some(Sum::Alt), Some(Sum::Neither)]);
        let bases: Vec<String> = (0..3).map(|index| whole(&record, contig, index)).collect();
        // Strictly between the anchors (two bases out), one base on each side of the SNP.
        assert_eq!(bases, ["AGT", "ATT", "ACT"]);
        // Only the window is held for each candidate.
        let windows: Vec<&[u8]> = record.haplotypes.iter().map(|(h, _)| h.as_slice()).collect();
        assert_eq!(windows, [b"G".as_slice(), b"T", b"C"]);
    }

    #[test]
    fn exact_matches_win_and_double_matches_are_uninformative() {
        let contig = "CGTCAAAAGTCC";
        // A>AT,AG over C A4 G with a flank of 1: the anchors abut the window, and the haplotypes
        // are the window alone.
        let record = alleles(contig, 5, "A>AT,AG", 1);
        let haplotype = |index: usize| whole(&record, contig, index);
        assert_eq!(haplotype(1).len(), haplotype(0).len() + 1);
        for (index, _) in record.haplotypes.iter().enumerate() {
            assert_eq!(assigned(&record, contig, &haplotype(index), true), Some(index));
        }
        // A wildcard for the inserted base matches AT and AG.
        let read = haplotype(1);
        let mut wild = vec![false; read.len()];
        let inserted = read.find('T').unwrap();
        wild[inserted] = true;
        let flanks = record.flanks(contig.as_bytes());
        assert_eq!(record.assigned(read.as_bytes(), &wild, flanks, true, (false, false)), None);
    }

    /// The nearest allele within two edits, strictly nearer than the others.
    #[test]
    fn a_read_matching_nothing_is_its_strictly_nearest_allele() {
        let contig = "GCGTCAAAAAGTCCATG";
        // CA>C over the A5 run: REF and the one-A deletion.
        let record = alleles(contig, 5, "CA>C", 2);
        let (reference, deletion) = (whole(&record, contig, 0), whole(&record, contig, 1));
        // A sequencing error in a flank base of a deletion read: one edit from it, two from REF.
        let mut error = deletion.clone().into_bytes();
        error[0] = b'A';
        let error = String::from_utf8(error).unwrap();
        assert_eq!(assigned(&record, contig, &error, true), Some(1));
        assert_eq!(assigned(&record, contig, &error, false), None);
        // Two As deleted (stutter): one edit from the deletion, two from REF.
        let stutter = deletion.replacen("AAAA", "AAA", 1);
        assert_eq!(assigned(&record, contig, &stutter, true), Some(1));
        // An A inserted: one edit from REF, two from the deletion.
        let insertion = reference.replacen("AAAAA", "AAAAAA", 1);
        assert_eq!(assigned(&record, contig, &insertion, true), Some(0));
        // More than two edits from every allele.
        let far = reference.replacen("AAAAA", "TTTTT", 1);
        assert_eq!(assigned(&record, contig, &far, true), None);
        // A>T,AT: a read inserting A is one edit from REF and from AT, and has neither.
        let contig = "CGTCAAAAAGTCCATG";
        let record = alleles(contig, 5, "A>T,AT", 2);
        let inserted_a = whole(&record, contig, 0).replacen('A', "AA", 1);
        assert_eq!(assigned(&record, contig, &inserted_a, true), None);
    }

    /// A read free at one end is compared over the bases it has: one ending inside a repeat
    /// with no more of it than the shorter allele has matches both, and one with more of it, or
    /// that reaches past it, matches one.
    #[test]
    fn a_read_free_at_one_end_is_compared_over_its_bases() {
        let contig = "GCGTCAAAAAGTCCATG";
        // CA>C over the A5 run (0-based 5 to 9), with a flank of 3: the haplotypes are
        // GT CAAAAA GT and GT CAAAA GT.
        let record = alleles(contig, 5, "CA>C", 3);
        let (reference, deletion) = (whole(&record, contig, 0), whole(&record, contig, 1));
        assert_eq!((reference.as_str(), deletion.as_str()), ("GTCAAAAAGT", "GTCAAAAGT"));
        let (left, right) = ((true, false), (false, true));
        for nearest in [false, true] {
            let free = |read: &str, free| assigned_free(&record, contig, read, nearest, free);
            // Ending inside the run, or at its fourth A: a prefix of both.
            assert_eq!(free("GTCAAA", right), None);
            assert_eq!(free("GTCAAAA", right), None);
            // Five As are the reference's; four and the G after the run are the deletion's.
            assert_eq!(free("GTCAAAAA", right), Some(0));
            assert_eq!(free("GTCAAAAG", right), Some(1));
            // From the right anchor: starting inside the run, a suffix of both.
            assert_eq!(free("AAAGT", left), None);
            assert_eq!(free("AAAAGT", left), None);
            // The C before four As is the deletion's, and a fifth A the reference's.
            assert_eq!(free("CAAAAGT", left), Some(1));
            assert_eq!(free("AAAAAGT", left), Some(0));
            // Not reaching the window from the anchor, the read has no allele, as it would have
            // the reference's bases even if the reference were the only candidate.
            assert_eq!(free("GT", right), None);
            assert_eq!(free("GT", left), None);
            // Soft-clipped bases past the far anchor are not compared.
            assert_eq!(free("GTCAAAAGTCCA", right), Some(1));
            assert_eq!(free("TTGCGTCAAAAAGT", left), Some(0));
        }
        // A sequencing error in the flank: the deletion's read is one edit from it, and two from
        // the reference; without the nearest-allele step it has no allele.
        assert_eq!(assigned_free(&record, contig, "TTCAAAAG", true, right), Some(1));
        assert_eq!(assigned_free(&record, contig, "TTCAAAAG", false, right), None);
        assert_eq!(assigned_free(&record, contig, "CAAAAGA", true, left), Some(1));
        // An error in a read ending inside the run leaves it as near to both.
        assert_eq!(assigned_free(&record, contig, "TTCAAA", true, right), None);
        assert_eq!(assigned_free(&record, contig, "AAAGA", true, left), None);
        // A SNP read from its first base, or to it.
        let contig = "CGTCAGTCCGTC";
        let snp = alleles(contig, 6, "G>T", 3);
        assert_eq!(whole(&snp, contig, 0), "CAGTC");
        assert_eq!(assigned_free(&snp, contig, "TTC", false, left), Some(1));
        assert_eq!(assigned_free(&snp, contig, "CAG", false, right), Some(0));
        assert_eq!(assigned_free(&snp, contig, "TC", false, left), None);
        // Another base at the SNP is as near to both alleles.
        assert_eq!(assigned_free(&snp, contig, "CTC", true, left), None);
    }

    /// The sum of a read at 0-based `pos` with `cigar` and `bases` (every base of quality 30),
    /// with the `called` ALTs.
    fn sum_of_read(
        alleles: &HaplotypeAlleles,
        called: &[u32],
        contig: &str,
        pos: i64,
        cigar: &str,
        bases: &str,
    ) -> Option<Sum> {
        let cigar = rust_htslib::bam::record::CigarString::try_from(cigar).unwrap();
        let mut record = rust_htslib::bam::Record::new();
        record.set(b"read", Some(&cigar), bases.as_bytes(), &vec![30; bases.len()]);
        record.set_pos(pos);
        alleles
            .classify(&record, bases.as_bytes(), &cigar, contig.as_bytes(), 10)
            .sum(|index| called.contains(&index))
    }

    /// A read free at one end has an allele only if it reaches the window from its anchor, by
    /// where its bases lie on the reference, not by how many they are: a deletion in the flank
    /// leaves it fewer bases, and an insertion more.
    #[test]
    fn a_read_free_at_one_end_must_reach_the_window() {
        // A>G at 0-based 5 with a flank of 5: the anchors are the first and last bases.
        let contig = "CGTACATTTTC";
        let snp = alleles(contig, 6, "A>G", 5);
        let only_reference = alleles(contig, 6, "A>*", 5);
        assert_eq!(only_reference.haplotypes.len(), 1);
        for (record, called) in [(&snp, &[1][..]), (&only_reference, &[][..])] {
            let sum = |pos: i64, cigar: &str, bases: &str| {
                sum_of_read(record, called, contig, pos, cigar, bases)
            };
            // Ending, or starting, in the flank: the bases every candidate has.
            assert_eq!(sum(0, "5M", "CGTAC"), None);
            assert_eq!(sum(6, "5M", "TTTTC"), None);
            // Two bases inserted in the flank: six bases after the anchor, none in the window.
            assert_eq!(sum(0, "2M2I3M", "CGGGTAC"), None);
            assert_eq!(sum(6, "3M2I2M", "TTTGGTC"), None);
            // The reference's base at the SNP.
            assert_eq!(sum(0, "6M", "CGTACA"), Some(Sum::Ref));
            assert_eq!(sum(5, "6M", "ATTTTC"), Some(Sum::Ref));
            // A base deleted in the flank: four bases after the anchor, the last in the window.
            assert_eq!(sum(0, "1M1D4M", "CTACA"), Some(Sum::Ref));
        }
        // A T deleted in the other flank: with the reference as the only candidate the read is
        // its, but beside the SNP its A is as near to the alternate's fourth T, misread.
        assert_eq!(sum_of_read(&only_reference, &[], contig, 5, "4M1D1M", "ATTTC"), Some(Sum::Ref));
        assert_eq!(sum_of_read(&snp, &[1], contig, 5, "4M1D1M", "ATTTC"), None);
        // The same reads with the alternate base, one of them one edit from it.
        assert_eq!(sum_of_read(&snp, &[1], contig, 0, "6M", "CGTACG"), Some(Sum::Alt));
        assert_eq!(sum_of_read(&snp, &[1], contig, 0, "1M1D4M", "CTACG"), Some(Sum::Alt));
        // An insertion at the window's edge reaches it, and one in the flank does not: G>AAAG
        // at 0-based 3 with a flank of 3, by reads that end, or start, with the inserted bases.
        let contig = "CCCGTTT";
        let insertion = alleles(contig, 4, "G>AAAG", 3);
        assert_eq!(sum_of_read(&insertion, &[1], contig, 0, "3M3I", "CCCAAA"), Some(Sum::Alt));
        assert_eq!(sum_of_read(&insertion, &[1], contig, 0, "2M3I", "CCAAA"), None);
        assert_eq!(sum_of_read(&insertion, &[1], contig, 4, "3I3M", "AAGTTT"), Some(Sum::Alt));
        assert_eq!(sum_of_read(&insertion, &[1], contig, 4, "1M3I2M", "TAAGTT"), None);
        let contig = "CGTACATTTTC";
        // Reaching the window by a soft-clipped base.
        assert_eq!(sum_of_read(&snp, &[1], contig, 0, "5M1S", "CGTACG"), Some(Sum::Alt));
        assert_eq!(sum_of_read(&snp, &[1], contig, 6, "1S5M", "GTTTTC"), Some(Sum::Alt));
    }

    /// A base that matches any does so in a read free at its left end too, for the exact match
    /// and for the edit distance.
    #[test]
    fn wildcards_match_any_base_from_the_right_anchor() {
        let contig = "GCGTCAAAAAGTCCATG";
        let record = alleles(contig, 5, "CA>C", 3);
        let flanks = record.flanks(contig.as_bytes());
        let free_left = (true, false);
        let wild_first = |length: usize| {
            let mut wild = vec![false; length];
            wild[0] = true;
            wild
        };
        // T AAAA GT: the T is neither the deletion's C nor the reference's A, and as a wildcard
        // is both.
        let read = b"TAAAAGT";
        let exact = vec![false; read.len()];
        assert_eq!(record.assigned(read, &exact, flanks, false, free_left), None);
        assert_eq!(record.assigned(read, &wild_first(read.len()), flanks, false, free_left), None);
        assert_eq!(record.assigned(b"CAAAAGT", &wild_first(7), flanks, false, free_left), None);
        // CAAAA GA: an error in the flank. The read is one edit from the deletion and two from
        // the reference, whose A the C is not; as a wildcard the C is, and the read is as near
        // to both.
        let read = b"CAAAAGA";
        assert_eq!(
            record.assigned(read, &vec![false; read.len()], flanks, true, free_left),
            Some(1)
        );
        assert_eq!(record.assigned(read, &wild_first(read.len()), flanks, true, free_left), None);
        // A CAAAT GA: three edits from the deletion, and two with the first base a wildcard.
        let read = b"ACAAATGA";
        assert_eq!(record.assigned(read, &vec![false; read.len()], flanks, true, free_left), None);
        assert_eq!(
            record.assigned(read, &wild_first(read.len()), flanks, true, free_left),
            Some(1)
        );
    }

    #[rstest]
    // Anchors at 0-based 10 and 20.
    #[case::aligned_at_both(0, "30M", Some((11..20, false, false)))]
    #[case::starting_after_the_first(12, "30M", Some((0..8, true, false)))]
    #[case::ending_before_the_last(0, "15M", Some((11..15, false, true)))]
    #[case::soft_clipped_before_the_last(0, "15M5S", Some((11..20, false, true)))]
    #[case::soft_clipped_after_the_first(14, "3S20M", Some((0..9, true, false)))]
    #[case::soft_clipped_after_the_first_anchor(0, "11M4S", Some((11..15, false, true)))]
    #[case::soft_clipped_at_the_first_anchor(0, "10M5S", None)]
    #[case::soft_clipped_at_the_last_anchor(0, "20M5S", Some((11..25, false, true)))]
    #[case::insertion_before_the_last_anchor(0, "20M3I10M", Some((11..23, false, false)))]
    #[case::insertion_before_the_first_anchor(0, "10M3I20M", Some((14..23, false, false)))]
    #[case::clipped_outside_the_anchors(0, "4S30M4S", Some((15..24, false, false)))]
    #[case::insertion(0, "12M3I18M", Some((11..23, false, false)))]
    #[case::deletion_over_the_first(0, "8M5D17M", Some((8..15, true, false)))]
    #[case::deletion_over_the_last(0, "18M5D17M", Some((11..18, false, true)))]
    #[case::deletion_between(0, "11M9D10M", Some((11..11, false, false)))]
    #[case::between_the_anchors(12, "5M", Some((0..5, true, true)))]
    #[case::before_the_first(0, "10M", None)]
    #[case::to_the_first(0, "11M", None)]
    #[case::from_the_last(20, "10M", None)]
    #[case::skip_between(0, "5M8N20M", None)]
    #[case::skip_before(0, "3M7N20M", Some((4..13, false, false)))]
    #[case::skip_over_the_first(0, "8M3N20M", None)]
    #[case::skip_over_the_last(0, "18M5N17M", None)]
    #[case::skip_after(0, "21M5N17M", Some((11..20, false, false)))]
    fn read_segments(
        #[case] start: i64,
        #[case] cigar: &str,
        #[case] expected: Option<(std::ops::Range<usize>, bool, bool)>,
    ) {
        let cigar = rust_htslib::bam::record::CigarString::try_from(cigar).unwrap();
        let segment = Segment::between(&cigar, start, 10, 20)
            .map(|segment| (segment.query, segment.free_left, segment.free_right));
        assert_eq!(segment, expected);
    }

    #[rstest]
    // Anchors at 0-based 10 and 20: the reference span of the segment's bases.
    #[case::aligned_at_both(0, "30M", (11, 20))]
    #[case::ending_before_the_last(0, "15M", (11, 15))]
    #[case::starting_after_the_first(12, "30M", (12, 20))]
    #[case::clipped_after(0, "15M5S", (11, 20))]
    #[case::clipped_before(14, "3S20M", (11, 20))]
    #[case::clipped_from_the_last(20, "4S10M", (16, 20))]
    #[case::insertion(0, "12M3I2M", (11, 14))]
    #[case::deletion_over_the_last(0, "18M5D17M", (11, 18))]
    fn read_segment_spans(#[case] start: i64, #[case] cigar: &str, #[case] expected: (i64, i64)) {
        let cigar = rust_htslib::bam::record::CigarString::try_from(cigar).unwrap();
        assert_eq!(Segment::between(&cigar, start, 10, 20).unwrap().span, expected);
    }

    #[rstest]
    #[case::equal("ACGT", "ACGT", &[], Some(0))]
    #[case::substitution("ACGT", "AGGT", &[], Some(1))]
    #[case::wildcard("ANGT", "ACGT", &[1], Some(0))]
    #[case::insertion("ACCGT", "ACGT", &[], Some(1))]
    #[case::deletion("AGT", "ACGT", &[], Some(1))]
    #[case::two("AGGTT", "ACGT", &[], Some(2))]
    #[case::three("TTTT", "ACGA", &[], None)]
    #[case::lengths("ACGTAAA", "ACGT", &[], None)]
    #[case::empty("", "AC", &[], Some(2))]
    #[case::both_empty("", "", &[], Some(0))]
    fn bounded_edit_distances(
        #[case] read: &str,
        #[case] haplotype: &str,
        #[case] wild_at: &[usize],
        #[case] expected: Option<usize>,
    ) {
        let mut wild = vec![false; read.len()];
        for &at in wild_at {
            wild[at] = true;
        }
        assert_eq!(
            edit_distance_within(read.as_bytes(), &wild, haplotype.as_bytes(), false),
            expected
        );
    }

    /// The banded distance is the full Levenshtein distance wherever that is within the bound.
    #[test]
    fn banded_distances_agree_with_the_full_programme() {
        fn full(a: &[u8], b: &[u8]) -> usize {
            let mut row: Vec<usize> = (0..=b.len()).collect();
            for (i, &x) in a.iter().enumerate() {
                let mut next = vec![i + 1; b.len() + 1];
                for (j, &y) in b.iter().enumerate() {
                    next[j + 1] =
                        (row[j] + usize::from(x != y)).min(row[j + 1] + 1).min(next[j] + 1);
                }
                row = next;
            }
            row[b.len()]
        }
        let alphabet = b"AC";
        let strings: Vec<Vec<u8>> = (0..=5)
            .flat_map(|len| {
                (0..1usize << len).map(move |bits| {
                    (0..len).map(|k| alphabet[(bits >> k) & 1]).collect::<Vec<u8>>()
                })
            })
            .collect();
        for a in &strings {
            for b in &strings {
                let expected = Some(full(a, b)).filter(|&d| d <= MAX_EDIT_DISTANCE);
                assert_eq!(
                    edit_distance_within(a, &vec![false; a.len()], b, false),
                    expected,
                    "{a:?} {b:?}"
                );
                // With a free end: the whole of one against the nearest prefix of the other.
                let read_used = (0..=b.len()).map(|end| full(a, &b[..end]));
                let haplotype_used = (0..=a.len()).map(|end| full(&a[..end], b));
                let expected = read_used.chain(haplotype_used).min();
                assert_eq!(
                    edit_distance_within(a, &vec![false; a.len()], b, true),
                    expected.filter(|&d| d <= MAX_EDIT_DISTANCE),
                    "free end: {a:?} {b:?}"
                );
            }
        }
    }

    /// A record of the differential enumeration: `alts` of `reference` at 1-based `pos`.
    struct Enumerated {
        contig: &'static str,
        pos: u64,
        reference: String,
        alts: Vec<String>,
        flank: u64,
    }

    /// The records the reader is checked over: at every position of short contigs (one in lower
    /// case), REFs of one and two bases with 1-3 ALTs among a same-length substitution (a SNP or
    /// an MNP), an insertion, a deletion (an insertion of another base for a one-base REF), a
    /// lower-case ALT, `*` and `<NON_REF>` interleaved, an ALT equal to REF, and duplicates; each
    /// with a flank of 1 and of 2, so that windows reach past both ends of the contig.
    fn enumerated_records() -> Vec<Enumerated> {
        let flip = |allele: &str| -> String {
            allele
                .chars()
                .map(|base| if base.eq_ignore_ascii_case(&'A') { 'C' } else { 'A' })
                .collect()
        };
        let mut records = Vec::new();
        for contig in ["CAAAC", "ACCAC", "caaac"] {
            for start in 0..contig.len() {
                for length in 1..=2.min(contig.len() - start) {
                    let reference = contig[start..start + length].to_string();
                    let substitution = flip(&reference);
                    let insertion = format!("{reference}A");
                    let deletion = if length == 2 {
                        reference[..1].to_string()
                    } else {
                        format!("{reference}C")
                    };
                    let (star, non_ref) = ("*".to_string(), "<NON_REF>".to_string());
                    let lists: Vec<Vec<String>> = vec![
                        vec![substitution.clone()],
                        vec![insertion.clone()],
                        vec![deletion.clone()],
                        vec![substitution.to_ascii_lowercase()],
                        vec![substitution.clone(), insertion.clone()],
                        vec![insertion.clone(), deletion.clone()],
                        vec![star.clone(), substitution.clone()],
                        vec![reference.clone(), insertion.clone()],
                        vec![insertion.clone(), insertion.clone()],
                        vec![substitution.clone(), star.clone(), insertion.clone()],
                        vec![non_ref.clone(), deletion.clone(), substitution.clone()],
                        vec![insertion.clone(), substitution.clone(), deletion.clone()],
                        vec![substitution.clone(), substitution.clone(), non_ref.clone()],
                    ];
                    for alts in lists {
                        for flank in [1, 2] {
                            records.push(Enumerated {
                                contig,
                                pos: start as u64 + 1,
                                reference: reference.clone(),
                                alts: alts.clone(),
                                flank,
                            });
                        }
                    }
                }
            }
        }
        records
    }

    /// A read of the enumeration, with the base quality below which its bases match any.
    struct EnumeratedRead {
        record: rust_htslib::bam::Record,
        cigar: rust_htslib::bam::record::CigarString,
        bases: Vec<u8>,
        min_base_quality: u8,
        /// True if some of its bases match any (an `N`, or a quality below the minimum).
        wild: bool,
    }

    /// The reads the reader is checked over, on a contig of `length` bases: every string of A
    /// and C of up to five bases, at every position, aligned whole, soft-clipped at either end,
    /// hard-clipped, and with a base inserted, a base deleted, or a reference skip at every
    /// point; with no wildcards, a base of low quality, an `N`, missing qualities (0xff), or
    /// every base below the base quality, by turns over the strings and CIGARs at each position
    /// (and with the wildcard base by turns over the read); and reads with no bases (SEQ `*`).
    fn enumerated_reads(length: usize) -> Vec<EnumeratedRead> {
        use rust_htslib::bam::record::CigarString;
        let mut reads = Vec::new();
        for n in 1..=5usize {
            for bits in 0..1usize << n {
                let sequence: Vec<u8> = (0..n).map(|k| b"AC"[(bits >> k) & 1]).collect();
                let mut cigars = vec![format!("{n}M"), format!("1H{n}M1H")];
                if n >= 2 {
                    cigars.push(format!("1S{}M", n - 1));
                    cigars.push(format!("{}M1S", n - 1));
                }
                for split in 1..n {
                    cigars.push(format!("{split}M1D{}M", n - split));
                    cigars.push(format!("{split}M1N{}M", n - split));
                    if n - split >= 2 {
                        cigars.push(format!("{split}M1I{}M", n - split - 1));
                    }
                }
                for (shape, cigar) in cigars.iter().enumerate() {
                    let cigar = CigarString::try_from(cigar.as_str()).unwrap();
                    for pos in 0..length {
                        let (mut bases, mut qualities) = (sequence.clone(), vec![30u8; n]);
                        let mut min_base_quality = 10;
                        // The variant runs through every one at each position as the string and
                        // the CIGAR change, and the wildcard base through the read.
                        let at = (bits / 5 + shape + pos) % n;
                        let variant = (bits + shape + pos) % 5;
                        match variant {
                            0 => {}
                            1 => qualities[at] = 5,
                            2 => qualities.fill(0xff),
                            3 => bases[at] = b'N',
                            _ => min_base_quality = 31,
                        }
                        let pos = pos as i64;
                        let mut record = rust_htslib::bam::Record::new();
                        record.set(b"read", Some(&cigar), &bases, &qualities);
                        record.set_pos(pos);
                        reads.push(EnumeratedRead {
                            record,
                            cigar: cigar.clone(),
                            bases,
                            min_base_quality,
                            wild: matches!(variant, 1 | 3 | 4),
                        });
                    }
                }
            }
        }
        let cigar = CigarString::try_from("3M").unwrap();
        for pos in 0..length as i64 {
            let mut record = rust_htslib::bam::Record::new();
            record.set(b"read", Some(&cigar), b"", b"");
            record.set_pos(pos);
            reads.push(EnumeratedRead {
                record,
                cigar: cigar.clone(),
                bases: Vec::new(),
                min_base_quality: 10,
                wild: false,
            });
        }
        reads
    }

    /// The sum of `check` over every record of [`enumerated_records`] and the reads of
    /// [`enumerated_reads`], run over the records on up to four threads (each with its own
    /// reads), so as not to crowd the other tests.
    fn over_the_enumeration<T: Send + Default + std::ops::AddAssign>(
        check: impl Fn(&Enumerated, &[EnumeratedRead]) -> T + Sync,
    ) -> T {
        let records = enumerated_records();
        let threads = std::thread::available_parallelism().map_or(4, usize::from).min(4);
        let chunk = records.len().div_ceil(threads);
        std::thread::scope(|scope| {
            let handles: Vec<_> = records
                .chunks(chunk)
                .map(|records| {
                    let check = &check;
                    scope.spawn(move || {
                        let reads = enumerated_reads(5);
                        let mut total = T::default();
                        for record in records {
                            total += check(record, &reads);
                        }
                        total
                    })
                })
                .collect();
            let mut total = T::default();
            for handle in handles {
                total += handle.join().unwrap();
            }
            total
        })
    }

    /// Reading a read's allele without the genotype, then mapping it to a sum by the called
    /// ALTs, gives the sums the reader gave when it was built with the genotype: for every
    /// subset of the ALTs called, and a genotype that is not a variant (which counts every ALT).
    #[test]
    fn classify_then_sum_matches_the_legacy_reader() {
        use super::legacy::LegacyHaplotypeAlleles;
        type Called = Box<dyn Fn(u32) -> bool>;
        let compared = over_the_enumeration(|record, reads| {
            let mut compared = 0usize;
            let contig = record.contig.as_bytes();
            let alts: Vec<&[u8]> = record.alts.iter().map(String::as_bytes).collect();
            let n_alts = alts.len() as u32;
            let mut calls: Vec<Called> = (0..1u32 << n_alts)
                .map(|mask| Box::new(move |index: u32| (mask >> (index - 1)) & 1 == 1) as Called)
                .collect();
            calls.push(Box::new(|index| counts_allele([None, None], index)));
            let reference = record.reference.as_bytes();
            let new =
                HaplotypeAlleles::of_record(contig, record.pos, reference, &alts, record.flank);
            let legacy: Vec<Option<LegacyHaplotypeAlleles>> = calls
                .iter()
                .map(|called| {
                    LegacyHaplotypeAlleles::of_record(
                        contig,
                        record.pos,
                        reference,
                        &alts,
                        called,
                        record.flank,
                    )
                })
                .collect();
            let context = format!(
                "{}:{} {}>{} flank {}",
                record.contig,
                record.pos,
                record.reference,
                record.alts.join(","),
                record.flank
            );
            let Some(new) = new else {
                assert!(legacy.iter().all(Option::is_none), "{context}");
                return 0;
            };
            let legacy: Vec<LegacyHaplotypeAlleles> =
                legacy.into_iter().map(Option::unwrap).collect();
            for old in &legacy {
                assert_eq!(new.anchors(), (old.first, old.last), "{context}");
                assert_eq!(new.window, old.window, "{context}");
                let bases = |haplotypes: &mut dyn Iterator<Item = &Vec<u8>>| -> Vec<Vec<u8>> {
                    haplotypes.cloned().collect()
                };
                assert_eq!(
                    bases(&mut new.haplotypes.iter().map(|(bases, _)| bases)),
                    bases(&mut old.haplotypes.iter().map(|(bases, _)| bases)),
                    "{context}"
                );
            }
            for read in reads {
                for nearest in [false, true] {
                    let allele = new.classify_with(
                        &read.record,
                        &read.bases,
                        &read.cigar,
                        contig,
                        read.min_base_quality,
                        nearest,
                    );
                    for (called, old) in calls.iter().zip(&legacy) {
                        let expected = old.sum_of(
                            &read.record,
                            &read.bases,
                            &read.cigar,
                            contig,
                            read.min_base_quality,
                            nearest,
                        );
                        assert_eq!(
                            allele.sum(called),
                            expected,
                            "{context}: read at {} {} {:?} (min BQ {}), nearest {nearest}: \
                             {allele:?}",
                            read.record.pos(),
                            read.cigar,
                            String::from_utf8_lossy(&read.bases),
                            read.min_base_quality,
                        );
                        compared += 1;
                    }
                }
            }
            compared
        });
        assert!(compared > 1_000_000, "{compared} comparisons");
    }

    /// The full dynamic programme of the Levenshtein distance between `read` and `haplotype`,
    /// where a read base marked `wild` matches any base: `[i][j]` is the distance between the
    /// read's first `i` bases and the haplotype's first `j`.
    fn full_distances(read: &[u8], wild: &[bool], haplotype: &[u8]) -> Vec<Vec<usize>> {
        let mut table = vec![(0..=haplotype.len()).collect::<Vec<usize>>()];
        for (i, (&base, &wild)) in read.iter().zip(wild).enumerate() {
            let row = &table[i];
            let mut next = vec![i + 1; haplotype.len() + 1];
            for (j, &other) in haplotype.iter().enumerate() {
                let matches = wild || base.eq_ignore_ascii_case(&other);
                next[j + 1] = (row[j] + usize::from(!matches)).min(row[j + 1] + 1).min(next[j] + 1);
            }
            table.push(next);
        }
        table
    }

    /// The allele of a read by brute force, by record allele index: every candidate whose whole
    /// bases between the anchors the read's segment matches base by base (from its aligned end,
    /// as far as both reach, if it is free at the other); else every candidate at the smallest
    /// full edit distance (with a free end, between one whole and the nearest prefix of the
    /// other), if within [`MAX_EDIT_DISTANCE`] and with `nearest`; else no match.
    fn brute_force_allele(
        alleles: &HaplotypeAlleles,
        reference: &[u8],
        alts: &[&[u8]],
        read: &EnumeratedRead,
        contig: &[u8],
        nearest: bool,
    ) -> ReadAllele {
        // The record index of each candidate, in the order the reader holds them.
        let indices: Vec<u32> = std::iter::once(0)
            .chain((1u32..).zip(alts).filter_map(|(index, alt)| {
                (crate::alleles::is_sequence_allele(alt) && !alt.eq_ignore_ascii_case(reference))
                    .then_some(index)
            }))
            .collect();
        assert_eq!(indices.len(), alleles.haplotypes.len());
        if read.bases.is_empty() {
            return ReadAllele::NotRead;
        }
        let (first, last) = alleles.anchors();
        let Some(Segment { query, span, free_left, free_right }) =
            Segment::between(&read.cigar, read.record.pos(), first, last)
        else {
            return ReadAllele::NotRead;
        };
        let (window_beg, window_end) = alleles.window;
        if (free_left && free_right)
            || (free_left && span.0 >= window_end)
            || (free_right && span.1 <= window_beg)
        {
            return ReadAllele::NotRead;
        }
        let Some(bases) = read.bases.get(query.clone()) else { return ReadAllele::NotRead };
        let qualities = read.record.qual();
        let wild: Vec<bool> = query
            .zip(bases)
            .map(|(at, &base)| {
                let quality = qualities.get(at).copied().unwrap_or(0xff);
                base.eq_ignore_ascii_case(&b'N')
                    || (quality < read.min_base_quality && quality != 0xff)
            })
            .collect();
        let (left, right) = alleles.flanks(contig);
        let reverse = |bases: &[u8]| -> Vec<u8> {
            if free_left { bases.iter().rev().copied().collect() } else { bases.to_vec() }
        };
        let (bases, wild): (Vec<u8>, Vec<bool>) = if free_left {
            (bases.iter().rev().copied().collect(), wild.iter().rev().copied().collect())
        } else {
            (bases.to_vec(), wild)
        };
        let wholes: Vec<Vec<u8>> = alleles
            .haplotypes
            .iter()
            .map(|(haplotype, _)| {
                let whole: Vec<u8> = left.iter().chain(haplotype).chain(right).copied().collect();
                reverse(&whole)
            })
            .collect();
        let free = free_left || free_right;
        let exact: SmallVec<[u32; 2]> = wholes
            .iter()
            .zip(&indices)
            .filter(|(whole, _)| {
                (free || bases.len() == whole.len())
                    && bases
                        .iter()
                        .zip(&wild)
                        .zip(whole.iter())
                        .all(|((base, &wild), other)| wild || base.eq_ignore_ascii_case(other))
            })
            .map(|(_, &index)| index)
            .collect();
        if !exact.is_empty() {
            return ReadAllele::Exact(exact);
        }
        if !nearest {
            return ReadAllele::NoMatch { anchored: !free };
        }
        let distance = |whole: &[u8]| -> usize {
            let table = full_distances(&bases, &wild, whole);
            let (n, m) = (bases.len(), whole.len());
            if free {
                // The whole read against each prefix of the haplotype (the last row), and each
                // prefix of the read against the whole haplotype (the last column).
                let column = table.iter().map(|row| row[m]);
                table[n].iter().copied().chain(column).min().unwrap()
            } else {
                table[n][m]
            }
        };
        let distances: Vec<usize> = wholes.iter().map(|whole| distance(whole)).collect();
        let smallest = *distances.iter().min().unwrap();
        if smallest > MAX_EDIT_DISTANCE {
            return ReadAllele::NoMatch { anchored: !free };
        }
        ReadAllele::Nearest(
            distances
                .iter()
                .zip(&indices)
                .filter(|(distance, _)| **distance == smallest)
                .map(|(_, &index)| index)
                .collect(),
        )
    }

    /// The count of each outcome of [`HaplotypeAlleles::classify_with`], with and without
    /// `nearest`.
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    struct Outcomes {
        /// By `nearest` (false, true): not read, exact (one), exact (tied), nearest (one),
        /// nearest (tied), no match (anchored), no match (free at an end), and an anchored read
        /// tied exactly only by its wildcards.
        counts: [[usize; 8]; 2],
    }

    impl std::ops::AddAssign for Outcomes {
        fn add_assign(&mut self, other: Outcomes) {
            for (mine, theirs) in self.counts.iter_mut().zip(other.counts) {
                for (mine, theirs) in mine.iter_mut().zip(theirs) {
                    *mine += theirs;
                }
            }
        }
    }

    /// The candidates a read matches exactly, or is nearest to, are each one it matches (or is
    /// as near to), by record allele index, with and without the nearest-allele step, over the
    /// same records and reads as [`classify_then_sum_matches_the_legacy_reader`]; and the
    /// enumeration reaches every outcome.
    #[test]
    fn classify_tie_sets_match_a_brute_force_oracle() {
        let outcomes = over_the_enumeration(|record, reads| {
            let mut outcomes = Outcomes::default();
            let contig = record.contig.as_bytes();
            let alts: Vec<&[u8]> = record.alts.iter().map(String::as_bytes).collect();
            let reference = record.reference.as_bytes();
            let Some(alleles) =
                HaplotypeAlleles::of_record(contig, record.pos, reference, &alts, record.flank)
            else {
                return outcomes;
            };
            for read in reads {
                for nearest in [false, true] {
                    let allele = alleles.classify_with(
                        &read.record,
                        &read.bases,
                        &read.cigar,
                        contig,
                        read.min_base_quality,
                        nearest,
                    );
                    let expected =
                        brute_force_allele(&alleles, reference, &alts, read, contig, nearest);
                    assert_eq!(
                        allele,
                        expected,
                        "{}:{} {}>{} flank {}: read at {} {} {:?} (min BQ {}), nearest {nearest}",
                        record.contig,
                        record.pos,
                        record.reference,
                        record.alts.join(","),
                        record.flank,
                        read.record.pos(),
                        read.cigar,
                        String::from_utf8_lossy(&read.bases),
                        read.min_base_quality,
                    );
                    let counts = &mut outcomes.counts[usize::from(nearest)];
                    let outcome = match &allele {
                        ReadAllele::NotRead => 0,
                        ReadAllele::Exact(set) if set.len() == 1 => 1,
                        ReadAllele::Exact(_) => 2,
                        ReadAllele::Nearest(set) if set.len() == 1 => 3,
                        ReadAllele::Nearest(_) => 4,
                        ReadAllele::NoMatch { anchored: true } => 5,
                        ReadAllele::NoMatch { anchored: false } => 6,
                    };
                    counts[outcome] += 1;
                    // An anchored read tied exactly by its wildcards, which it would not be
                    // without them.
                    if outcome == 2 && read.wild {
                        let exact = EnumeratedRead {
                            record: read.record.clone(),
                            cigar: read.cigar.clone(),
                            bases: read.bases.clone(),
                            min_base_quality: 0,
                            wild: false,
                        };
                        let (first, last) = alleles.anchors();
                        let anchored =
                            Segment::between(&read.cigar, read.record.pos(), first, last)
                                .is_some_and(|segment| !(segment.free_left || segment.free_right));
                        let without_wildcards =
                            brute_force_allele(&alleles, reference, &alts, &exact, contig, nearest);
                        let tied_without = matches!(
                            without_wildcards,
                            ReadAllele::Exact(set) if set.len() > 1
                        );
                        let untied = read.bases.iter().all(|&base| base != b'N') && !tied_without;
                        counts[7] += usize::from(anchored && untied);
                    }
                }
            }
            outcomes
        });
        let [without, with] = outcomes.counts;
        // Every outcome is reached with the nearest-allele step, and without it every one but a
        // nearest allele.
        assert!(with.iter().all(|&count| count > 0), "{outcomes:?}");
        assert!(
            without
                .iter()
                .enumerate()
                .all(|(outcome, &count)| matches!(outcome, 3 | 4) == (count == 0)),
            "{outcomes:?}"
        );
    }
}

/// Today's reader, which reads a read's allele with the genotype, kept to check
/// [`HaplotypeAlleles::classify`] against. It is copied verbatim but for its name, its fields
/// being visible to the tests, and `sum_of` taking `nearest` in place of [`NEAREST_ALLELE`].
#[cfg(test)]
mod legacy {
    use smallvec::SmallVec;

    use super::{MAX_WINDOW, Segment, Sum, edit_distance_within, roll_interval};
    use crate::alleles::is_sequence_allele;

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct LegacyHaplotypeAlleles {
        pub first: i64,
        pub last: i64,
        pub window: (i64, i64),
        pub haplotypes: Vec<(Vec<u8>, Sum)>,
    }

    impl LegacyHaplotypeAlleles {
        pub fn of_record<S: AsRef<[u8]>>(
            contig: &[u8],
            pos: u64,
            reference: &[u8],
            alts: &[S],
            called: impl Fn(u32) -> bool,
            flank: u64,
        ) -> Option<LegacyHaplotypeAlleles> {
            let start = i64::try_from(pos.checked_sub(1)?).ok()?;
            let ref_end = start + reference.len() as i64;
            if ref_end > contig.len() as i64 {
                return None;
            }
            let sequence_alts = || {
                (1u32..).zip(alts).map(|(index, alt)| (index, alt.as_ref())).filter(|(_, alt)| {
                    is_sequence_allele(alt) && !alt.eq_ignore_ascii_case(reference)
                })
            };
            let (mut beg, mut end) = (start, ref_end);
            for (_, alt) in sequence_alts() {
                if end - beg > MAX_WINDOW {
                    return None;
                }
                let (roll_beg, roll_end) = roll_interval(contig, start, reference, alt);
                (beg, end) = (beg.min(roll_beg), end.max(roll_end));
            }
            if end - beg > MAX_WINDOW {
                return None;
            }
            let flank = i64::try_from(flank).ok().filter(|&flank| flank >= 1)?;
            let (first, last) = (beg - flank, end - 1 + flank);
            let (before, after) =
                (&contig[beg as usize..start as usize], &contig[ref_end as usize..end as usize]);
            let haplotype = |allele: &[u8]| -> Vec<u8> {
                before.iter().chain(allele).chain(after).map(u8::to_ascii_uppercase).collect()
            };
            let mut haplotypes =
                vec![(haplotype(&contig[start as usize..ref_end as usize]), Sum::Ref)];
            haplotypes.extend(sequence_alts().map(|(index, alt)| {
                (haplotype(alt), if called(index) { Sum::Alt } else { Sum::Neither })
            }));
            Some(LegacyHaplotypeAlleles { first, last, window: (beg, end), haplotypes })
        }

        fn flanks<'a>(&self, contig: &'a [u8]) -> (&'a [u8], &'a [u8]) {
            let (beg, end) = self.window;
            let (lo, hi) = ((self.first + 1).max(0), self.last.min(contig.len() as i64));
            (&contig[lo as usize..beg as usize], &contig[end as usize..hi.max(end) as usize])
        }

        pub fn sum_of(
            &self,
            record: &rust_htslib::bam::Record,
            bases: &[u8],
            cigar: &[rust_htslib::bam::record::Cigar],
            contig: &[u8],
            min_base_quality: u8,
            nearest: bool,
        ) -> Option<Sum> {
            if bases.is_empty() {
                return None;
            }
            let Segment { query: segment, span, free_left, free_right } =
                Segment::between(cigar, record.pos(), self.first, self.last)?;
            if free_left && free_right {
                return None;
            }
            let (window_beg, window_end) = self.window;
            if (free_left && span.0 >= window_end) || (free_right && span.1 <= window_beg) {
                return None;
            }
            let qualities = record.qual();
            let read = bases.get(segment.clone())?;
            let wild: SmallVec<[bool; 128]> = segment
                .zip(read)
                .map(|(query, &base)| {
                    let quality = qualities.get(query).copied().unwrap_or(0xff);
                    base.eq_ignore_ascii_case(&b'N')
                        || (quality < min_base_quality && quality != 0xff)
                })
                .collect();
            let flanks = self.flanks(contig);
            self.assign(read, &wild, flanks, nearest, (free_left, free_right))
                .map(|candidate| self.haplotypes[candidate].1)
        }

        fn assign(
            &self,
            read: &[u8],
            wild: &[bool],
            (left, right): (&[u8], &[u8]),
            nearest: bool,
            (free_left, free_right): (bool, bool),
        ) -> Option<usize> {
            let same =
                |(base, wild): (&u8, &bool), other: &u8| *wild || base.eq_ignore_ascii_case(other);
            let from = |at: usize, bases: &[u8]| {
                let at = at.min(read.len());
                read[at..].iter().zip(&wild[at..]).zip(bases).all(|(read, base)| same(read, base))
            };
            let back_from = |end: usize, bases: &[u8]| {
                let read = read[..end].iter().zip(&wild[..end]).rev();
                read.zip(bases.iter().rev()).all(|(read, base)| same(read, base))
            };
            let matches = |haplotype: &[u8]| {
                let (window, length) = (left.len() + haplotype.len(), read.len());
                if free_left {
                    back_from(length, right)
                        && back_from(length.saturating_sub(right.len()), haplotype)
                        && back_from(length.saturating_sub(right.len() + haplotype.len()), left)
                } else {
                    (free_right || length == window + right.len())
                        && from(0, left)
                        && from(left.len(), haplotype)
                        && from(window, right)
                }
            };
            let mut exact =
                self.haplotypes.iter().enumerate().filter(|(_, (haplotype, _))| matches(haplotype));
            match (exact.next(), exact.next()) {
                (Some((candidate, _)), None) => return Some(candidate),
                (Some(_), Some(_)) => return None,
                (None, _) if !nearest => return None,
                (None, _) => {}
            }
            let reversed: Option<(Vec<u8>, Vec<bool>)> = free_left.then(|| {
                (read.iter().rev().copied().collect(), wild.iter().rev().copied().collect())
            });
            let (read, wild) = reversed
                .as_ref()
                .map_or((read, wild), |(read, wild)| (read.as_slice(), wild.as_slice()));
            let mut best: Option<(usize, usize)> = None;
            let mut tied = false;
            let mut whole = Vec::new();
            for (candidate, (haplotype, _)) in self.haplotypes.iter().enumerate() {
                whole.clear();
                whole.extend(left.iter().chain(haplotype).chain(right).map(u8::to_ascii_uppercase));
                if free_left {
                    whole.reverse();
                }
                let Some(distance) =
                    edit_distance_within(read, wild, &whole, free_left || free_right)
                else {
                    continue;
                };
                match best {
                    Some((_, nearest)) if distance > nearest => {}
                    Some((_, nearest)) if distance == nearest => tied = true,
                    _ => (best, tied) = (Some((candidate, distance)), false),
                }
            }
            best.filter(|_| !tied).map(|(candidate, _)| candidate)
        }
    }
}
