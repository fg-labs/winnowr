//! Read-evidence tables: the tab-separated tables `winnowr strlen` and `winnowr pileup` write,
//! each starting with a line that records the settings its evidence was measured with and, when
//! known, a line that records how the reads were aligned (see
//! [`crate::alignment_provenance`]).

use std::fmt;
use std::hash::BuildHasher;
use std::path::Path;
use std::str::FromStr;

use anyhow::{Context, Result, bail};

use crate::alignment_provenance::{
    AlignmentProvenance, AlignmentTags, LINE_PREFIX, LazySource, resolve_reads,
};
use crate::io::TableInput;

/// A kind of read evidence, as the settings it is measured with (e.g.
/// [`crate::strlen::StrlenOptions`]), which are written as text (see [`fmt::Display`] and
/// [`FromStr`]) in its tables, feature tables and models.
pub trait Evidence:
    Copy + Eq + fmt::Debug + fmt::Display + FromStr<Err = anyhow::Error> + Send + Sync
{
    /// One row of the evidence's tables.
    type Row: fmt::Debug + Clone + PartialEq + Send + Sync;

    /// The evidence's name in messages, and its `winnowr` subcommand: `strlen` or `pileup`.
    const NAME: &'static str;
    /// What its settings are called in messages (e.g. `read settings`).
    const SETTINGS: &'static str;
    /// The option of the subcommand that sets the settings (e.g. `--reads`).
    const OPTION: &'static str;
    /// The columns of its tables, in file order.
    const COLUMNS: &'static [&'static str];
    /// The prefix of the line recording a table's settings, before the column header.
    const SETTINGS_PREFIX: &'static str;
    /// The settings of a table without a settings line (`None`: such a table is an error).
    const UNRECORDED: Option<Self>;

    /// Parses one table line.
    ///
    /// # Errors
    ///
    /// Returns an error if the line is malformed.
    fn parse_row(line: &str) -> Result<Self::Row>;

    /// A row's record: `(chrom, pos, ref, alt)`, with `alt` comma-joined.
    fn row_key(row: &Self::Row) -> (&str, u64, &str, &str);
}

/// The rows of one or more evidence tables, with the settings they were measured with.
#[derive(Debug, Clone, PartialEq)]
pub struct EvidenceTables<E: Evidence> {
    /// The settings the tables were measured with.
    pub options: E,
    /// The rows.
    pub rows: Vec<E::Row>,
    /// How the reads were aligned, as the tables record it (`None` if none does).
    pub alignment: Option<AlignmentProvenance>,
    /// The identities of the regular files the rows were read from, taken from the handles that
    /// supplied them (see [`TableInput::into_reader_with_identity`]); streams have none.
    pub identities: Vec<crate::io::FileIdentity>,
}

impl<E: Evidence> EvidenceTables<E> {
    /// Tables of rows measured with `options` in memory, of reads whose alignment is not known
    /// here.
    #[must_use]
    pub fn new(options: E, rows: Vec<E::Row>) -> Self {
        EvidenceTables { options, rows, alignment: None, identities: Vec::new() }
    }

    /// The tables without the identities of the files read, to compare their contents.
    #[cfg(test)]
    #[must_use]
    pub fn without_identities(self) -> Self {
        EvidenceTables { identities: Vec::new(), ..self }
    }
}

/// The lines of a table before its rows: what they record, and the column header.
struct Prelude<S> {
    /// The settings, parsed as soon as their declaration is read.
    settings: Option<S>,
    /// The `##alignment=` line's provenance.
    alignment: Option<AlignmentProvenance>,
    /// The column header (empty at the end of the file).
    header: String,
    /// The column header's line number.
    line_number: usize,
}

/// Reads the `##` lines of a table (`path`, from `reader`), up to and including the column header:
/// the settings line (of `settings_prefix`, if given), validated immediately by `parse_settings`,
/// the `##alignment=` line, and other `##` lines, which are skipped. With no settings prefix,
/// settings are not parsed. Without `read_alignment`, the `##alignment=` line is skipped before
/// its payload is decoded, so it need not be UTF-8.
///
/// # Errors
///
/// Returns an error if a line cannot be read or is not UTF-8 (other than a skipped `##alignment=`
/// line), settings are malformed or repeated, or, when `read_alignment`, the `##alignment=` line
/// is repeated or not a JSON object of strings with unique keys.
fn read_prelude<S>(
    path: &Path,
    reader: &mut (impl std::io::BufRead + ?Sized),
    settings_prefix: Option<&str>,
    read_alignment: bool,
    mut parse_settings: impl FnMut(&str, usize) -> Result<S>,
) -> Result<Prelude<S>> {
    let mut alignment_seen = false;
    let mut prelude =
        Prelude { settings: None, alignment: None, header: String::new(), line_number: 0 };
    let mut bytes = Vec::new();
    loop {
        prelude.line_number += 1;
        bytes.clear();
        reader
            .read_until(b'\n', &mut bytes)
            .with_context(|| format!("failed to read {}", path.display()))?;
        // As `BufRead::lines` does, drop the line ending (`\n` or `\r\n`).
        if bytes.last() == Some(&b'\n') {
            bytes.pop();
            if bytes.last() == Some(&b'\r') {
                bytes.pop();
            }
        }
        // Without provenance (`--alignment-tags none`, legacy scoring), the line is not read.
        if !read_alignment && bytes.starts_with(LINE_PREFIX.as_bytes()) {
            continue;
        }
        let line = String::from_utf8(std::mem::take(&mut bytes)).with_context(|| {
            format!("failed to read {}:{}", path.display(), prelude.line_number)
        })?;
        let trimmed = line.trim_end_matches('\r');
        if let Some(settings) = settings_prefix.and_then(|prefix| trimmed.strip_prefix(prefix)) {
            if prelude.settings.is_some() {
                bail!(
                    "{}:{} has a second {} declaration",
                    path.display(),
                    prelude.line_number,
                    settings_prefix.expect("matched settings prefix")
                );
            }
            prelude.settings = Some(parse_settings(settings, prelude.line_number)?);
        } else if let Some(json) = trimmed.strip_prefix(LINE_PREFIX) {
            if alignment_seen {
                bail!(
                    "{}:{} has a second {LINE_PREFIX} declaration",
                    path.display(),
                    prelude.line_number
                );
            }
            alignment_seen = true;
            prelude.alignment = Some(parse_alignment(path, json)?);
        } else if !line.starts_with("##") {
            prelude.header = line;
            return Ok(prelude);
        }
    }
}

/// Reads and concatenates evidence tables (e.g. one per shard), keeping the first row of each
/// `(chrom, pos, ref, alt)`.
///
/// # Errors
///
/// Returns an error if no table is given, or a table cannot be read, is truncated (BGZF without
/// the end-of-file block), lacks the [`Evidence::COLUMNS`] header, has malformed settings, no
/// settings line (unless [`Evidence::UNRECORDED`] gives them), a malformed `##alignment=` line or
/// row, or the tables were measured with different settings or record alignment provenance that
/// differs (see [`crate::alignment_provenance::agreed`]).
#[cfg(test)]
pub fn read_tables<E: Evidence>(paths: &[impl AsRef<Path>]) -> Result<EvidenceTables<E>> {
    read_tables_with_tags(paths, None)
}

/// Reads evidence rows, applying tag overrides to each file before shard agreement.
/// `none` skips provenance, but still validates settings, column headers and rows. Each table is
/// opened once, as its rows are read (see [`TableInput`]).
///
/// # Errors
///
/// Returns an error for malformed settings, headers, provenance or rows, or shard disagreement.
pub fn read_tables_with_tags<E: Evidence>(
    paths: &[impl AsRef<Path>],
    tags: Option<&AlignmentTags>,
) -> Result<EvidenceTables<E>> {
    let inputs = paths.iter().map(|path| EvidenceInput::open(path.as_ref()));
    read_tables_checked(inputs, tags, |_, _, _| Ok(()))
}

/// An evidence table that scoring reads rows from, opened once (see [`TableInput`]), with the
/// alignment provenance that scoring preflight read from it, through the same handle.
#[derive(Debug)]
pub struct EvidenceInput {
    /// The table.
    input: TableInput,
    /// The effective provenance (after tag overrides) preflight read from the table, `None` if
    /// it read none (e.g. of a stream, whose provenance is read with its rows).
    preflight: Option<Option<AlignmentProvenance>>,
}

impl EvidenceInput {
    /// Opens the table at `path` (see [`TableInput::open`]).
    ///
    /// # Errors
    ///
    /// Returns the errors of [`TableInput::open`].
    pub fn open(path: &Path) -> Result<Self> {
        Ok(Self { input: TableInput::open(path)?, preflight: None })
    }

    /// Wraps an opened table.
    #[cfg(test)]
    pub(crate) fn from_input(input: TableInput) -> Self {
        Self { input, preflight: None }
    }

    /// The path the table was given as.
    #[must_use]
    pub fn path(&self) -> &Path {
        self.input.path()
    }

    /// The identity of the regular file opened (see [`TableInput::identity`]).
    #[must_use]
    pub fn identity(&self) -> Option<crate::io::FileIdentity> {
        self.input.identity()
    }

    /// The provenance scoring preflight read from the table (see [`EvidenceInput::observe`]),
    /// `None` if it read none.
    #[must_use]
    pub fn preflight(&self) -> Option<&Option<AlignmentProvenance>> {
        self.preflight.as_ref()
    }

    /// Observes the alignment provenance the table records, before its column header, applying
    /// tag overrides, and keeps it as the table's preflight provenance. Only a regular file is
    /// read, from its start, and rewound for its rows; a stream is left unread for its one row
    /// read, which establishes its provenance, with a warning.
    ///
    /// # Errors
    ///
    /// Returns an error if the table cannot be read, or its provenance or tags are malformed.
    pub fn observe(&mut self, tags: Option<&AlignmentTags>) -> Result<AlignmentObservation> {
        let observation = observe_input(&mut self.input, tags)?;
        match &observation {
            AlignmentObservation::Regular(alignment) => self.preflight = Some(alignment.clone()),
            AlignmentObservation::Skipped if !matches!(tags, Some(AlignmentTags::None)) => {
                log::warn!(
                    "{} is not a regular file, so the alignment provenance it records is not \
                     read before scoring",
                    self.path().display()
                );
            }
            AlignmentObservation::Skipped => {}
        }
        Ok(observation)
    }
}

/// Reads rows (each table opened once, see [`TableInput`]) and checks each file's effective
/// provenance with `check`, which is given the file's path, its preflight provenance (see
/// [`EvidenceInput::preflight`]) and the provenance read with its rows.
///
/// # Errors
///
/// Returns an error if no table is given or a table cannot be opened, table validation errors,
/// or an error from `check`.
pub fn read_tables_checked<E: Evidence>(
    inputs: impl IntoIterator<Item = Result<EvidenceInput>>,
    tags: Option<&AlignmentTags>,
    mut check: impl FnMut(
        &Path,
        Option<&Option<AlignmentProvenance>>,
        Option<&AlignmentProvenance>,
    ) -> Result<()>,
) -> Result<EvidenceTables<E>> {
    let mut rows = Vec::new();
    // The rows kept, by the hash of their key: the hash (so the table grows without hashing keys
    // again) and the index into `rows`, whose key is compared, so no key is copied.
    let hasher = std::hash::RandomState::new();
    let mut seen: hashbrown::HashTable<(u64, usize)> = hashbrown::HashTable::new();
    let mut options: Option<(E, std::path::PathBuf)> = None;
    let mut alignments = Vec::new();
    let mut identities = Vec::new();
    for input in inputs {
        let EvidenceInput { input, preflight } = input?;
        let path = input.path().to_path_buf();
        let path = path.as_path();
        let (mut reader, identity) = input.into_reader_with_identity()?;
        identities.extend(identity);
        let Prelude { settings, alignment, header, line_number } = read_prelude(
            path,
            &mut reader,
            Some(E::SETTINGS_PREFIX),
            !matches!(tags, Some(AlignmentTags::None)),
            |settings, line_number| {
                settings.parse::<E>().with_context(|| {
                    format!("{}:{line_number} has malformed {} settings", path.display(), E::NAME)
                })
            },
        )?;
        if header.trim_end_matches('\r').split('\t').ne(E::COLUMNS.iter().copied()) {
            bail!("{} is not a {} table: its header is {header:?}", path.display(), E::NAME);
        }
        let name = path.display().to_string();
        let effective = resolve_table_alignment(vec![(name.clone(), alignment.clone())], tags)?;
        check(path, preflight.as_ref(), effective.as_ref())?;
        alignments.push((name, alignment));
        let Some(table_options) = settings.or(E::UNRECORDED) else {
            bail!("{} has no {} line", path.display(), E::SETTINGS_PREFIX);
        };
        match &options {
            None => options = Some((table_options, path.to_path_buf())),
            Some((first, first_path)) if *first != table_options => bail!(
                "the {} tables were measured with different {}: {} with {first}, {} with \
                 {table_options}",
                E::NAME,
                E::SETTINGS,
                first_path.display(),
                path.display()
            ),
            Some(_) => {}
        }
        for (index, line) in std::io::BufRead::lines(reader).enumerate() {
            let line_number = line_number + index + 1;
            let line =
                line.with_context(|| format!("failed to read {}:{line_number}", path.display()))?;
            if line.trim().is_empty() {
                continue;
            }
            let row =
                E::parse_row(&line).with_context(|| format!("{}:{line_number}", path.display()))?;
            let key = E::row_key(&row);
            let hash = hasher.hash_one(key);
            let same = |&(h, i): &(u64, usize)| h == hash && E::row_key(&rows[i]) == key;
            if let hashbrown::hash_table::Entry::Vacant(entry) = seen.entry(hash, same, |&(h, _)| h)
            {
                entry.insert((hash, rows.len()));
                rows.push(row);
            }
        }
    }
    let Some((options, _)) = options else { bail!("no {} tables given", E::NAME) };
    let alignment = resolve_table_alignment(alignments, tags)?;
    Ok(EvidenceTables { options, rows, alignment, identities })
}

/// The provenance of a table's `##alignment=` line (`json`, after the prefix).
///
/// # Errors
///
/// Returns an error naming the table if it is not a JSON object of strings.
fn parse_alignment(path: &Path, json: &str) -> Result<AlignmentProvenance> {
    AlignmentProvenance::from_json(json)
        .with_context(|| format!("{} has a malformed {LINE_PREFIX} line", path.display()))
}

/// The alignment provenance evidence tables record (each table's `##alignment=` line, before its
/// column header), which tables given together must share (see [`crate::alignment_provenance::agreed`]); `None` if none
/// records one. Only the lines before the column header are read, and only of regular files: a
/// table that is not one (e.g. a pipe, which reading would consume) is skipped, with a warning.
///
/// # Errors
///
/// Returns an error if a table cannot be read, its line is not a JSON object of strings, or two
/// tables record different provenance.
#[cfg(test)]
pub fn read_alignment(paths: &[impl AsRef<Path>]) -> Result<Option<AlignmentProvenance>> {
    read_alignment_with_tags(paths, None)
}

/// What scoring preflight observed of one evidence table's alignment provenance (see
/// [`EvidenceInput::observe`] and [`observe_alignment_with_identity`]).
#[derive(Debug, PartialEq)]
pub enum AlignmentObservation {
    /// Nothing was read: the table is not a regular file (e.g. a pipe, read only once, with its
    /// rows, if they are read at all), or provenance is disabled (`--alignment-tags none`). Its
    /// provenance is not known, which is not the same as known to be missing.
    Skipped,
    /// The effective provenance (after tag overrides) of a regular file, read from the same
    /// opened handle that showed it is one; `None` if it records none.
    Regular(Option<AlignmentProvenance>),
}

/// Observes the alignment provenance a table whose rows are not read records (a metadata-only
/// inspection), applying tag overrides: a regular file is opened once, and only its lines before
/// the column header are read. An input that is not a regular file when classified (e.g. a pipe)
/// is not opened, with a warning, and its provenance is reported as not read, not as missing. A
/// regular file replaced by a pipe after it is classified is opened without waiting, which may
/// release a producer that its rows were never going to be read for, so it fails the run at once
/// rather than leaving that producer broken while scoring goes on (e.g. to wait for another
/// stream the same producer was to feed next). With `none`, nothing is opened. Returned with the
/// identity of the regular file whose handle supplied the provenance (see
/// [`crate::io::FileIdentity`]), `None` if nothing was read from one.
///
/// # Errors
///
/// Returns an error if the table cannot be read, is a regular file replaced by a pipe while being
/// opened, or its provenance or tags are malformed.
pub fn observe_alignment_with_identity(
    path: &Path,
    tags: Option<&AlignmentTags>,
) -> Result<(AlignmentObservation, Option<crate::io::FileIdentity>)> {
    if matches!(tags, Some(AlignmentTags::None)) {
        return Ok((AlignmentObservation::Skipped, None));
    }
    let input = TableInput::open(path)?;
    let identity = input.identity();
    let observation = observe_unused(input, tags)?;
    let identity = identity.filter(|_| matches!(observation, AlignmentObservation::Regular(_)));
    Ok((observation, identity))
}

/// [`observe_alignment_with_identity`], without the identity.
///
/// # Errors
///
/// Returns the errors of [`observe_alignment_with_identity`].
#[cfg(test)]
pub fn observe_alignment_with_tags(
    path: &Path,
    tags: Option<&AlignmentTags>,
) -> Result<AlignmentObservation> {
    observe_alignment_with_identity(path, tags).map(|(observation, _)| observation)
}

/// [`observe_alignment_with_identity`] of an opened table.
///
/// # Errors
///
/// Returns the errors of [`observe_alignment_with_identity`].
fn observe_unused(
    mut input: TableInput,
    tags: Option<&AlignmentTags>,
) -> Result<AlignmentObservation> {
    let path = input.path().to_path_buf();
    if input.is_raced() {
        bail!("{} changed type while being opened: expected a regular file", path.display());
    }
    let observation = observe_input(&mut input, tags)?;
    if observation == AlignmentObservation::Skipped {
        log::warn!(
            "{} is not a regular file, so the alignment provenance it records is not read (no \
             model uses its rows)",
            path.display()
        );
    }
    Ok(observation)
}

/// The effective provenance `input` records, read from its start if it is a regular file (and
/// then rewound); [`AlignmentObservation::Skipped`] for a stream, which is not read, or with
/// `none`.
///
/// # Errors
///
/// Returns an error if the table cannot be read, or its provenance or tags are malformed.
fn observe_input(
    input: &mut TableInput,
    tags: Option<&AlignmentTags>,
) -> Result<AlignmentObservation> {
    if matches!(tags, Some(AlignmentTags::None)) {
        return Ok(AlignmentObservation::Skipped);
    }
    let path = input.path().to_path_buf();
    let Some(prelude) =
        input.inspect(|reader| read_prelude(&path, reader, None, true, |_, _| Ok(())))?
    else {
        return Ok(AlignmentObservation::Skipped);
    };
    let sources = vec![(path.display().to_string(), prelude.alignment)];
    Ok(AlignmentObservation::Regular(resolve_table_alignment(sources, tags)?))
}

/// The alignment provenance the regular files among `paths` record, as
/// [`observe_alignment_with_tags`] observes each, which must agree once `tags` are applied to
/// each. With `none`, no files are opened.
///
/// # Errors
///
/// Returns an error if a table cannot be read, its provenance or the tags are malformed, or the
/// tables record different provenance.
#[cfg(test)]
pub fn read_alignment_with_tags(
    paths: &[impl AsRef<Path>],
    tags: Option<&AlignmentTags>,
) -> Result<Option<AlignmentProvenance>> {
    if matches!(tags, Some(AlignmentTags::None)) {
        return Ok(None);
    }
    let mut sources = Vec::new();
    for path in paths {
        let path = path.as_ref();
        if let AlignmentObservation::Regular(alignment) = observe_alignment_with_tags(path, None)? {
            sources.push((path.display().to_string(), alignment));
        }
    }
    resolve_table_alignment(sources, tags)
}

/// Applies overrides before any sources are merged, so a repaired shard cannot fail prematurely.
fn resolve_table_alignment(
    sources: Vec<(String, Option<AlignmentProvenance>)>,
    tags: Option<&AlignmentTags>,
) -> Result<Option<AlignmentProvenance>> {
    let sources: Vec<(String, LazySource<'_>)> = sources
        .into_iter()
        .map(|(name, provenance)| (name, Box::new(|| Ok(provenance)) as LazySource<'_>))
        .collect();
    Ok(resolve_reads(tags, None, sources)?.provenance)
}

/// Writes lines of evidence measured with `options` as a tab-separated table (`.gz` or `.bgz` is
/// BGZF-compressed): a [`Evidence::SETTINGS_PREFIX`] line with the settings, an `##alignment=`
/// line with the reads' provenance when known, the header line, and the lines. Returns the
/// number of lines written.
///
/// The table is written in a private directory beside `path` (see
/// [`crate::scoring::private_staging`]) and renamed to `path` once complete, keeping the group
/// and mode of a file it replaces. So a table that fails leaves `path` as it was, and the file opened is
/// always one this call created: a `path` that comes to name another file (e.g. an input,
/// through a symbolic link retargeted after it was checked) is replaced, never opened, let alone
/// truncated. A symbolic link at `path` is replaced by the table, not written through. A `path`
/// that exists but is not writable is not replaced. A `path` that names standard output or error
/// (e.g. `/dev/stdout`), whatever it was redirected to, is written to through that descriptor, and
/// one that names a pipe or device is written to in place, uncompressed only. Another descriptor
/// of a regular file (e.g. `/dev/fd/3`) is refused.
///
/// # Errors
///
/// Returns an error if `path` is not writable, or the table cannot be written or renamed to it.
pub fn write_table<E: Evidence>(
    path: &Path,
    options: E,
    alignment: Option<&AlignmentProvenance>,
    lines: impl IntoIterator<Item = String>,
) -> Result<usize> {
    let compressed = crate::common::is_bgzf_path(path);
    let failed = || format!("failed to create {}", path.display());
    if let Some(descriptor) = standard_stream(path) {
        let file = std::fs::File::from(descriptor.with_context(failed)?);
        return write_table_lines(
            Box::new(std::io::BufWriter::new(file)),
            path,
            options,
            alignment,
            lines,
        );
    }
    check_destination(path)?;
    match std::fs::metadata(path) {
        Ok(existing) if !existing.is_file() && !existing.is_dir() => {
            return write_table_to_stream(path, compressed, options, alignment, lines);
        }
        // A file that cannot be written is left alone, as opening it would be refused.
        Ok(existing) if existing.is_file() => {
            rustix::fs::access(path, rustix::fs::Access::WRITE_OK).with_context(failed)?;
        }
        _ => {}
    }
    let staging = crate::scoring::private_staging(path, ".winnowr-table-").with_context(failed)?;
    let private = staging.path().join(path.file_name().with_context(failed)?);
    let out: Box<dyn std::io::Write> = if compressed {
        Box::new(rust_htslib::bgzf::Writer::from_path(&private).with_context(failed)?)
    } else {
        Box::new(std::io::BufWriter::new(std::fs::File::create(&private).with_context(failed)?))
    };
    let n = write_table_lines(out, path, options, alignment, lines)?;
    // The BGZF writer closes the file when dropped and cannot report a failure, so check that
    // the end-of-file block was written.
    if compressed && crate::io::lacks_bgzf_eof(&private)? {
        bail!("failed to finish writing {}", path.display());
    }
    // A rerun keeps the group and mode of the table it replaces, as a write in place would (the
    // group first, as changing it may clear mode bits).
    if let Ok(existing) = std::fs::symlink_metadata(path)
        && existing.is_file()
    {
        use std::os::unix::fs::MetadataExt as _;
        std::os::unix::fs::chown(&private, None, Some(existing.gid())).with_context(failed)?;
        std::fs::set_permissions(&private, existing.permissions()).with_context(failed)?;
    }
    std::fs::rename(&private, path)
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(n)
}

/// Checks, creating nothing, that [`write_table`] would accept `path` as the destination of a
/// table: a BGZF table only to a regular file or a path that does not exist yet (not a pipe or
/// device), and no descriptor of a regular file but standard output or error. Run before the
/// evidence is measured, so such a destination fails before the work, not after it.
///
/// # Errors
///
/// Returns an error if [`write_table`] would refuse `path`.
pub fn check_destination(path: &Path) -> Result<()> {
    if names_a_standard_stream(path) {
        return Ok(());
    }
    match std::fs::metadata(path) {
        Ok(existing)
            if !existing.is_file() && !existing.is_dir() && crate::common::is_bgzf_path(path) =>
        {
            bail!("cannot write a BGZF table to {}, which is not a regular file", path.display());
        }
        // Staged beside the descriptor (e.g. in `/dev/fd`), the table could not be renamed to it.
        Ok(existing) if existing.is_file() && names_a_descriptor(path) => bail!(
            "cannot write a table to {}, a descriptor of a regular file; write to the file's path \
             instead",
            path.display()
        ),
        _ => Ok(()),
    }
}

/// The paths of standard output and of standard error.
const STANDARD_STREAMS: [[&str; 3]; 2] = [
    ["/dev/stdout", "/dev/fd/1", "/proc/self/fd/1"],
    ["/dev/stderr", "/dev/fd/2", "/proc/self/fd/2"],
];

/// Whether `path` names standard output (0) or standard error (1) of [`STANDARD_STREAMS`],
/// compared as paths, so `/dev/./stdout` or `//dev//stdout` is recognised too.
fn standard_stream_index(path: &Path) -> Option<usize> {
    STANDARD_STREAMS.iter().position(|names| names.iter().any(|name| path == Path::new(name)))
}

/// Whether `path` names standard output or error (see [`standard_stream`]).
fn names_a_standard_stream(path: &Path) -> bool {
    standard_stream_index(path).is_some()
}

/// A duplicate of the descriptor of standard output or error, if `path` names it (`/dev/stdout`,
/// `/dev/fd/1` or `/proc/self/fd/1`, or the same for standard error), so a table is written where
/// it was redirected, after what it already holds, whatever that is.
fn standard_stream(path: &Path) -> Option<std::io::Result<std::os::fd::OwnedFd>> {
    use std::io::Write as _;
    use std::os::fd::AsFd as _;
    let index = standard_stream_index(path)?;
    if index == 0 {
        let stdout = std::io::stdout();
        // Anything printed before the table goes before it.
        Some(stdout.lock().flush().and_then(|()| stdout.as_fd().try_clone_to_owned()))
    } else {
        Some(std::io::stderr().as_fd().try_clone_to_owned())
    }
}

/// Whether `path` names an open file descriptor (`/dev/stdin`, `/dev/stdout`, `/dev/stderr`,
/// `/dev/fd/N` or `/proc/PID/fd/N`), which may resolve to any file but is not in its directory: a
/// table to it is written to the descriptor, not renamed into place.
pub fn names_a_descriptor(path: &Path) -> bool {
    let in_fd_directory = |dir: &Path| {
        dir == Path::new("/dev/fd")
            || (dir.file_name() == Some("fd".as_ref())
                && dir.parent().and_then(Path::parent) == Some(Path::new("/proc")))
    };
    [Path::new("/dev/stdin"), Path::new("/dev/stdout"), Path::new("/dev/stderr")].contains(&path)
        || path.parent().is_some_and(in_fd_directory)
}

/// Writes a table to `path`, an existing pipe or device (see [`write_table`]), in place. It is
/// opened neither created nor truncated, and must still not be a regular file once open (it may
/// have been replaced since it was checked).
fn write_table_to_stream<E: Evidence>(
    path: &Path,
    compressed: bool,
    options: E,
    alignment: Option<&AlignmentProvenance>,
    lines: impl IntoIterator<Item = String>,
) -> Result<usize> {
    // Checked by `check_destination` too, but the path may have come to name a device since.
    if compressed {
        bail!("cannot write a BGZF table to {}, which is not a regular file", path.display());
    }
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .with_context(|| format!("failed to open {}", path.display()))?;
    if file.metadata().with_context(|| format!("failed to open {}", path.display()))?.is_file() {
        bail!(
            "{} became a regular file while it was opened; write to another path",
            path.display()
        );
    }
    write_table_lines(Box::new(std::io::BufWriter::new(file)), path, options, alignment, lines)
}

/// Writes a table's lines to `out`, a file opened to write the table at `path` (see
/// [`write_table`]), and flushes and closes it.
fn write_table_lines<E: Evidence>(
    mut out: Box<dyn std::io::Write>,
    path: &Path,
    options: E,
    alignment: Option<&AlignmentProvenance>,
    lines: impl IntoIterator<Item = String>,
) -> Result<usize> {
    use std::io::Write as _;
    let failed = || format!("failed to write {}", path.display());
    writeln!(out, "{}{options}", E::SETTINGS_PREFIX).with_context(failed)?;
    if let Some(alignment) = alignment {
        writeln!(out, "{LINE_PREFIX}{}", alignment.to_json()).with_context(failed)?;
    }
    writeln!(out, "{}", E::COLUMNS.join("\t")).with_context(failed)?;
    let mut n = 0;
    for line in lines {
        writeln!(out, "{line}").with_context(failed)?;
        n += 1;
    }
    out.flush().with_context(failed)?;
    drop(out);
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pileup::PileupOptions;

    /// The names in `dir`, sorted (to check that no staging directory is left behind).
    fn names_in(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    /// A table replaces a symbolic link at its path rather than writing through it, so the file
    /// the link named (e.g. an input) is untouched; a rerun keeps the mode of the table it
    /// replaces; and nothing else is left in the directory.
    #[rstest::rstest]
    fn a_table_is_renamed_into_place(#[values("t.tsv", "t.tsv.gz")] name: &str) {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().unwrap();
        let (path, input) = (dir.path().join(name), dir.path().join("input.txt"));
        std::fs::write(&input, "an input").unwrap();
        std::os::unix::fs::symlink("input.txt", &path).unwrap();
        let lines = || ["a line".to_string()];
        assert_eq!(write_table(&path, PileupOptions::default(), None, lines()).unwrap(), 1);
        assert_eq!(std::fs::read(&input).unwrap(), b"an input");
        assert!(std::fs::symlink_metadata(&path).unwrap().is_file());
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
        write_table(&path, PileupOptions::default(), None, lines()).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o640);
        // (The group kept is the file's own here: a test cannot choose another it belongs to.)
        assert_eq!(names_in(dir.path()), ["input.txt", name]);
    }

    /// A table that cannot be renamed into place (here, onto a directory) leaves the path as it
    /// was and no staging directory behind.
    #[test]
    fn a_table_that_cannot_be_renamed_leaves_nothing_behind() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.tsv");
        std::fs::create_dir(&path).unwrap();
        std::fs::write(path.join("kept"), "kept").unwrap();
        let lines = ["a line".to_string()];
        let error = write_table(&path, PileupOptions::default(), None, lines).unwrap_err();
        assert!(error.to_string().starts_with("failed to write"), "{error}");
        assert_eq!(std::fs::read(path.join("kept")).unwrap(), b"kept");
        assert_eq!(names_in(dir.path()), ["t.tsv"]);
    }

    /// A table to a device (e.g. `/dev/stdout`) is written in place, uncompressed only.
    #[test]
    fn a_table_is_written_to_a_device_in_place() {
        let lines = || ["a line".to_string()];
        let null = Path::new("/dev/null");
        assert_eq!(write_table(null, PileupOptions::default(), None, lines()).unwrap(), 1);
        let dir = tempfile::tempdir().unwrap();
        let bgzf = dir.path().join("null.gz");
        std::os::unix::fs::symlink(null, &bgzf).unwrap();
        let error = write_table(&bgzf, PileupOptions::default(), None, lines()).unwrap_err();
        assert!(error.to_string().starts_with("cannot write a BGZF table to"), "{error}");
    }

    /// A table that cannot be created leaves the file at its path as it was: only a file the
    /// write created is removed when it fails.
    #[test]
    fn a_table_that_cannot_be_created_leaves_the_file_there() {
        use std::os::unix::fs::PermissionsExt as _;
        // Run as root, the modes do not restrict access, so the file can always be created.
        if rustix::process::geteuid().is_root() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        for name in ["kept.tsv", "kept.tsv.gz"] {
            let path = dir.path().join(name);
            std::fs::write(&path, "kept").unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o444)).unwrap();
            let lines = ["a line".to_string()];
            let error = write_table(&path, PileupOptions::default(), None, lines).unwrap_err();
            assert!(error.to_string().starts_with("failed to create"), "{error}");
            assert_eq!(std::fs::read(&path).unwrap(), b"kept");
        }
        assert_eq!(names_in(dir.path()), ["kept.tsv", "kept.tsv.gz"]);
    }

    /// A table to standard output (`/dev/stdout`) redirected to a regular file is written to
    /// the descriptor, after what it already holds, not staged beside the link (in `/dev`).
    #[test]
    fn a_table_to_standard_output_redirected_to_a_file_is_written_to_it() {
        const CHILD: &str = "WINNOWR_TEST_TABLE_TO_STANDARD_OUTPUT";
        if std::env::var_os(CHILD).is_some() {
            let lines = ["a line".to_string()];
            write_table(Path::new("/dev/stdout"), PileupOptions::default(), None, lines).unwrap();
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out.tsv");
        std::fs::write(&out, "before\n").unwrap();
        let file = std::fs::OpenOptions::new().append(true).open(&out).unwrap();
        let name =
            "evidence::tests::a_table_to_standard_output_redirected_to_a_file_is_written_to_it";
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--test-threads", "1"])
            .env(CHILD, "1")
            .stdout(file)
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = std::fs::read_to_string(&out).unwrap();
        // (The test harness writes its own lines to standard output too.)
        let table = format!(
            "{}{}\n{}\na line\n",
            PileupOptions::SETTINGS_PREFIX,
            PileupOptions::default(),
            PileupOptions::COLUMNS.join("\t")
        );
        assert!(text.starts_with("before\n") && text.contains(&table), "{text}");
    }

    #[rstest::rstest]
    #[case("/dev/stdout", true)]
    #[case("/dev/stderr", true)]
    #[case("/dev/fd/3", true)]
    #[case("/proc/self/fd/1", true)]
    #[case("/proc/123/fd/4", true)]
    #[case("/dev/null", false)]
    #[case("/proc/self/fdinfo/1", false)]
    #[case("/tmp/fd/1", false)]
    #[case("fd/1", false)]
    fn descriptors_are_recognised(#[case] path: &str, #[case] expected: bool) {
        assert_eq!(names_a_descriptor(Path::new(path)), expected, "{path}");
    }

    /// Standard output and error are recognised by path, however the path is spelled.
    #[rstest::rstest]
    #[case("/dev/stdout", true)]
    #[case("/dev/./stdout", true)]
    #[case("//dev//stderr", true)]
    #[case("/dev/fd/./1", true)]
    #[case("/proc/self/fd//2", true)]
    #[case("/dev/fd/3", false)]
    #[case("/dev/null", false)]
    #[case("dev/stdout", false)]
    fn standard_streams_are_recognised(#[case] path: &str, #[case] expected: bool) {
        assert_eq!(standard_stream(Path::new(path)).is_some(), expected, "{path}");
    }

    /// A destination [`write_table`] would refuse is refused by [`check_destination`] before
    /// anything is measured: a BGZF table to a device, or a descriptor of a regular file other
    /// than standard output or error.
    #[test]
    fn destinations_the_writer_refuses_are_refused_up_front() {
        use std::os::fd::AsRawFd as _;
        let dir = tempfile::tempdir().unwrap();
        let null_gz = dir.path().join("null.gz");
        std::os::unix::fs::symlink("/dev/null", &null_gz).unwrap();
        let error = check_destination(&null_gz).unwrap_err().to_string();
        assert!(error.contains("cannot write a BGZF table"), "{error}");
        let out = dir.path().join("out.tsv");
        std::fs::write(&out, "kept").unwrap();
        let file = std::fs::OpenOptions::new().append(true).open(&out).unwrap();
        let descriptor = std::path::PathBuf::from(format!("/dev/fd/{}", file.as_raw_fd()));
        let error = check_destination(&descriptor).unwrap_err().to_string();
        assert!(error.contains("a descriptor of a regular file"), "{error}");
        // What the writer accepts is accepted.
        let null_tsv = dir.path().join("null.tsv");
        std::os::unix::fs::symlink("/dev/null", &null_tsv).unwrap();
        for path in [
            null_tsv.as_path(),
            out.as_path(),
            &dir.path().join("new.tsv.gz"),
            Path::new("/dev/null"),
            Path::new("/dev/stdout"),
            Path::new("/dev/stderr"),
        ] {
            check_destination(path).unwrap();
        }
        assert_eq!(std::fs::read(&out).unwrap(), b"kept");
    }

    /// A table to a descriptor of a regular file other than standard output or error (whose
    /// offset cannot be shared without the descriptor itself) is refused, not staged beside it.
    #[test]
    fn a_table_to_a_descriptor_of_a_regular_file_is_refused() {
        use std::os::fd::AsRawFd as _;
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out.tsv");
        std::fs::write(&out, "kept").unwrap();
        let file = std::fs::OpenOptions::new().append(true).open(&out).unwrap();
        let path = std::path::PathBuf::from(format!("/dev/fd/{}", file.as_raw_fd()));
        let lines = ["a line".to_string()];
        let error = write_table(&path, PileupOptions::default(), None, lines).unwrap_err();
        assert!(error.to_string().contains("a descriptor of a regular file"), "{error}");
        assert_eq!(std::fs::read(&out).unwrap(), b"kept");
    }

    #[test]
    fn malformed_settings_fail_before_reading_the_next_line() {
        struct FirstLine<'a>(&'a [u8]);

        impl std::io::Read for FirstLine<'_> {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                panic!("use buffered reads");
            }
        }

        impl std::io::BufRead for FirstLine<'_> {
            fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
                assert!(!self.0.is_empty(), "read after malformed settings would stall a FIFO");
                Ok(self.0)
            }

            fn consume(&mut self, amount: usize) {
                self.0 = &self.0[amount..];
            }
        }

        fn check<E: Evidence>() {
            let line = format!("{}not-settings\n", E::SETTINGS_PREFIX);
            for read_alignment in [true, false] {
                let mut reader = FirstLine(line.as_bytes());
                assert!(
                    read_prelude(
                        Path::new("stalled.tsv"),
                        &mut reader,
                        Some(E::SETTINGS_PREFIX),
                        read_alignment,
                        |settings, _| settings.parse::<E>(),
                    )
                    .is_err()
                );
            }
        }
        check::<PileupOptions>();
        check::<crate::strlen::StrlenOptions>();
    }

    #[test]
    fn provenance_observation_does_not_validate_settings() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("malformed-settings.tsv");
        let expected = crate::testing::bwa_provenance("primary");
        std::fs::write(
            &path,
            format!(
                "{}not-settings\n{}also-invalid\n{LINE_PREFIX}{}\nnot-a-header\nnot-a-row\n",
                PileupOptions::SETTINGS_PREFIX,
                PileupOptions::SETTINGS_PREFIX,
                expected.to_json()
            ),
        )
        .unwrap();
        assert_eq!(
            observe_alignment_with_tags(&path, None).unwrap(),
            AlignmentObservation::Regular(Some(expected))
        );
    }

    /// A pileup table of one row recording `alignment`, as text.
    fn pileup_text(alignment: &AlignmentProvenance, chrom: &str) -> String {
        format!(
            "{}default\n{LINE_PREFIX}{}\n{}\n{chrom}\t1000\tA\tC\t3\t0\t0\t2\t0\t0\t1\t0\t0\t0\n",
            PileupOptions::SETTINGS_PREFIX,
            alignment.to_json(),
            PileupOptions::COLUMNS.join("\t")
        )
    }

    /// The rows and provenance of a table opened as a regular file come from that file, whether
    /// its path is replaced before preflight reads its provenance, or again before its rows are
    /// read (here by a FIFO, which nothing must open). Run in a child, so a regression that reads
    /// the path again (and waits for a writer) fails, not hangs.
    #[cfg(unix)]
    #[test]
    fn regular_observation_survives_path_replacement_by_a_fifo() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("regular.tsv");
        std::fs::write(&path, pileup_text(&crate::testing::bwa_provenance("primary"), "chr1"))
            .unwrap();
        let log = dir.path().join("child.log");
        let mut processes = crate::testing::TestProcesses::default();
        let envs = [("WINNOWR_EVIDENCE_REPLACED_PATH", &path)];
        processes.spawn_test("evidence::tests::replaced_observation_child", envs, &log);
        processes.wait_for_success(std::time::Duration::from_secs(10));
    }

    /// Child of [`regular_observation_survives_path_replacement_by_a_fifo`].
    #[cfg(unix)]
    #[test]
    fn replaced_observation_child() {
        let Some(path) = std::env::var_os("WINNOWR_EVIDENCE_REPLACED_PATH") else { return };
        let path = Path::new(&path);
        let expected = crate::testing::bwa_provenance("primary");
        let mut input = EvidenceInput::open(path).unwrap();
        let staged = path.with_extension("staged");
        std::fs::write(&staged, pileup_text(&crate::testing::bwa_provenance("keep-alt"), "chr2"))
            .unwrap();
        std::fs::rename(&staged, path).unwrap();
        assert_eq!(
            input.observe(None).unwrap(),
            AlignmentObservation::Regular(Some(expected.clone()))
        );
        std::fs::remove_file(path).unwrap();
        assert!(std::process::Command::new("mkfifo").arg(path).status().unwrap().success());
        let tables =
            read_tables_checked::<PileupOptions>([Ok(input)], None, |_, preflight, loaded| {
                assert_eq!(preflight, Some(&Some(expected.clone())));
                assert_eq!(loaded, Some(&expected));
                Ok(())
            })
            .unwrap();
        assert_eq!(tables.alignment, Some(expected));
        assert_eq!(tables.rows.len(), 1);
        assert_eq!(PileupOptions::row_key(&tables.rows[0]).0, "chr1");
        crate::testing::child_body_ran();
    }

    /// A required table whose path is replaced by a FIFO after it is classified as a regular
    /// file, and before it is opened, is kept: preflight does not read (or close) it, and its
    /// one producer supplies its rows and provenance, whatever their compression. Run in a child
    /// under a deadline, so a regression that reopens the path fails, not hangs.
    #[cfg(unix)]
    #[rstest::rstest]
    fn raced_streams_are_not_opened_and_discarded_by_preflight(
        #[values("plain", "gzip", "concatenated", "bgzf")] format: &str,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("raced.tsv");
        std::fs::write(&path, pileup_text(&crate::testing::bwa_provenance("primary"), "chr1"))
            .unwrap();
        let log = dir.path().join("child.log");
        let mut processes = crate::testing::TestProcesses::default();
        let envs = [
            ("WINNOWR_EVIDENCE_RACED_PATH", path.as_os_str()),
            ("WINNOWR_EVIDENCE_RACED_FORMAT", std::ffi::OsStr::new(format)),
        ];
        processes.spawn_test("evidence::tests::raced_stream_child", envs, &log);
        processes.wait_for_success(std::time::Duration::from_secs(10));
    }

    /// Child of [`raced_streams_are_not_opened_and_discarded_by_preflight`].
    #[cfg(unix)]
    #[test]
    fn raced_stream_child() {
        use std::io::Write as _;
        use std::os::unix::fs::OpenOptionsExt as _;
        let Some(path) = std::env::var_os("WINNOWR_EVIDENCE_RACED_PATH") else { return };
        let path = Path::new(&path);
        let format = std::env::var("WINNOWR_EVIDENCE_RACED_FORMAT").unwrap();
        let streamed = crate::testing::bwa_provenance("keep-alt");
        let text = pileup_text(&streamed, "chr2");
        let bytes = crate::testing::encoded_table(&format, text.as_bytes());
        let mut producer = None;
        let input = crate::io::TableInput::open_with(path, || {
            std::fs::remove_file(path).unwrap();
            assert!(std::process::Command::new("mkfifo").arg(path).status().unwrap().success());
            // A producer waiting in its open, released by the input's: a reader held meanwhile
            // lets the producer's open return at once.
            let held = std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NONBLOCK)
                .open(path)
                .unwrap();
            producer = Some(std::fs::OpenOptions::new().write(true).open(path).unwrap());
            drop(held);
        })
        .unwrap();
        let mut input = EvidenceInput::from_input(input);
        assert_eq!(input.observe(None).unwrap(), AlignmentObservation::Skipped);
        assert_eq!(input.preflight(), None);
        let mut producer = producer.unwrap();
        let writer = std::thread::spawn(move || producer.write_all(&bytes).unwrap());
        let tables =
            read_tables_checked::<PileupOptions>([Ok(input)], None, |_, preflight, loaded| {
                assert_eq!(preflight, None);
                assert_eq!(loaded, Some(&streamed));
                Ok(())
            })
            .unwrap();
        writer.join().unwrap();
        assert_eq!(tables.alignment, Some(streamed));
        assert_eq!(PileupOptions::row_key(&tables.rows[0]).0, "chr2");
        crate::testing::child_body_ran();
    }

    /// A table whose rows no model reads, replaced by a FIFO between its classification as a
    /// regular file and its opening, is not read and nothing waits for a producer. Its
    /// observation fails the run at once, as its opening may have released a producer. Run in a
    /// child under a deadline, so a regression that waits for a producer fails, not hangs.
    #[cfg(unix)]
    #[test]
    fn a_raced_provenance_only_stream_is_not_read() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("unused.tsv");
        std::fs::write(&path, pileup_text(&crate::testing::bwa_provenance("primary"), "chr1"))
            .unwrap();
        let mut processes = crate::testing::TestProcesses::default();
        let envs = [("WINNOWR_EVIDENCE_UNUSED_RACED_PATH", &path)];
        processes.spawn_test(
            "evidence::tests::raced_provenance_only_child",
            envs,
            &dir.path().join("child.log"),
        );
        processes.wait_for_success(std::time::Duration::from_secs(10));
    }

    /// Child of [`a_raced_provenance_only_stream_is_not_read`].
    #[cfg(unix)]
    #[test]
    fn raced_provenance_only_child() {
        let Some(path) = std::env::var_os("WINNOWR_EVIDENCE_UNUSED_RACED_PATH") else { return };
        let path = Path::new(&path);
        let mut input = TableInput::open_with(path, || {
            std::fs::remove_file(path).unwrap();
            assert!(std::process::Command::new("mkfifo").arg(path).status().unwrap().success());
        })
        .unwrap();
        assert!(input.is_raced());
        assert_eq!(observe_input(&mut input, None).unwrap(), AlignmentObservation::Skipped);
        let error = observe_unused(input, None).unwrap_err().to_string();
        assert!(error.contains("changed type while being opened"), "{error}");
        crate::testing::child_body_ran();
    }

    #[test]
    fn unknown_regular_observation_is_not_a_skipped_source() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("unknown.tsv");
        std::fs::write(&path, "header\n").unwrap();
        assert_eq!(
            observe_alignment_with_tags(&path, None).unwrap(),
            AlignmentObservation::Regular(None)
        );
        assert_eq!(
            observe_alignment_with_tags(&path, Some(&AlignmentTags::None)).unwrap(),
            AlignmentObservation::Skipped
        );
    }

    #[test]
    fn none_skips_provenance_but_validates_required_evidence() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("required.tsv");
        let tags = Some(&AlignmentTags::None);
        let write = |settings: &str, rows: &str| {
            std::fs::write(
                &path,
                format!(
                    "{}{settings}\n{LINE_PREFIX}not-json\n{}\n{rows}",
                    PileupOptions::SETTINGS_PREFIX,
                    PileupOptions::COLUMNS.join("\t")
                ),
            )
            .unwrap()
        };
        write("default", "");
        let table = read_tables_with_tags::<PileupOptions>(&[&path], tags).unwrap();
        assert!(table.alignment.is_none());
        write("not-settings", "");
        assert!(read_tables_with_tags::<PileupOptions>(&[&path], tags).is_err());
        write("default", "malformed-row\n");
        let error = read_tables_with_tags::<PileupOptions>(&[&path], tags).unwrap_err();
        assert!(format!("{error:#}").contains(&format!("{}:4", path.display())));
    }

    #[test]
    fn none_skips_alignment_lines_that_are_not_utf8() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("not-utf8.tsv");
        let mut bytes =
            format!("{}default\r\n{LINE_PREFIX}", PileupOptions::SETTINGS_PREFIX).into_bytes();
        bytes.extend_from_slice(b"{\"aligner\":\"\xff\"}\r\n");
        bytes.extend_from_slice(format!("{}\r\n", PileupOptions::COLUMNS.join("\t")).as_bytes());
        std::fs::write(&path, &bytes).unwrap();

        let tables =
            read_tables_with_tags::<PileupOptions>(&[&path], Some(&AlignmentTags::None)).unwrap();
        assert!(tables.alignment.is_none());
        assert_eq!(tables.options, PileupOptions::default());
        assert!(tables.rows.is_empty());
        // With provenance, the line must still be valid UTF-8.
        let at_line = |line: usize| format!("failed to read {}:{line}", path.display());
        for error in [
            read_tables::<PileupOptions>(&[&path]).unwrap_err(),
            observe_alignment_with_tags(&path, None).unwrap_err(),
        ] {
            let error = format!("{error:#}");
            assert!(error.contains(&at_line(2)), "{error}");
        }

        // Other prelude lines are still decoded without provenance.
        let mut bytes = PileupOptions::SETTINGS_PREFIX.as_bytes().to_vec();
        bytes.extend_from_slice(b"\xff\n");
        bytes.extend_from_slice(format!("{}\n", PileupOptions::COLUMNS.join("\t")).as_bytes());
        std::fs::write(&path, &bytes).unwrap();
        let error = read_tables_with_tags::<PileupOptions>(&[&path], Some(&AlignmentTags::None))
            .unwrap_err();
        let error = format!("{error:#}");
        assert!(error.contains(&at_line(1)), "{error}");
    }

    #[test]
    fn review_repeated_settings_are_rejected_even_without_provenance() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("repeated.tsv");
        for first in ["not-settings", "default"] {
            std::fs::write(
                &path,
                format!(
                    "{}{}\n{}default\n{}\n",
                    PileupOptions::SETTINGS_PREFIX,
                    first,
                    PileupOptions::SETTINGS_PREFIX,
                    PileupOptions::COLUMNS.join("\t")
                ),
            )
            .unwrap();
            for tags in [None, Some(&AlignmentTags::None)] {
                let error = read_tables_with_tags::<PileupOptions>(&[&path], tags).unwrap_err();
                let message = format!("{error:#}");
                let expected =
                    if first == "not-settings" { ":1 has malformed" } else { ":2 has a second" };
                assert!(message.contains(expected), "{message}");
            }
        }
    }

    #[test]
    fn duplicate_alignment_json_keys_are_rejected_unless_provenance_is_disabled() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("duplicate-keys.tsv");
        for json in [
            r#"{"aligner":"bwa","aligner":"other"}"#,
            r#"{"aligner":"bwa","aligner":"bwa"}"#,
            r#"{"aligner":"bwa","\u0061ligner":"bwa"}"#,
        ] {
            std::fs::write(
                &path,
                format!(
                    "{}default\n{LINE_PREFIX}{json}\n{}\n",
                    PileupOptions::SETTINGS_PREFIX,
                    PileupOptions::COLUMNS.join("\t")
                ),
            )
            .unwrap();
            for result in [
                read_tables::<PileupOptions>(&[&path]).map(|table| table.alignment),
                read_alignment(&[&path]),
            ] {
                let error = format!("{:#}", result.unwrap_err());
                assert!(error.contains("duplicate"), "{error}");
                assert!(error.contains(&path.display().to_string()), "{error}");
            }
            let tables =
                read_tables_with_tags::<PileupOptions>(&[&path], Some(&AlignmentTags::None))
                    .unwrap();
            assert!(tables.alignment.is_none());
            assert_eq!(tables.options, PileupOptions::default());
        }
    }

    #[test]
    fn duplicate_alignment_declarations_are_rejected_with_path_and_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("duplicate.tsv");
        for second in [r#"{"aligner":"bwa"}"#, r#"{"aligner":"other"}"#] {
            std::fs::write(
                &path,
                format!(
                    "{}default\n{LINE_PREFIX}{{\"aligner\":\"bwa\"}}\n{LINE_PREFIX}{second}\n{}\n",
                    PileupOptions::SETTINGS_PREFIX,
                    PileupOptions::COLUMNS.join("\t")
                ),
            )
            .unwrap();
            for result in [
                read_alignment(&[&path]),
                read_tables::<PileupOptions>(&[&path]).map(|t| t.alignment),
            ] {
                let error = format!("{:#}", result.unwrap_err());
                assert!(error.contains(&format!("{}:3", path.display())), "{error}");
                assert!(error.contains("alignment"), "{error}");
            }
            // `none` processes no provenance, as legacy scoring does, but still reads the table.
            let tables =
                read_tables_with_tags::<PileupOptions>(&[&path], Some(&AlignmentTags::None))
                    .unwrap();
            assert!(tables.alignment.is_none());
            assert_eq!(tables.options, PileupOptions::default());
        }
    }
}
