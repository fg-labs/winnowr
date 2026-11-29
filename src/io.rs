//! Reading text files that may be gzip- or BGZF-compressed, and writing tab-separated files.

use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

/// The empty block that ends a complete BGZF file (SAM/BAM specification, section 4.1.2).
pub const BGZF_EOF: [u8; 28] = [
    0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x06, 0x00, 0x42, 0x43, 0x02, 0x00,
    0x1b, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// Appends the BGZF blocks of a complete BGZF file to `out`, without its end-of-file block and
/// its first `skip` bytes (which must equal `expected_prefix`, e.g. a header written as its own
/// blocks). The blocks are copied through a fixed buffer, not read into memory.
///
/// # Errors
///
/// Returns an error if the file cannot be read, lacks the end-of-file block, or does not start
/// with `expected_prefix`.
pub fn append_bgzf_blocks<W: std::io::Write>(
    out: &mut W,
    path: &Path,
    expected_prefix: &[u8],
) -> Result<()> {
    let context = || format!("failed to read {}", path.display());
    let mut file = File::open(path).with_context(context)?;
    let length = file.metadata().with_context(context)?.len();
    let (prefix_length, eof_length) = (expected_prefix.len() as u64, BGZF_EOF.len() as u64);
    if length < eof_length {
        anyhow::bail!("{} is not a complete BGZF file", path.display());
    }
    file.seek(SeekFrom::Start(length - eof_length)).with_context(context)?;
    let mut tail = [0u8; BGZF_EOF.len()];
    file.read_exact(&mut tail).with_context(context)?;
    if tail != BGZF_EOF {
        anyhow::bail!("{} is not a complete BGZF file", path.display());
    }
    let mut prefix = vec![0u8; expected_prefix.len()];
    file.seek(SeekFrom::Start(0)).with_context(context)?;
    if length - eof_length < prefix_length
        || file.read_exact(&mut prefix).is_err()
        || prefix != expected_prefix
    {
        anyhow::bail!("{} does not start with the expected BGZF blocks", path.display());
    }
    let mut body = BufReader::new(file).take(length - eof_length - prefix_length);
    std::io::copy(&mut body, out).with_context(|| "failed to write BGZF blocks".to_string())?;
    Ok(())
}

/// The device and inode of an opened regular input file, independent of its later pathname.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct FileIdentity {
    device: u64,
    inode: u64,
}

impl FileIdentity {
    /// Identifies a regular file from its handle's metadata; streams have no file identity.
    fn from_metadata(metadata: &std::fs::Metadata) -> Option<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            metadata.is_file().then(|| Self { device: metadata.dev(), inode: metadata.ino() })
        }
        #[cfg(not(unix))]
        {
            let _ = metadata;
            None
        }
    }

    /// The identity of the regular file `path` currently names, following symlinks; `None` if
    /// it names none.
    pub(crate) fn of_path(path: &Path) -> Option<Self> {
        std::fs::metadata(path).ok().and_then(|metadata| Self::from_metadata(&metadata))
    }

    /// The identity of the regular file the descriptor `fd` refers to (e.g. standard input
    /// redirected from a file), read from the descriptor itself (`fstat`: no other descriptor is
    /// needed, and it is not seeked); `None` for a stream, or if it cannot be inspected.
    pub(crate) fn of_fd(fd: impl std::os::fd::AsFd) -> Option<Self> {
        #[cfg(unix)]
        {
            let stat = rustix::fs::fstat(fd).ok()?;
            let regular = rustix::fs::FileType::from_raw_mode(stat.st_mode)
                == rustix::fs::FileType::RegularFile;
            // As `std::os::unix::fs::MetadataExt` gives them, whatever their raw types.
            #[allow(clippy::unnecessary_cast, clippy::cast_sign_loss)]
            regular.then_some(Self { device: stat.st_dev as u64, inode: stat.st_ino as u64 })
        }
        #[cfg(not(unix))]
        {
            let _ = fd;
            None
        }
    }

    /// True if `path` currently names this regular file, following symlinks.
    #[cfg(test)]
    pub(crate) fn matches_path(&self, path: &Path) -> bool {
        Self::of_path(path).is_some_and(|identity| identity == *self)
    }
}

/// Opens text and returns the identity of the regular file supplying its bytes, if any.
///
/// Accepts plain text, gzip, BGZF (with or without its EOF block), and pipes.
///
/// # Errors
///
/// Returns an error if the file cannot be opened, its metadata cannot be read, or its compression
/// prefix cannot be read. Further read or decompression errors are reported by the reader.
pub fn open_text_with_identity<P: AsRef<Path>>(
    path: P,
) -> Result<(Box<dyn BufRead>, Option<FileIdentity>)> {
    let path = path.as_ref();
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    text_reader_with_identity(file, path)
}

/// Opens a bundled text input without waiting for a stream producer, rejecting nonregular
/// handles before reading even the compression prefix. Explicit streams use
/// [`open_text_with_identity`] instead.
///
/// # Errors
///
/// Returns an error if opening, metadata inspection, or prefix reading fails, or the opened
/// handle is not a regular file.
pub fn open_regular_text_with_identity<P: AsRef<Path>>(
    path: P,
) -> Result<(Box<dyn BufRead>, Option<FileIdentity>)> {
    let path = path.as_ref();
    let file = nonblocking_read()
        .open(path)
        .with_context(|| format!("failed to open {}", path.display()))?;
    anyhow::ensure!(
        file.metadata().with_context(|| format!("failed to inspect {}", path.display()))?.is_file(),
        "bundled region BED {} is not a regular file",
        path.display()
    );
    text_reader_with_identity(file, path)
}

/// Non-opening equality for existing physical inputs (including FIFOs) and repeated missing paths.
pub fn same_input_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(a), Ok(b)) = (std::fs::metadata(a), std::fs::metadata(b)) {
            return (a.dev(), a.ino()) == (b.dev(), b.ino());
        }
    }
    matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// Identifies and decompresses the same opened handle without reopening or seeking it.
/// `path` is used only for error messages.
fn text_reader_with_identity(
    file: File,
    path: &Path,
) -> Result<(Box<dyn BufRead>, Option<FileIdentity>)> {
    let context = || format!("failed to read {}", path.display());
    let identity = FileIdentity::from_metadata(&file.metadata().with_context(context)?);
    // Unlike winnowr's own tables, external BEDs remain readable when their producer omits the
    // BGZF EOF marker.
    Ok((sniffing_reader(file, path)?, identity))
}

/// A buffered reader of `reader` from its current position, decompressing it if it starts with
/// the gzip magic bytes, which are read without seeking (so `reader` may be a pipe). `path` only
/// names the input in errors.
///
/// # Errors
///
/// Returns an error if the magic bytes cannot be read. Further read or decompression errors are
/// reported by the reader.
fn sniffing_reader<R: Read + 'static>(reader: R, path: &Path) -> Result<Box<dyn BufRead>> {
    let (reader, gzip) = sniff(reader, path)?;
    Ok(decompressing(reader, gzip))
}

/// A stream whose first bytes were read to sniff its compression, replayed before the rest.
type Sniffed<R> = std::io::Chain<std::io::Cursor<Vec<u8>>, R>;

/// `reader` from its current position, and whether it starts with the gzip magic bytes, which
/// are read without seeking (so `reader` may be a pipe) and replayed. `path` only names the input
/// in errors.
///
/// # Errors
///
/// Returns an error if the magic bytes cannot be read.
fn sniff<R: Read>(mut reader: R, path: &Path) -> Result<(Sniffed<R>, bool)> {
    // A pipe may return only one byte per read. Collect both magic bytes, then replay them so
    // neither plain nor compressed readers lose their prefix, even on an empty or one-byte input.
    let mut prefix = Vec::with_capacity(2);
    Read::by_ref(&mut reader)
        .take(2)
        .read_to_end(&mut prefix)
        .with_context(|| format!("failed to read {}", path.display()))?;
    let gzip = prefix == [0x1f, 0x8b];
    Ok((std::io::Cursor::new(prefix).chain(reader), gzip))
}

/// [`sniffing_reader`] of a table streamed to winnowr (e.g. through a FIFO): a BGZF stream is
/// checked for its end-of-file block as it is read (see [`BgzfEofCheck`]), with a warning if it
/// ends without one, as it may be truncated. Plain and gzip streams have no such block.
///
/// # Errors
///
/// Returns the errors of [`sniffing_reader`].
fn table_stream_reader<R: Read + 'static>(reader: R, path: &Path) -> Result<Box<dyn BufRead>> {
    let (reader, gzip) = sniff(reader, path)?;
    if gzip {
        Ok(decompressing(BgzfEofCheck::new(reader, path), true))
    } else {
        Ok(decompressing(reader, false))
    }
}

/// A gzip-compressed stream that, as it is read, finds whether it is BGZF (its first member's
/// header has a `BC` subfield) and keeps its last bytes; when it ends, a BGZF stream that does
/// not end with the end-of-file block ([`BGZF_EOF`]) is warned of, once. Nothing is seeked.
struct BgzfEofCheck<R> {
    /// The compressed stream.
    reader: R,
    /// The path the stream was given as, to name it in the warning.
    path: PathBuf,
    /// The first member's header, as far as it is read, until it shows whether it is BGZF.
    header: Vec<u8>,
    /// Whether the stream is BGZF, once its first member's header shows it.
    bgzf: Option<bool>,
    /// The last (up to [`BGZF_EOF`]'s length) bytes read.
    tail: Vec<u8>,
    /// Whether the end of the stream has been seen.
    ended: bool,
}

impl<R: Read> BgzfEofCheck<R> {
    fn new(reader: R, path: &Path) -> Self {
        Self {
            reader,
            path: path.to_path_buf(),
            header: Vec::new(),
            bgzf: None,
            tail: Vec::with_capacity(BGZF_EOF.len()),
            ended: false,
        }
    }

    /// Takes the bytes of the first member's header from `data` (the next bytes read), until
    /// they show whether it is BGZF: its fixed 12 bytes, then (with an extra field) the field.
    fn observe_header(&mut self, mut data: &[u8]) {
        while self.bgzf.is_none() && !data.is_empty() {
            let needed = gzip_header_length(&self.header).unwrap_or(12);
            let take = needed.saturating_sub(self.header.len()).min(data.len());
            self.header.extend_from_slice(&data[..take]);
            data = &data[take..];
            if gzip_header_length(&self.header) == Some(self.header.len()) {
                // Without an extra field, there is no subfield to find.
                self.bgzf = Some(has_bgzf_subfield(&self.header[12..]).unwrap_or(false));
                self.header = Vec::new();
            }
        }
    }
}

/// The length of a gzip member's header up to the end of its extra field (its fixed 12 bytes, and
/// the field if `FEXTRA` is set), once its fixed bytes are in `header`.
fn gzip_header_length(header: &[u8]) -> Option<usize> {
    let fixed = header.get(..12)?;
    if fixed[3] & 4 == 0 {
        return Some(12);
    }
    Some(12 + usize::from(u16::from_le_bytes([fixed[10], fixed[11]])))
}

impl<R: Read> Read for BgzfEofCheck<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let read = self.reader.read(buf)?;
        if read == 0 {
            if !buf.is_empty() && !self.ended {
                self.ended = true;
                if self.bgzf == Some(true) && self.tail != BGZF_EOF {
                    log::warn!(
                        "{} has no BGZF end-of-file block: it may be truncated",
                        self.path.display()
                    );
                }
            }
            return Ok(0);
        }
        let data = &buf[..read];
        if self.bgzf.is_none() {
            self.observe_header(data);
        }
        self.tail.extend_from_slice(&data[data.len().saturating_sub(BGZF_EOF.len())..]);
        let excess = self.tail.len().saturating_sub(BGZF_EOF.len());
        self.tail.drain(..excess);
        Ok(read)
    }
}

/// A buffered reader of `reader`, decompressing it if `gzip`: BGZF and concatenated gzip are
/// both sequences of gzip members.
fn decompressing<'a, R: Read + 'a>(reader: R, gzip: bool) -> Box<dyn BufRead + 'a> {
    if gzip {
        Box::new(BufReader::new(flate2::read::MultiGzDecoder::new(reader)))
    } else {
        Box::new(BufReader::new(reader))
    }
}

/// Opens a plain, gzip or BGZF table that winnowr wrote (whatever its extension) and reads it from
/// its start, once (see [`TableInput`]).
///
/// # Errors
///
/// Returns the errors of [`TableInput::open`] and [`TableInput::into_reader_with_identity`].
#[cfg(test)]
pub fn open_table<P: AsRef<Path>>(path: P) -> Result<Box<dyn BufRead>> {
    TableInput::open(path.as_ref())?.into_reader()
}

/// The path that names standard input, as htslib reads it.
const STDIN: &str = "-";

/// Whether `path` is exactly [`STDIN`]: `Path` equality ignores a trailing separator, so `-/`
/// would be taken for it.
pub fn is_stdin(path: &Path) -> bool {
    path.as_os_str() == STDIN
}

/// Raises the soft limit on open files to `needed`, if it is lower, up to the hard limit (and, on
/// macOS, `OPEN_MAX`, the most `setrlimit` accepts there). Best effort: a limit that cannot be
/// raised is left as it is, and opening files beyond it fails as it would have.
pub fn raise_open_file_limit(needed: u64) {
    #[cfg(unix)]
    {
        use rustix::process::{Resource, Rlimit, getrlimit, setrlimit};
        let limit = getrlimit(Resource::Nofile);
        // `None` is unlimited.
        let Some(current) = limit.current else { return };
        let mut target = limit.maximum.map_or(needed, |maximum| needed.min(maximum));
        if cfg!(target_os = "macos") {
            target = target.min(10_240);
        }
        if target > current {
            let raised = Rlimit { current: Some(target), maximum: limit.maximum };
            if let Err(error) = setrlimit(Resource::Nofile, raised) {
                log::debug!(
                    "could not raise the open-file limit from {current} to {target}: {error}"
                );
            }
        }
    }
    #[cfg(not(unix))]
    let _ = needed;
}

/// Whether `error` was caused by the process running out of file descriptors (`EMFILE`).
#[must_use]
pub fn is_too_many_open_files(error: &anyhow::Error) -> bool {
    #[cfg(unix)]
    {
        error.chain().any(|cause| {
            cause
                .downcast_ref::<std::io::Error>()
                .and_then(std::io::Error::raw_os_error)
                .is_some_and(|code| code == rustix::io::Errno::MFILE.raw_os_error())
        })
    }
    #[cfg(not(unix))]
    {
        let _ = error;
        false
    }
}

/// A table input (e.g. a `--pileup` table), opened at most once: anything inspected before its
/// rows (e.g. its provenance prelude) and the rows themselves are read through that one handle,
/// so a path replaced in between is never read in its place.
///
/// The path is classified before it is opened, and again from the handle opened:
///
/// - A path that is a regular file is opened at once, without waiting for a stream's producer.
///   A regular handle has its compression checked, and is rejected if it is BGZF without the
///   end-of-file block: winnowr always writes it, so the table was truncated (e.g. a killed run).
///   [`TableInput::inspect`] reads its start and rewinds it;
///   [`TableInput::into_reader_with_identity`] reads it again from its start.
/// - If that handle is not a regular file (the path was replaced, e.g. by a FIFO, after it was
///   classified), it is kept, unread, for the row read, rather than closed: closing it would
///   break a producer its opening released.
/// - Anything else (e.g. a FIFO or process substitution, a missing path, or `-` for standard
///   input) is not opened until its rows are read, so its producer is never released early, and
///   is then read once, from its start. Its start cannot be checked without consuming it.
#[derive(Debug)]
pub struct TableInput {
    /// The path as given, which names the input in messages.
    path: PathBuf,
    /// The handle opened, if any.
    handle: TableHandle,
}

/// What [`TableInput`] has opened.
#[derive(Debug)]
enum TableHandle {
    /// Nothing: the path was not a regular file when classified. It is opened (waiting for a
    /// producer) when its rows are read.
    Deferred,
    /// A regular file at its start, gzip-compressed if `gzip` (a BGZF one with its end-of-file
    /// block).
    Regular { file: File, gzip: bool },
    /// A stream opened without waiting for a producer, for a path classified as a regular file.
    Raced(File),
}

impl TableInput {
    /// Opens `path` if it is a regular file (see [`TableInput`]).
    ///
    /// # Errors
    ///
    /// Returns an error if a path classified as a regular file cannot be opened or inspected, has
    /// a malformed gzip extra field, or is BGZF-compressed (whatever subfields precede `BC`)
    /// without the end-of-file block.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with(path, || {})
    }

    /// [`TableInput::open`], calling `before_open` between classifying the path and opening it
    /// (so tests can replace the path in between).
    pub(crate) fn open_with<F: FnOnce()>(path: &Path, before_open: F) -> Result<Self> {
        let handle = if !is_stdin(path) && is_regular_file(path) {
            before_open();
            let context = || format!("failed to open {}", path.display());
            let mut file = nonblocking_read().open(path).with_context(context)?;
            if file.metadata().with_context(context)?.is_file() {
                let gzip = check_compressed(&mut file, path)?;
                TableHandle::Regular { file, gzip }
            } else {
                TableHandle::Raced(file)
            }
        } else {
            TableHandle::Deferred
        };
        Ok(Self { path: path.to_path_buf(), handle })
    }

    /// The path the input was given as.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The identity of the regular file opened, which stays valid whatever its path names later;
    /// `None` for a stream, or an input not opened yet.
    #[must_use]
    pub fn identity(&self) -> Option<FileIdentity> {
        let TableHandle::Regular { file, .. } = &self.handle else { return None };
        file.metadata().ok().and_then(|metadata| FileIdentity::from_metadata(&metadata))
    }

    /// Whether the input is a stream that was opened, without waiting for its producer, for a
    /// path classified as a regular file (the path was replaced in between).
    #[must_use]
    pub fn is_raced(&self) -> bool {
        matches!(self.handle, TableHandle::Raced(_))
    }

    /// Calls `inspect` with a decompressing reader of a regular input from its start, then rewinds
    /// the input, so its rows are read from its start too. Its compression is checked again
    /// first, as [`TableInput::open`] checked it, so a file rewritten in place since (e.g. as BGZF)
    /// is read as it is now. `None`, without reading anything, if the input is not a regular file,
    /// as reading its start would consume it.
    ///
    /// # Errors
    ///
    /// Returns an error if the file fails the checks of [`TableInput::open`] again, from
    /// `inspect`, or if the file cannot be rewound.
    pub fn inspect<T>(
        &mut self,
        inspect: impl FnOnce(&mut dyn BufRead) -> Result<T>,
    ) -> Result<Option<T>> {
        let TableHandle::Regular { file, gzip } = &mut self.handle else { return Ok(None) };
        *gzip = check_compressed(file, &self.path)?;
        let inspected = inspect(&mut decompressing(&mut *file, *gzip));
        let rewound = file.rewind();
        // An inspection error explains more than a failure to rewind after it.
        let inspected = inspected?;
        rewound.with_context(|| format!("failed to read {}", self.path.display()))?;
        Ok(Some(inspected))
    }

    /// The reader of [`TableInput::into_reader_with_identity`], without the identity.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`TableInput::into_reader_with_identity`].
    #[cfg(test)]
    pub fn into_reader(self) -> Result<Box<dyn BufRead>> {
        self.into_reader_with_identity().map(|(reader, _)| reader)
    }

    /// A buffered reader of the input from its start, decompressing it if it is gzip- or
    /// BGZF-compressed, with the identity of the regular file whose handle supplies the rows (see
    /// [`FileIdentity`]): that of a regular file opened by [`TableInput::open`], or of a deferred
    /// input that is a regular file once opened here (e.g. a shard published after
    /// classification), or of standard input redirected from a regular file (still read as a
    /// stream); `None` for a stream. A regular file is checked again as [`TableInput::open`]
    /// checked it (so a BGZF table truncated in place since is rejected rather than read in
    /// part). A deferred input is opened now, waiting for a stream's producer, and is checked as
    /// [`TableInput::open`] checks one if its handle is a regular file. A BGZF stream that ends
    /// without its end-of-file block is read with a warning (see [`BgzfEofCheck`]).
    ///
    /// # Errors
    ///
    /// Returns an error if a deferred input cannot be opened or fails its checks, or a stream's
    /// first bytes cannot be read. Further read or decompression errors (e.g. a corrupt or
    /// truncated gzip member) are reported by the reader.
    pub fn into_reader_with_identity(self) -> Result<(Box<dyn BufRead>, Option<FileIdentity>)> {
        let path = &self.path;
        match self.handle {
            TableHandle::Regular { mut file, .. } => {
                let context = || format!("failed to inspect {}", path.display());
                let identity = FileIdentity::from_metadata(&file.metadata().with_context(context)?);
                let gzip = check_compressed(&mut file, path)?;
                Ok((decompressing(file, gzip), identity))
            }
            TableHandle::Raced(file) => {
                Ok((table_stream_reader(RacedStream::new(file), path)?, None))
            }
            // Standard input is read as a stream (it is not seeked) even when it is redirected
            // from a regular file, whose identity it then has.
            TableHandle::Deferred if is_stdin(path) => {
                let identity = FileIdentity::of_fd(std::io::stdin());
                Ok((table_stream_reader(std::io::stdin(), path)?, identity))
            }
            TableHandle::Deferred => {
                let context = || format!("failed to open {}", path.display());
                let mut file = File::open(path).with_context(context)?;
                let metadata = file.metadata().with_context(context)?;
                if metadata.is_dir() {
                    anyhow::bail!("failed to open {}: it is a directory", path.display());
                }
                if metadata.is_file() {
                    let identity = FileIdentity::from_metadata(&metadata);
                    let gzip = check_compressed(&mut file, path)?;
                    Ok((decompressing(file, gzip), identity))
                } else {
                    Ok((table_stream_reader(file, path)?, None))
                }
            }
        }
    }
}

/// A stream opened without waiting for its producer ([`TableHandle::Raced`]). Its first read
/// does not wait either: it returns what the producer has written, or, if no producer has opened
/// the stream, nothing, and the input ends there (so an evidence table read from it has no header
/// and is rejected, rather than waiting for a producer that may never come). Once a producer is
/// connected, reads wait for it, as reads of any stream do.
struct RacedStream {
    /// The stream.
    file: File,
    /// What its first read found.
    state: RacedState,
}

/// What the first read of a [`RacedStream`] found.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RacedState {
    /// Nothing yet: reads do not wait.
    Unread,
    /// A producer: reads wait for it.
    Connected,
    /// No producer: the input has ended.
    Ended,
}

impl RacedStream {
    fn new(file: File) -> Self {
        Self { file, state: RacedState::Unread }
    }
}

impl Read for RacedStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self.state {
            RacedState::Connected => return self.file.read(buf),
            RacedState::Ended => return Ok(0),
            // An empty read shows nothing about the producer.
            RacedState::Unread if buf.is_empty() => return Ok(0),
            RacedState::Unread => {}
        }
        match self.file.read(buf) {
            Ok(0) => {
                self.state = RacedState::Ended;
                Ok(0)
            }
            Ok(read) => {
                set_blocking(&self.file)?;
                self.state = RacedState::Connected;
                Ok(read)
            }
            // A producer is connected but has not written yet: wait for it from now on.
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                set_blocking(&self.file)?;
                self.state = RacedState::Connected;
                self.file.read(buf)
            }
            Err(error) => Err(error),
        }
    }
}

/// Clears `O_NONBLOCK` on `file`'s own open file description (see [`nonblocking_read`]), so its
/// reads wait for data.
///
/// # Errors
///
/// Returns an error if the descriptor's flags cannot be read or set.
fn set_blocking(file: &File) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use rustix::fs::{OFlags, fcntl_getfl, fcntl_setfl};
        let flags = fcntl_getfl(file)?;
        fcntl_setfl(file, flags.difference(OFlags::NONBLOCK))?;
    }
    #[cfg(not(unix))]
    let _ = file;
    Ok(())
}

/// Options to read a path classified as a regular file: it can become a FIFO after it was
/// classified, so never wait for a producer.
fn nonblocking_read() -> std::fs::OpenOptions {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    options
}

/// Checks an opened regular file and rewinds it: true if it is gzip-compressed, and an error if
/// it is BGZF (its first block has a `BC` subfield, wherever among its extra subfields) without
/// the end-of-file block. `path` only names the file in errors.
///
/// # Errors
///
/// Returns an error if the file cannot be read, has a malformed gzip extra field, or is
/// BGZF-compressed without the end-of-file block.
fn check_compressed(file: &mut File, path: &Path) -> Result<bool> {
    let context = || format!("failed to read {}", path.display());
    // From the start, whatever an earlier probe that failed part way left the offset at.
    file.rewind().with_context(context)?;
    let length = file.metadata().with_context(context)?.len();
    let mut prefix = [0u8; 12];
    let prefix_length = usize::try_from(length.min(prefix.len() as u64))?;
    file.read_exact(&mut prefix[..prefix_length]).with_context(context)?;
    let gzip = prefix[..2] == [0x1f, 0x8b];
    let bgzf = if prefix_length == prefix.len() && gzip && prefix[2] == 8 && prefix[3] & 4 != 0 {
        let mut extra = vec![0; usize::from(u16::from_le_bytes([prefix[10], prefix[11]]))];
        file.read_exact(&mut extra).with_context(context)?;
        has_bgzf_subfield(&extra)
            .with_context(|| format!("{} has a malformed gzip extra field", path.display()))?
    } else {
        false
    };
    if bgzf {
        let eof_length = BGZF_EOF.len() as u64;
        let mut tail = [0u8; BGZF_EOF.len()];
        let complete = length >= eof_length && {
            file.seek(SeekFrom::Start(length - eof_length)).with_context(context)?;
            file.read_exact(&mut tail).with_context(context)?;
            tail == BGZF_EOF
        };
        if !complete {
            anyhow::bail!(
                "{} is truncated (no BGZF end-of-file block): write it again",
                path.display()
            );
        }
    }
    file.rewind().with_context(context)?;
    Ok(gzip)
}

/// True if a gzip extra field (`extra`, its `XLEN` bytes) has a complete BGZF `BC` subfield,
/// walking each subfield, as other subfields may precede `BC` (SAM/BAM spec 4.1).
///
/// # Errors
///
/// Returns an error if a subfield overruns the field, or the field ends inside a subfield's
/// four-byte header.
pub fn has_bgzf_subfield(extra: &[u8]) -> Result<bool> {
    let mut bgzf = false;
    let mut rest = extra;
    while rest.len() >= 4 {
        let size = usize::from(u16::from_le_bytes([rest[2], rest[3]]));
        if size > rest.len() - 4 {
            anyhow::bail!("a gzip extra subfield overruns the field");
        }
        bgzf |= rest[..2] == *b"BC" && size == 2;
        rest = &rest[4 + size..];
    }
    if !rest.is_empty() {
        anyhow::bail!("the gzip extra field ends inside a subfield header");
    }
    Ok(bgzf)
}

/// True if `path` is a regular file: not, e.g., a pipe (process substitution), which reading
/// would consume, or a missing file.
pub fn is_regular_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file())
}

/// True if a regular file does not end with the BGZF end-of-file block (e.g. a BGZF file just
/// written, to check that it was finished). Files that cannot be checked (e.g. pipes, missing
/// files, or unreadable files) are assumed complete. Evidence tables are checked on the handle
/// their rows are read from instead (see [`TableInput`]).
///
/// # Errors
///
/// Returns an error if a path classified as regular is nonregular when opened (it was replaced,
/// e.g. by a FIFO, which is opened without waiting for a producer).
pub fn lacks_bgzf_eof(path: &Path) -> Result<bool> {
    lacks_bgzf_eof_with(path, || {})
}

/// Checks the EOF after calling `before_open` between classification and opening the path.
fn lacks_bgzf_eof_with<F: FnOnce()>(path: &Path, before_open: F) -> Result<bool> {
    if !is_regular_file(path) {
        return Ok(false);
    }
    before_open();
    let Ok(mut file) = nonblocking_read().open(path) else { return Ok(false) };
    let Ok(metadata) = file.metadata() else { return Ok(false) };
    if !metadata.is_file() {
        anyhow::bail!(
            "{} changed type while being opened: expected a regular file",
            path.display()
        );
    }
    let mut check = || -> std::io::Result<bool> {
        if metadata.len() < BGZF_EOF.len() as u64 {
            return Ok(true);
        }
        file.seek(SeekFrom::End(-(BGZF_EOF.len() as i64)))?;
        let mut tail = [0u8; BGZF_EOF.len()];
        file.read_exact(&mut tail)?;
        Ok(tail != BGZF_EOF)
    };
    Ok(check().unwrap_or(false))
}

/// Writes a TSV without overwriting any of the regular BED files actually consumed.
///
/// # Errors
///
/// Returns an error if the opened output is a protected BED or cannot be written.
pub fn write_tsv_protecting<I: Iterator<Item = Vec<String>>>(
    path: &Path,
    header: &[&str],
    rows: I,
    protected_beds: &[FileIdentity],
) -> Result<()> {
    let file = create_output(path, protected_beds)?;
    let mut out = std::io::BufWriter::new(file);
    writeln!(out, "{}", header.join("\t"))?;
    for row in rows {
        debug_assert_eq!(row.len(), header.len());
        writeln!(out, "{}", row.join("\t"))?;
    }
    out.flush().with_context(|| format!("failed to write {}", path.display()))
}

/// Opens an output without truncation, checks its handle against the consumed regular inputs
/// (e.g. region BEDs or evidence tables), then truncates that same handle. Path changes cannot
/// redirect the subsequent write to a protected input.
///
/// # Errors
///
/// Returns an error before truncation if the opened file is a protected input, or if it cannot be
/// opened, inspected or truncated. Without protected inputs, preserves ordinary file creation.
pub fn create_output(path: &Path, protected_beds: &[FileIdentity]) -> Result<File> {
    let context = || format!("failed to create {}", path.display());
    if protected_beds.is_empty() {
        return File::create(path).with_context(context);
    }
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .with_context(context)?;
    let metadata = file.metadata().with_context(context)?;
    if FileIdentity::from_metadata(&metadata)
        .is_some_and(|identity| protected_beds.contains(&identity))
    {
        anyhow::bail!(
            "the output {} is the input region BED or evidence table; write to another path",
            path.display()
        );
    }
    // Streams have no previous contents to truncate and remain valid output destinations.
    if metadata.is_file() {
        file.set_len(0).with_context(context)?;
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use flate2::Compression;
    use flate2::write::GzEncoder;
    use tempfile::TempDir;

    use super::*;

    #[cfg(unix)]
    #[test]
    fn guarded_output_writes_the_checked_handle_after_its_path_changes() {
        let dir = TempDir::new().unwrap();
        let bed = dir.path().join("input.bed");
        let output = dir.path().join("report.tsv");
        let moved = dir.path().join("moved.tsv");
        let original = b"chr1\t0\t100\n";
        std::fs::write(&bed, original).unwrap();
        let (_, identity) = open_text_with_identity(&bed).unwrap();
        let protected = [identity.unwrap()];
        std::fs::write(&output, b"old report contents").unwrap();
        let mut file = create_output(&output, &protected).unwrap();
        std::fs::rename(&output, &moved).unwrap();
        std::os::unix::fs::symlink(&bed, &output).unwrap();
        file.write_all(b"new report\n").unwrap();
        file.flush().unwrap();
        assert_eq!(std::fs::read(&bed).unwrap(), original);
        assert_eq!(std::fs::read(&moved).unwrap(), b"new report\n");
        let error = create_output(&output, &protected).unwrap_err().to_string();
        assert!(error.contains("is the input region BED"), "{error}");
        assert_eq!(std::fs::read(&bed).unwrap(), original);
    }

    /// The BGZF block(s) of `text`, without the end-of-file block, as htslib writes them.
    fn bgzf_block(text: &[u8]) -> Vec<u8> {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("block.gz");
        let mut writer = rust_htslib::bgzf::Writer::from_path(&path).unwrap();
        writer.write_all(text).unwrap();
        drop(writer);
        let bytes = std::fs::read(&path).unwrap();
        bytes.strip_suffix(&BGZF_EOF).unwrap().to_vec()
    }

    fn gzip(text: &[u8]) -> Vec<u8> {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(text).unwrap();
        encoder.finish().unwrap()
    }

    fn read_text(dir: &TempDir, bytes: &[u8]) -> Vec<u8> {
        let path = dir.path().join("in.txt");
        std::fs::write(&path, bytes).unwrap();
        let mut text = Vec::new();
        open_table(&path).unwrap().read_to_end(&mut text).unwrap();
        text
    }

    /// Reads all of `reader`.
    fn read_all(mut reader: impl Read) -> Vec<u8> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).unwrap();
        bytes
    }

    #[test]
    fn reads_plain_gzip_and_multi_member_text() {
        let dir = TempDir::new().unwrap();
        assert_eq!(read_text(&dir, b"a\nb\n"), b"a\nb\n");
        assert_eq!(read_text(&dir, b""), b"");
        assert_eq!(read_text(&dir, &gzip(b"a\nb\n")), b"a\nb\n");
        let members = [bgzf_block(b"a\n"), bgzf_block(b"b\n"), BGZF_EOF.to_vec()].concat();
        assert_eq!(read_text(&dir, &members), b"a\nb\n");
    }

    #[test]
    fn text_identity_reader_preserves_empty_short_and_long_inputs() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("input.bed");
        let long = b"chr1\t0\t5\n".repeat(10_000);
        for text in [b"".as_slice(), b"c", &[0x1f], long.as_slice()] {
            for bytes in [text.to_vec(), gzip(text)] {
                std::fs::write(&path, bytes).unwrap();
                let (mut reader, _) = open_text_with_identity(&path).unwrap();
                let mut actual = Vec::new();
                reader.read_to_end(&mut actual).unwrap();
                assert_eq!(actual, text);
            }
        }
        std::fs::write(&path, BGZF_EOF).unwrap();
        let (mut reader, _) = open_text_with_identity(&path).unwrap();
        let mut text = Vec::new();
        reader.read_to_end(&mut text).unwrap();
        assert!(text.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn text_identity_and_bytes_come_from_the_same_opened_handle() {
        let dir = TempDir::new().unwrap();
        let original = dir.path().join("original.bed");
        let other = dir.path().join("other.bed");
        let path = dir.path().join("input.bed");
        let alias = dir.path().join("alias.bed");
        for bytes in [
            b"chr1\t0\t5\n".to_vec(),
            gzip(b"chr1\t0\t5\n"),
            [gzip(b"chr1\t"), gzip(b"0\t5\n")].concat(),
            [bgzf_block(b"chr1\t0\t5\n"), BGZF_EOF.to_vec()].concat(),
            bgzf_block(b"chr1\t0\t5\n"),
        ] {
            std::fs::write(&original, bytes).unwrap();
            std::fs::write(&other, b"chr2\t0\t9\n").unwrap();
            std::os::unix::fs::symlink(&original, &path).unwrap();
            std::fs::hard_link(&original, &alias).unwrap();
            let (mut reader, identity) = open_text_with_identity(&path).unwrap();
            let opened = File::open(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            std::os::unix::fs::symlink(&other, &path).unwrap();
            // Construct another reader after retargeting, so even its metadata and magic-byte
            // detection must use the supplied handle, not a second observation of the path.
            let (mut raced_reader, raced_identity) =
                text_reader_with_identity(opened, &path).unwrap();
            assert_eq!(raced_identity, identity);
            for reader in [&mut reader, &mut raced_reader] {
                let mut text = String::new();
                reader.read_to_string(&mut text).unwrap();
                assert_eq!(text, "chr1\t0\t5\n");
            }
            let identity = identity.expect("a regular BED has an identity");
            assert!(identity.matches_path(&alias));
            assert!(!identity.matches_path(&path));
            std::fs::remove_file(&path).unwrap();
            std::fs::remove_file(&alias).unwrap();
        }
    }

    #[test]
    fn tables_without_the_bgzf_eof_block_are_rejected() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("table.tsv.gz");
        std::fs::write(&path, [bgzf_block(b"a\n"), BGZF_EOF.to_vec()].concat()).unwrap();
        let mut text = String::new();
        open_table(&path).unwrap().read_to_string(&mut text).unwrap();
        assert_eq!(text, "a\n");
        std::fs::write(&path, bgzf_block(b"a\n")).unwrap();
        let message = open_table(&path).err().unwrap().to_string();
        assert!(
            message
                .ends_with("table.tsv.gz is truncated (no BGZF end-of-file block): write it again"),
            "{message}"
        );
        // Plain text and plain gzip have no end-of-file block to check.
        std::fs::write(&path, gzip(b"a\n")).unwrap();
        assert!(open_table(&path).is_ok());
        let plain = dir.path().join("table.tsv");
        std::fs::write(&plain, b"a\n").unwrap();
        assert!(open_table(&plain).is_ok());
    }

    /// A table read from a pipe (e.g. `--strlen <(...)`) is read once, from its start, whatever
    /// its compression, with no file identity. The reader and writer are separate processes under
    /// one deadline, so a missed read fails, not hangs.
    #[cfg(unix)]
    #[rstest::rstest]
    fn tables_are_read_from_a_pipe(
        #[values("plain", "gzip", "concatenated", "bgzf")] format: &str,
    ) {
        let dir = TempDir::new().unwrap();
        let fifo = dir.path().join("table.fifo");
        let status = std::process::Command::new("mkfifo").arg(&fifo).status().unwrap();
        assert!(status.success());
        let mut processes = crate::testing::TestProcesses::default();
        for role in ["reader", "writer"] {
            let envs = [
                ("WINNOWR_IO_FIFO_ROLE", std::ffi::OsStr::new(role)),
                ("WINNOWR_IO_FIFO", fifo.as_os_str()),
                ("WINNOWR_IO_FIFO_FORMAT", std::ffi::OsStr::new(format)),
            ];
            // A log each: the two run at once.
            let log = dir.path().join(format!("{role}.log"));
            processes.spawn_test("io::tests::fifo_table_child", envs, &log);
        }
        processes.wait_for_success(std::time::Duration::from_secs(10));
    }

    /// Child of [`tables_are_read_from_a_pipe`]: one end of its pipe.
    #[cfg(unix)]
    #[test]
    fn fifo_table_child() {
        let Some(role) = std::env::var_os("WINNOWR_IO_FIFO_ROLE") else { return };
        let fifo = std::env::var_os("WINNOWR_IO_FIFO").unwrap();
        let format = std::env::var("WINNOWR_IO_FIFO_FORMAT").unwrap();
        if role == "writer" {
            std::fs::write(fifo, crate::testing::encoded_table(&format, b"a\nb\n")).unwrap();
        } else {
            let input = TableInput::open(Path::new(&fifo)).unwrap();
            let (reader, identity) = input.into_reader_with_identity().unwrap();
            assert_eq!(read_all(reader), b"a\nb\n");
            // A stream has no file identity.
            assert_eq!(identity, None);
        }
        crate::testing::child_body_ran();
    }

    /// What [`TableInput::inspect`] reads of the table at `path`, to its end.
    fn read_regular(path: &Path) -> Result<Option<Vec<u8>>> {
        TableInput::open(path)?.inspect(|reader| {
            let mut bytes = Vec::new();
            reader.read_to_end(&mut bytes)?;
            Ok(bytes)
        })
    }

    #[test]
    fn regular_tables_are_decompressed_from_their_start() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("table.tsv.gz");
        let mut long = b"#a long first line, longer than the prefix used to detect gzip\n".to_vec();
        long.extend_from_slice(b"b\n");
        let bgzf = [bgzf_block(b"a\n"), bgzf_block(b"b\n"), BGZF_EOF.to_vec()].concat();
        for (bytes, expected) in [
            (Vec::new(), b"".to_vec()),
            (b"a".to_vec(), b"a".to_vec()),
            (vec![0x1f], vec![0x1f]),
            (long.clone(), long.clone()),
            (gzip(&long), long.clone()),
            ([gzip(b"a\n"), gzip(b"b\n")].concat(), b"a\nb\n".to_vec()),
            (bgzf, b"a\nb\n".to_vec()),
            (BGZF_EOF.to_vec(), Vec::new()),
        ] {
            std::fs::write(&path, &bytes).unwrap();
            assert_eq!(read_regular(&path).unwrap(), Some(expected.clone()), "{bytes:?}");
            // Rows decode as the prelude does, from the start, after an inspection read to the
            // end.
            let mut input = TableInput::open(&path).unwrap();
            let inspected = input.inspect(|reader| Ok(read_all(reader))).unwrap();
            assert_eq!(inspected.as_ref(), Some(&expected), "{bytes:?}");
            assert_eq!(read_all(input.into_reader().unwrap()), expected, "{bytes:?}");
        }
    }

    /// A reader that fails with the error of another read.
    struct Failing(Option<std::io::Error>);

    impl Read for Failing {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(self.0.take().unwrap_or_else(|| std::io::Error::other("read after an error")))
        }
    }

    /// Retained-handle readers must consume every member and reject corruption, not just a
    /// missing BGZF sentinel. Every fixture opens; the corruption must surface while decoding.
    #[test]
    fn retained_gzip_readers_reject_corrupt_and_truncated_members() {
        type Open = fn(&Path) -> Result<Box<dyn BufRead>>;
        let readers: [(&str, Open); 4] = [
            ("table", |path| open_table(path)),
            // What inspection reads, then rewinds for the rows, decodes alike.
            ("inspected table", |path| {
                let mut input = TableInput::open(path)?;
                let inspected = input
                    .inspect(|reader| {
                        let mut bytes = Vec::new();
                        Ok(reader.read_to_end(&mut bytes).map(|_| bytes))
                    })?
                    .expect("regular test fixture");
                let mut rows = Vec::new();
                let rows = input.into_reader()?.read_to_end(&mut rows).map(|_| rows);
                match (inspected, rows) {
                    (Ok(inspected), Ok(rows)) => {
                        assert_eq!(inspected, rows);
                        Ok(Box::new(std::io::Cursor::new(inspected)))
                    }
                    (Err(error), Err(_)) => Ok(Box::new(BufReader::new(Failing(Some(error))))),
                    other => panic!("inspection and rows disagree: {other:?}"),
                }
            }),
            ("identity text", |path| open_text_with_identity(path).map(|(reader, _)| reader)),
            ("regular identity text", |path| {
                open_regular_text_with_identity(path).map(|(reader, _)| reader)
            }),
        ];
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("corrupt.tsv.gz");
        // Two members, so a reader that stops after the first fails the valid control.
        let good = [gzip(b"a\n"), gzip(b"b\n")].concat();
        std::fs::write(&path, &good).unwrap();
        for (name, open) in readers {
            let mut decoded = Vec::new();
            open(&path).unwrap().read_to_end(&mut decoded).unwrap();
            assert_eq!(decoded, b"a\nb\n", "{name}");
        }
        let mut bad_method = good.clone();
        bad_method[2] = 0;
        let mut bad_body = good.clone();
        bad_body[10] = 0x07; // A final DEFLATE block with the reserved block type.
        let mut bad_crc = good.clone();
        let crc = bad_crc.len() - 8;
        bad_crc[crc] ^= 1;
        let mut bad_size = good.clone();
        let size = bad_size.len() - 4;
        bad_size[size] ^= 1;
        let mut bad_bgzf_crc = bgzf_block(b"a\nb\n");
        let crc = bad_bgzf_crc.len() - 8;
        bad_bgzf_crc[crc] ^= 1;
        let cases = [
            ("compression method", bad_method),
            ("reserved block type", bad_body),
            ("CRC", bad_crc.clone()),
            ("ISIZE", bad_size),
            ("missing body", good[..10].to_vec()),
            ("truncated body", good[..good.len() - 9].to_vec()),
            ("truncated trailer", good[..good.len() - 1].to_vec()),
            ("bad later member", [good.clone(), bad_crc].concat()),
            ("truncated later member", [good.clone(), good[..good.len() - 1].to_vec()].concat()),
            ("trailing garbage", [good, b"bad".to_vec()].concat()),
            ("BGZF CRC with valid sentinel", [bad_bgzf_crc, BGZF_EOF.to_vec()].concat()),
        ];
        for (case, bytes) in cases {
            std::fs::write(&path, bytes).unwrap();
            for (name, open) in readers {
                let mut reader = open(&path)
                    .unwrap_or_else(|error| panic!("{name}, {case}: open failed: {error:#}"));
                let error = reader
                    .read_to_end(&mut Vec::new())
                    .expect_err(&format!("{name} accepted {case}"));
                assert!(
                    matches!(
                        error.kind(),
                        std::io::ErrorKind::InvalidInput
                            | std::io::ErrorKind::InvalidData
                            | std::io::ErrorKind::UnexpectedEof
                    ),
                    "{name}, {case}: unexpected error {error}"
                );
            }
        }
    }

    #[rstest::rstest]
    #[case::none(&[], Some(false))]
    #[case::bc(&[b'B', b'C', 2, 0, 0x1b, 0], Some(true))]
    #[case::xy_then_bc(&[b'X', b'Y', 0, 0, b'B', b'C', 2, 0, 0x1b, 0], Some(true))]
    #[case::other(&[b'X', b'Y', 2, 0, 1, 2], Some(false))]
    #[case::bc_of_another_length(&[b'B', b'C', 1, 0, 0x1b], Some(false))]
    #[case::overrun(&[b'B', b'C', 4, 0, 0x1b, 0], None)]
    #[case::partial_header(&[b'B', b'C', 2, 0, 0x1b, 0, b'X'], None)]
    fn bgzf_subfields_are_walked_within_the_field(
        #[case] extra: &[u8],
        #[case] expected: Option<bool>,
    ) {
        assert_eq!(has_bgzf_subfield(extra).ok(), expected);
    }

    /// A gzip extra field whose subfield overruns it is malformed, named with the table.
    #[test]
    fn a_malformed_gzip_extra_field_is_an_error() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("table.tsv.gz");
        let mut bytes = vec![0x1f, 0x8b, 8, 4, 0, 0, 0, 0, 0, 0xff, 6, 0];
        bytes.extend_from_slice(&[b'B', b'C', 9, 0, 0, 0]);
        bytes.extend_from_slice(&[0; 32]);
        std::fs::write(&path, bytes).unwrap();
        for error in [open_table(&path).err().unwrap(), read_regular(&path).unwrap_err()] {
            let message = format!("{error:#}");
            assert!(message.contains("malformed gzip extra field"), "{message}");
            assert!(message.contains(&path.display().to_string()), "{message}");
        }
    }

    #[test]
    fn review_bgzf_with_an_extra_subfield_before_bc_checks_eof() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("extra.bgz");
        let mut block = bgzf_block(b"a\n");
        // Insert a legal, zero-length gzip extra subfield before BC; update XLEN and BSIZE.
        block.splice(12..12, [b'X', b'Y', 0, 0]);
        block[10..12].copy_from_slice(&10u16.to_le_bytes());
        let bsize = u16::try_from(block.len() - 1).unwrap();
        block[20..22].copy_from_slice(&bsize.to_le_bytes());
        std::fs::write(&path, [&block[..], &BGZF_EOF].concat()).unwrap();
        assert_eq!(read_regular(&path).unwrap().unwrap(), b"a\n");
        std::fs::write(&path, block).unwrap();
        let error = read_regular(&path).unwrap_err().to_string();
        assert!(error.contains("no BGZF end-of-file block"), "{error}");
    }

    /// Rows are read with the same BGZF detection as the preflight: a block whose `BC` follows
    /// another subfield is BGZF, so its missing end-of-file block is an error here too.
    #[test]
    fn open_table_detects_bgzf_with_an_extra_subfield_before_bc() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("extra.bgz");
        let mut block = bgzf_block(b"a\n");
        block.splice(12..12, [b'X', b'Y', 0, 0]);
        block[10..12].copy_from_slice(&10u16.to_le_bytes());
        let bsize = u16::try_from(block.len() - 1).unwrap();
        block[20..22].copy_from_slice(&bsize.to_le_bytes());
        std::fs::write(&path, [&block[..], &BGZF_EOF].concat()).unwrap();
        let mut text = String::new();
        open_table(&path).unwrap().read_to_string(&mut text).unwrap();
        assert_eq!(text, "a\n");
        std::fs::write(&path, block).unwrap();
        let error = open_table(&path).err().expect("a BGZF table without its EOF block");
        assert!(error.to_string().contains("no BGZF end-of-file block"), "{error:#}");
    }

    /// Inspection and the rows read the file opened and checked, from its start, whatever the
    /// path names when they read it (here, after each replacement, a BGZF file without the
    /// end-of-file block).
    #[rstest::rstest]
    fn table_inputs_read_the_file_they_checked(
        #[values("plain", "gzip", "concatenated", "bgzf")] format: &str,
    ) {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("table.tsv.gz");
        let moved = dir.path().join("moved.tsv.gz");
        std::fs::write(&path, crate::testing::encoded_table(format, b"checked\nrows\n")).unwrap();
        let replace = |text: &[u8]| {
            let staged = dir.path().join("staged.tsv.gz");
            std::fs::write(&staged, bgzf_block(text)).unwrap();
            std::fs::rename(&staged, &path).unwrap();
        };
        let mut input = TableInput::open(&path).unwrap();
        std::fs::rename(&path, &moved).unwrap();
        replace(b"replaced before inspection\n");
        let mut first = String::new();
        input.inspect(|reader| Ok(reader.read_line(&mut first)?)).unwrap().unwrap();
        assert_eq!(first, "checked\n");
        replace(b"replaced before the rows\n");
        assert_eq!(read_all(input.into_reader().unwrap()), b"checked\nrows\n");
    }

    /// The identity returned with the rows is that of the handle that supplies them: of a
    /// regular file opened at classification, and of a deferred input that is a regular file
    /// once opened for its rows. (A stream has none: see [`tables_are_read_from_a_pipe`].)
    #[cfg(unix)]
    #[test]
    fn rows_are_read_with_the_identity_of_the_regular_file_supplying_them() {
        let dir = TempDir::new().unwrap();
        let identity_of =
            |path: &Path| FileIdentity::from_metadata(&std::fs::metadata(path).unwrap()).unwrap();
        let regular = dir.path().join("regular.tsv");
        std::fs::write(&regular, b"a\n").unwrap();
        let (reader, identity) =
            TableInput::open(&regular).unwrap().into_reader_with_identity().unwrap();
        assert_eq!(read_all(reader), b"a\n");
        assert_eq!(identity, Some(identity_of(&regular)));
        let deferred = dir.path().join("deferred.tsv");
        let input = TableInput::open(&deferred).unwrap();
        assert_eq!(input.identity(), None);
        std::fs::write(&deferred, b"b\n").unwrap();
        let (reader, identity) = input.into_reader_with_identity().unwrap();
        assert_eq!(read_all(reader), b"b\n");
        assert_eq!(identity, Some(identity_of(&deferred)));
    }

    /// A table read from standard input redirected from a regular file has that file's identity
    /// (so the output is checked not to be it), and is read as a stream; from a pipe, none.
    #[cfg(unix)]
    #[test]
    fn standard_input_redirected_from_a_file_has_its_identity() {
        let dir = TempDir::new().unwrap();
        let table = dir.path().join("table.tsv");
        std::fs::write(&table, b"a\nb\n").unwrap();
        let mut processes = crate::testing::TestProcesses::default();
        processes.spawn_test_with_stdin(
            "io::tests::standard_input_identity_child",
            [("WINNOWR_STDIN_IDENTITY_CHILD", table.as_os_str())],
            &dir.path().join("child.log"),
            std::process::Stdio::from(File::open(&table).unwrap()),
        );
        processes.spawn_test_with_stdin(
            "io::tests::standard_input_identity_child",
            [("WINNOWR_STDIN_IDENTITY_CHILD", std::ffi::OsStr::new(""))],
            &dir.path().join("pipe.log"),
            // A pipe whose writer is closed: it ends at once.
            std::process::Stdio::from(std::io::pipe().unwrap().0),
        );
        processes.wait_for_success(std::time::Duration::from_secs(10));
    }

    /// Child of [`standard_input_redirected_from_a_file_has_its_identity`]: reads the table on
    /// its standard input, expecting the identity of the file named by its environment (none if
    /// empty, for a pipe, which is closed at once).
    #[cfg(unix)]
    #[test]
    fn standard_input_identity_child() {
        let Some(expected) = std::env::var_os("WINNOWR_STDIN_IDENTITY_CHILD") else { return };
        let (reader, identity) =
            TableInput::open(Path::new(STDIN)).unwrap().into_reader_with_identity().unwrap();
        if expected.is_empty() {
            assert_eq!(identity, None);
            assert_eq!(read_all(reader), b"");
        } else {
            assert_eq!(identity, FileIdentity::of_path(Path::new(&expected)));
            assert!(identity.is_some());
            assert_eq!(read_all(reader), b"a\nb\n");
        }
        crate::testing::child_body_ran();
    }

    /// Only exactly `-` is standard input: `-/` (equal to it as a `Path`) is a named input,
    /// which fails to open.
    #[test]
    fn only_exactly_dash_is_standard_input() {
        assert!(is_stdin(Path::new("-")));
        assert!(!is_stdin(Path::new("-/")));
        let error = TableInput::open(Path::new("-/"))
            .unwrap()
            .into_reader_with_identity()
            .err()
            .expect("-/ names no file")
            .to_string();
        assert!(error.starts_with("failed to open -/"), "{error}");
    }

    /// A descriptor (e.g. standard input) that refers to a regular file has that file's
    /// identity, read without seeking it; a pipe has none.
    #[cfg(unix)]
    #[test]
    fn a_descriptor_has_the_identity_of_the_regular_file_it_refers_to() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("table.tsv");
        std::fs::write(&path, b"a\nb\n").unwrap();
        let mut file = File::open(&path).unwrap();
        let mut first = [0u8; 2];
        file.read_exact(&mut first).unwrap();
        assert_eq!(FileIdentity::of_fd(&file), FileIdentity::of_path(&path));
        assert!(FileIdentity::of_fd(&file).is_some());
        assert_eq!(file.stream_position().unwrap(), 2);
        let (reader, _writer) = std::io::pipe().unwrap();
        assert_eq!(FileIdentity::of_fd(&reader), None);
    }

    /// Opening the input happens after its classification: a path that becomes a missing file
    /// in between fails to open, rather than being taken for a stream.
    #[test]
    fn a_path_removed_after_classification_fails_to_open() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("table.tsv");
        std::fs::write(&path, b"a\n").unwrap();
        let error = TableInput::open_with(&path, || std::fs::remove_file(&path).unwrap())
            .unwrap_err()
            .to_string();
        assert!(error.starts_with("failed to open"), "{error}");
    }

    /// A read-only file in a read-only directory is inspected and read in place. (Run as root,
    /// the modes do not restrict access, and this only shows that nothing else is needed.)
    #[cfg(unix)]
    #[test]
    fn read_only_tables_are_read_in_place() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::new().unwrap();
        let mount = dir.path().join("read-only");
        std::fs::create_dir(&mount).unwrap();
        let path = mount.join("table.tsv.gz");
        std::fs::write(&path, crate::testing::encoded_table("bgzf", b"a\nb\n")).unwrap();
        /// Restores write access to the directory when dropped, even as a failure unwinds, so it
        /// can be removed.
        struct Writable<'a>(&'a Path);
        impl Drop for Writable<'_> {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(self.0, std::fs::Permissions::from_mode(0o755));
            }
        }
        let mode = |path: &Path, mode| {
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
        };
        mode(&path, 0o444);
        let _writable = Writable(&mount);
        mode(&mount, 0o555);
        let mut input = TableInput::open(&path).unwrap();
        let inspected = input.inspect(|reader| Ok(read_all(reader))).unwrap();
        let rows = read_all(input.into_reader().unwrap());
        assert_eq!(inspected.as_deref(), Some(&b"a\nb\n"[..]));
        assert_eq!(rows, b"a\nb\n");
    }

    #[test]
    fn regular_tables_without_the_bgzf_eof_block_are_rejected() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("table.tsv.gz");
        for bytes in [bgzf_block(b"a\n"), [bgzf_block(b"a\n"), BGZF_EOF[..27].to_vec()].concat()] {
            std::fs::write(&path, bytes).unwrap();
            let message = read_regular(&path).unwrap_err().to_string();
            assert!(message.ends_with("is truncated (no BGZF end-of-file block): write it again"));
        }
        // A missing file is not a regular file; scoring reports it when it reads the table.
        assert!(read_regular(&dir.path().join("missing")).unwrap().is_none());
    }

    /// A pipe is never opened, which would consume it (or release and then break its writer).
    /// Run in a child, so a regression that waits for a writer fails, not hangs.
    #[cfg(unix)]
    #[test]
    fn pipes_are_not_regular_tables() {
        let dir = TempDir::new().unwrap();
        let fifo = dir.path().join("table.fifo");
        assert!(std::process::Command::new("mkfifo").arg(&fifo).status().unwrap().success());
        let log = dir.path().join("child.log");
        let mut processes = crate::testing::TestProcesses::default();
        let envs = [("WINNOWR_IO_UNREAD_FIFO", &fifo)];
        processes.spawn_test("io::tests::unread_pipe_child", envs, &log);
        processes.wait_for_success(std::time::Duration::from_secs(10));
    }

    /// Child of [`pipes_are_not_regular_tables`].
    #[cfg(unix)]
    #[test]
    fn unread_pipe_child() {
        let Some(fifo) = std::env::var_os("WINNOWR_IO_UNREAD_FIFO") else { return };
        let fifo = Path::new(&fifo);
        // A producer's open waits for a reader's: if either helper opened the FIFO (even without
        // blocking), the producer would be released.
        let producer = {
            let fifo = fifo.to_path_buf();
            std::thread::spawn(move || std::fs::OpenOptions::new().write(true).open(fifo))
        };
        // Let the producer reach its blocking open first, so an open by a helper releases it.
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(!producer.is_finished());
        assert!(read_regular(fifo).unwrap().is_none());
        assert!(!lacks_bgzf_eof(fifo).unwrap());
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(!producer.is_finished(), "a helper opened the FIFO");
        // Release the producer.
        let _reader = {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new().read(true).custom_flags(libc::O_NONBLOCK).open(fifo)
        }
        .unwrap();
        producer.join().unwrap().unwrap();
        crate::testing::child_body_ran();
    }

    /// A path replaced by a FIFO between its classification (as a regular file) and its opening
    /// is kept open, unread by inspection, and its rows are read once from that handle: the
    /// producer its opening released supplies them, whatever their compression. With no
    /// producer, the input is empty rather than waited for. Run in a child, so a regression that
    /// reopens the path (and waits for a writer) fails, not hangs.
    #[cfg(unix)]
    #[rstest::rstest]
    fn a_path_replaced_by_a_pipe_before_opening_is_read_from_the_retained_pipe(
        #[values("plain", "gzip", "concatenated", "bgzf", "none")] format: &str,
    ) {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("table.tsv");
        std::fs::write(&path, crate::testing::encoded_table("bgzf", b"regular\n")).unwrap();
        let log = dir.path().join("child.log");
        let mut processes = crate::testing::TestProcesses::default();
        let envs = [
            ("WINNOWR_IO_RACED_PATH", path.as_os_str()),
            ("WINNOWR_IO_RACED_FORMAT", std::ffi::OsStr::new(format)),
        ];
        processes.spawn_test("io::tests::raced_regular_table_child", envs, &log);
        processes.wait_for_success(std::time::Duration::from_secs(10));
    }

    /// Child of [`a_path_replaced_by_a_pipe_before_opening_is_read_from_the_retained_pipe`].
    #[cfg(unix)]
    #[test]
    fn raced_regular_table_child() {
        let Some(path) = std::env::var_os("WINNOWR_IO_RACED_PATH") else { return };
        let path = Path::new(&path);
        let format = std::env::var("WINNOWR_IO_RACED_FORMAT").unwrap();
        let mut producer = None;
        let replace = || {
            std::fs::remove_file(path).unwrap();
            assert!(std::process::Command::new("mkfifo").arg(path).status().unwrap().success());
            if format != "none" {
                // Connect the producer before the input is opened, as a producer waiting in its
                // open is: a reader held meanwhile lets the producer's open return at once.
                use std::os::unix::fs::OpenOptionsExt;
                let held = std::fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_NONBLOCK)
                    .open(path)
                    .unwrap();
                producer = Some(std::fs::OpenOptions::new().write(true).open(path).unwrap());
                drop(held);
            }
        };
        let mut input = TableInput::open_with(path, replace).unwrap();
        let inspected = input.inspect(|_| -> Result<()> { panic!("a stream was inspected") });
        assert!(inspected.unwrap().is_none());
        let Some(mut producer) = producer else {
            // No producer: the input ends at once, rather than waiting for one, and stays ended
            // though one connects later (its open returns at once, as the input holds the pipe).
            let reader = input.into_reader().unwrap();
            let mut late = std::fs::OpenOptions::new().write(true).open(path).unwrap();
            late.write_all(b"late\n").unwrap();
            drop(late);
            assert!(read_all(reader).is_empty());
            crate::testing::child_body_ran();
            return;
        };
        // Written only after the open, and more than a pipe holds, so the reader must wait for
        // the producer to read it all. The producer closes the pipe when it is done.
        let text = b"from the pipe\n".repeat(20_000);
        let data = crate::testing::encoded_table(&format, &text);
        let writer = std::thread::spawn(move || producer.write_all(&data).unwrap());
        let rows = read_all(input.into_reader().unwrap());
        writer.join().unwrap();
        assert!(rows == text, "read {} bytes of {}", rows.len(), text.len());
        crate::testing::child_body_ran();
    }

    /// Bytes come from the opened handle, even once the path names a pipe. Run in a child, so a
    /// regression that reads the path again (and waits for a writer) fails, not hangs.
    #[cfg(unix)]
    #[test]
    fn an_opened_regular_table_is_read_after_its_path_is_replaced_by_a_pipe() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("table.tsv.gz");
        std::fs::write(&path, [bgzf_block(b"a\n"), BGZF_EOF.to_vec()].concat()).unwrap();
        let log = dir.path().join("child.log");
        let mut processes = crate::testing::TestProcesses::default();
        let envs = [("WINNOWR_IO_OPENED_PATH", &path)];
        processes.spawn_test("io::tests::opened_regular_table_child", envs, &log);
        processes.wait_for_success(std::time::Duration::from_secs(10));
    }

    /// Child of [`an_opened_regular_table_is_read_after_its_path_is_replaced_by_a_pipe`].
    #[cfg(unix)]
    #[test]
    fn opened_regular_table_child() {
        let Some(path) = std::env::var_os("WINNOWR_IO_OPENED_PATH") else { return };
        let path = Path::new(&path);
        let mut input = TableInput::open(path).unwrap();
        std::fs::remove_file(path).unwrap();
        assert!(std::process::Command::new("mkfifo").arg(path).status().unwrap().success());
        let inspected = input.inspect(|reader| Ok(read_all(reader))).unwrap();
        assert_eq!(inspected.as_deref(), Some(&b"a\n"[..]));
        assert_eq!(read_all(input.into_reader().unwrap()), b"a\n");
        crate::testing::child_body_ran();
    }

    #[test]
    fn appends_the_blocks_of_a_bgzf_file() {
        let dir = TempDir::new().unwrap();
        let (header, body) = (bgzf_block(b"#h\n"), bgzf_block(b"a\n"));
        let path = dir.path().join("shard.gz");
        std::fs::write(&path, [header.clone(), body.clone(), BGZF_EOF.to_vec()].concat()).unwrap();
        let mut out = Vec::new();
        append_bgzf_blocks(&mut out, &path, &header).unwrap();
        assert_eq!(out, body);
        let message = append_bgzf_blocks(&mut Vec::new(), &path, &body).unwrap_err().to_string();
        assert!(message.ends_with("does not start with the expected BGZF blocks"), "{message}");
        std::fs::write(&path, [header.clone(), body].concat()).unwrap();
        let message = append_bgzf_blocks(&mut Vec::new(), &path, &header).unwrap_err().to_string();
        assert!(message.ends_with("is not a complete BGZF file"), "{message}");
        std::fs::write(&path, &BGZF_EOF[..4]).unwrap();
        let message = append_bgzf_blocks(&mut Vec::new(), &path, &[]).unwrap_err().to_string();
        assert!(message.ends_with("is not a complete BGZF file"), "{message}");
        // The prefix may not overlap the end-of-file block.
        std::fs::write(&path, BGZF_EOF).unwrap();
        let message =
            append_bgzf_blocks(&mut Vec::new(), &path, &BGZF_EOF).unwrap_err().to_string();
        assert!(message.ends_with("does not start with the expected BGZF blocks"), "{message}");
    }

    #[test]
    fn detects_a_missing_bgzf_eof_block() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("in.bed.gz");
        std::fs::write(&path, [bgzf_block(b"a\n"), BGZF_EOF.to_vec()].concat()).unwrap();
        assert!(!lacks_bgzf_eof(&path).unwrap());
        std::fs::write(&path, bgzf_block(b"a\n")).unwrap();
        assert!(lacks_bgzf_eof(&path).unwrap());
        std::fs::write(&path, b"").unwrap();
        assert!(lacks_bgzf_eof(&path).unwrap());
        assert!(!lacks_bgzf_eof(&dir.path().join("missing.gz")).unwrap());
    }

    #[test]
    fn eof_check_still_skips_a_file_that_cannot_be_opened() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("removed.gz");
        std::fs::write(&path, BGZF_EOF).unwrap();
        assert!(!lacks_bgzf_eof_with(&path, || std::fs::remove_file(&path).unwrap()).unwrap());
    }

    /// `-` is standard input, read once whatever its compression, as htslib read it, even when
    /// a file named `-` exists. Run in a child, whose standard input is the table.
    #[cfg(unix)]
    #[rstest::rstest]
    fn dash_is_standard_input(#[values("plain", "bgzf")] format: &str) {
        let dir = TempDir::new().unwrap();
        let table = dir.path().join("table");
        std::fs::write(&table, crate::testing::encoded_table(format, b"a\nb\n")).unwrap();
        let mut processes = crate::testing::TestProcesses::default();
        processes.spawn_test_with_stdin(
            "io::tests::stdin_table_child",
            [("WINNOWR_IO_STDIN_DIR", dir.path())],
            &dir.path().join("child.log"),
            std::fs::File::open(&table).unwrap().into(),
        );
        processes.wait_for_success(std::time::Duration::from_secs(10));
    }

    /// Child of [`dash_is_standard_input`].
    #[cfg(unix)]
    #[test]
    fn stdin_table_child() {
        let Some(dir) = std::env::var_os("WINNOWR_IO_STDIN_DIR") else { return };
        // A file named `-` in the working directory is not read.
        std::env::set_current_dir(dir).unwrap();
        std::fs::write("-", b"not standard input\n").unwrap();
        let mut input = TableInput::open(Path::new("-")).unwrap();
        assert!(input.inspect(|_| Ok(())).unwrap().is_none());
        assert_eq!(read_all(input.into_reader().unwrap()), b"a\nb\n");
        crate::testing::child_body_ran();
    }

    /// A directory given as a table fails to open, naming it.
    #[test]
    fn a_directory_is_not_a_table() {
        let dir = TempDir::new().unwrap();
        let error = format!("{:#}", open_table(dir.path()).err().unwrap());
        assert!(error.ends_with("it is a directory"), "{error}");
    }

    /// The soft open-file limit is raised to what is needed, within the hard limit, and never
    /// lowered. Run in a child, as the limit is the process's: other tests may raise it too.
    #[cfg(unix)]
    #[test]
    fn the_open_file_limit_is_raised_within_the_hard_limit() {
        let dir = TempDir::new().unwrap();
        let mut processes = crate::testing::TestProcesses::default();
        processes.spawn_test(
            "io::tests::open_file_limit_child",
            [("WINNOWR_IO_LIMIT_CHILD", "1")],
            &dir.path().join("child.log"),
        );
        processes.wait_for_success(std::time::Duration::from_secs(10));
    }

    /// Child of [`the_open_file_limit_is_raised_within_the_hard_limit`].
    #[cfg(unix)]
    #[test]
    fn open_file_limit_child() {
        use rustix::process::{Resource, getrlimit};
        if std::env::var_os("WINNOWR_IO_LIMIT_CHILD").is_none() {
            return;
        }
        let before = getrlimit(Resource::Nofile);
        raise_open_file_limit(1);
        assert_eq!(getrlimit(Resource::Nofile).current, before.current);
        // An unlimited soft limit is never raised: the no-op above is all there is to check.
        let Some(current) = before.current else {
            crate::testing::child_body_ran();
            return;
        };
        let wanted = current + 16;
        raise_open_file_limit(wanted);
        let after = getrlimit(Resource::Nofile).current.unwrap();
        let ceiling = before.maximum.map_or(wanted, |maximum| wanted.min(maximum));
        let ceiling = if cfg!(target_os = "macos") { ceiling.min(10_240) } else { ceiling };
        assert_eq!(after, ceiling.max(current));
        crate::testing::child_body_ran();
    }

    /// A table whose compression probe fails part way (here, a gzip extra field malformed in
    /// place after opening) fails again, the same way, when inspected again: each probe starts
    /// from the file's start, not where the last one stopped.
    #[test]
    fn a_failed_compression_probe_fails_again_from_the_start() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("table.tsv.gz");
        std::fs::write(&path, b"plain\n").unwrap();
        let mut input = TableInput::open(&path).unwrap();
        // FEXTRA with a 4-byte field holding a subfield that claims 255 bytes.
        let mut header = vec![0x1f, 0x8b, 8, 4, 0, 0, 0, 0, 0, 255, 4, 0];
        header.extend_from_slice(&[b'B', b'C', 255, 0]);
        header.extend_from_slice(b"rest of the member");
        std::fs::write(&path, &header).unwrap();
        for _ in 0..2 {
            let error = input.inspect(|reader| Ok(read_all(reader))).unwrap_err().to_string();
            assert!(error.contains("malformed gzip extra field"), "{error}");
        }
    }

    /// A plain table rewritten in place (the same file) as BGZF after it was opened is inspected,
    /// and read, decompressed.
    #[test]
    fn a_table_rewritten_in_place_as_bgzf_after_opening_is_inspected_decompressed() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("table.tsv.gz");
        std::fs::write(&path, b"plain\n").unwrap();
        let mut input = TableInput::open(&path).unwrap();
        let identity = input.identity();
        std::fs::write(&path, crate::testing::encoded_table("bgzf", b"a\nb\n")).unwrap();
        assert_eq!(input.identity(), identity);
        let inspected = input.inspect(|reader| Ok(read_all(reader))).unwrap();
        assert_eq!(inspected.as_deref(), Some(&b"a\nb\n"[..]));
        assert_eq!(read_all(input.into_reader().unwrap()), b"a\nb\n");
    }

    /// A BGZF table truncated in place (the same file) after it was opened and checked is
    /// rejected when its rows are read, rather than read in part.
    #[test]
    fn a_table_truncated_in_place_after_opening_is_rejected() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("table.tsv.gz");
        std::fs::write(&path, crate::testing::encoded_table("bgzf", b"a\nb\n")).unwrap();
        let mut input = TableInput::open(&path).unwrap();
        assert!(input.inspect(|reader| Ok(read_all(reader))).unwrap().is_some());
        let length = std::fs::metadata(&path).unwrap().len();
        // Drop the end-of-file block, leaving complete members, which decode without error.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(length - BGZF_EOF.len() as u64)
            .unwrap();
        let error = input.into_reader().err().expect("a truncated table must be rejected");
        assert!(error.to_string().contains("no BGZF end-of-file block"), "{error:#}");
    }

    #[test]
    fn missing_file_is_an_error() {
        let dir = TempDir::new().unwrap();
        let message = format!("{:#}", open_table(dir.path().join("no.bed")).err().unwrap());
        assert!(message.starts_with("failed to open") && message.contains("no.bed"), "{message}");
    }
}
