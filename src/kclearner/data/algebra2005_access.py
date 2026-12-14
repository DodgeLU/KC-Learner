"""Role-restricted access to the Algebra I 2005-2006 KDD release.

WP4-B1 scope. This module implements the *access boundary* only. It
opens exactly one archive member — the approved TRAIN member — and it
refuses every other member before any content is read.

Design rules that this module enforces:

* Explicit allowlisting. The authorized member name is the single
  entry of :data:`AUTHORIZED_TRAIN_MEMBER`. A filename blacklist is
  not used, because a blacklist cannot bound a request.
* The guard rejects a forbidden request *before* the member is
  opened. The rejection path never calls ``ZipFile.open`` and never
  touches the member's bytes.
* Archive directory metadata may be read to locate the authorized
  member. No other member's content is ever read, and the archive is
  never extracted wholesale.
* Every attempt is recorded, so the evidence can establish which
  members were actually opened.

The TEST and MASTER members of the release are sealed under the
current policy. They are named here only so that an explicit request
for them produces a precise, auditable rejection.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Iterator, Sequence

__all__ = [
    "Algebra2005AccessError",
    "AccessAttempt",
    "AccessLedger",
    "AUTHORIZED_TRAIN_MEMBER",
    "MASTER_MEMBER_NAME",
    "SEALED_MEMBER_NAMES",
    "TEST_MEMBER_NAME",
    "RoleRestrictedArchiveReader",
    "TRAIN_MEMBER_NAME",
]

TRAIN_MEMBER_NAME = "algebra_2005_2006_train.txt"

#: The official released TEST member. It carries features but no labels.
TEST_MEMBER_NAME = "algebra_2005_2006_test.txt"

#: The labelled counterpart member. It is the only source of the true
#: TEST responses and clocks in this release.
MASTER_MEMBER_NAME = "algebra_2005_2006_master.txt"

#: The one archive member this phase is authorized to open.
AUTHORIZED_TRAIN_MEMBER = TRAIN_MEMBER_NAME

#: Members that exist in the release but are sealed under the current
#: policy. They are never opened. Naming them makes an explicit
#: request for one fail with a precise reason instead of a generic
#: allowlist rejection.
SEALED_MEMBER_NAMES = (
    TEST_MEMBER_NAME,
    MASTER_MEMBER_NAME,
)


class Algebra2005AccessError(RuntimeError):
    """A requested source member is outside the authorized scope."""


@dataclass
class AccessAttempt:
    """One recorded request to open a source member.

    ``bytes_read`` is filled in when the member's stream is closed, so
    that the ledger records the bytes that were *actually* read and not
    an assumed member size.
    """

    member_name: str
    allowed: bool
    opened: bool
    reason: str
    bytes_read: int | None = None
    purpose: str | None = None

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "member_name": self.member_name,
            "allowed": self.allowed,
            "opened": self.opened,
            "reason": self.reason,
        }
        if self.bytes_read is not None:
            payload["bytes_read"] = self.bytes_read
        if self.purpose is not None:
            payload["purpose"] = self.purpose
        return payload


@dataclass
class AccessLedger:
    """The record of which source members were actually opened."""

    attempts: list[AccessAttempt] = field(default_factory=list)

    def record(
        self,
        member_name: str,
        *,
        allowed: bool,
        opened: bool,
        reason: str,
        bytes_read: int | None = None,
        purpose: str | None = None,
    ) -> None:
        self.attempts.append(
            AccessAttempt(
                member_name=member_name,
                allowed=allowed,
                opened=opened,
                reason=reason,
                bytes_read=bytes_read,
                purpose=purpose,
            )
        )

    @property
    def opened_member_names(self) -> tuple[str, ...]:
        """Names whose content was actually opened, in order."""

        return tuple(a.member_name for a in self.attempts if a.opened)

    @property
    def rejected_member_names(self) -> tuple[str, ...]:
        """Names that were refused, in order."""

        return tuple(a.member_name for a in self.attempts if not a.opened)

    def content_access_count(self, member_name: str) -> int:
        """How many times the content of ``member_name`` was opened."""

        return sum(
            1 for a in self.attempts if a.opened and a.member_name == member_name
        )

    def to_dict(self) -> dict[str, object]:
        sealed = {
            name: self.content_access_count(name) for name in SEALED_MEMBER_NAMES
        }
        return {
            "opened_member_names": list(self.opened_member_names),
            "rejected_member_names": list(self.rejected_member_names),
            "sealed_member_content_access_counters": sealed,
            "total_content_open_count": len(self.opened_member_names),
            "attempts": [a.to_dict() for a in self.attempts],
        }


def _archive_member_names(archive: zipfile.ZipFile) -> tuple[str, ...]:
    """Read the archive's directory listing.

    This reads central-directory metadata only. No member content is
    decompressed. It is used solely to locate the authorized TRAIN
    member and to give a precise diagnostic when it is absent.
    """

    return tuple(info.filename for info in archive.infolist())


class RoleRestrictedArchiveReader:
    """Open only the approved TRAIN member of an Algebra 2005 archive.

    The reader is deliberately narrow. It exposes one member and
    refuses everything else.

    WP4-D2-P1 extension
    --------------------

    The WP4-D2-P1 research-lead authorization opens the TEST and MASTER
    members **once each**, for TEST label materialization only. That
    authorization is expressed through the explicit
    ``additionally_authorized_members`` allowlist, never through a
    blacklist removal: the members stay in
    :data:`SEALED_MEMBER_NAMES`, and a request for one that is *not*
    explicitly authorized still fails before any byte is read.

    Every opened member records the number of bytes actually read and the
    purpose of the access, so that the access ledger can distinguish file
    content access from label acquisition, model scoring and predictive
    evaluation.
    """

    def __init__(
        self,
        archive_path: str | Path,
        *,
        authorized_member: str = AUTHORIZED_TRAIN_MEMBER,
        additionally_authorized_members: Sequence[str] = (),
        ledger: AccessLedger | None = None,
    ) -> None:
        self._archive_path = Path(archive_path)
        self._authorized_member = authorized_member
        self._authorized_members = frozenset(
            {authorized_member, *additionally_authorized_members}
        )
        self.ledger = ledger if ledger is not None else AccessLedger()

    # ------------------------------------------------------------------
    # guard
    # ------------------------------------------------------------------
    def _authorize(self, member_name: str) -> str:
        """Decide whether ``member_name`` may be opened.

        This runs before any content access. It never reads bytes.
        """

        if member_name in self._authorized_members:
            return member_name
        if member_name in SEALED_MEMBER_NAMES:
            self.ledger.record(
                member_name,
                allowed=False,
                opened=False,
                reason="sealed under the current access policy",
            )
            raise Algebra2005AccessError(
                f"{member_name!r} is sealed and was not opened"
            )
        if member_name != self._authorized_member:
            self.ledger.record(
                member_name,
                allowed=False,
                opened=False,
                reason="not in the authorized allowlist",
            )
            raise Algebra2005AccessError(
                f"{member_name!r} is not the authorized TRAIN member "
                f"{self._authorized_member!r} and was not opened"
            )
        return member_name

    # ------------------------------------------------------------------
    # member access
    # ------------------------------------------------------------------
    def member_names(self) -> tuple[str, ...]:
        """Archive directory listing. Metadata only, no content read."""

        with zipfile.ZipFile(self._archive_path) as archive:
            return _archive_member_names(archive)

    def has_authorized_member(self) -> bool:
        """Whether the authorized TRAIN member exists in the archive."""

        return self._authorized_member in self.member_names()

    def open_train_member(self) -> IO[str]:
        """Open the authorized TRAIN member as a text stream.

        The member is streamed, not extracted. No other member is
        touched. The returned stream owns the archive handle, so
        closing the stream closes the archive.
        """

        return self.open_member(self._authorized_member, purpose="TRAIN preparation")

    def open_member(self, member_name: str, *, purpose: str) -> IO[str]:
        """Open one explicitly authorized member as a text stream.

        The member must be inside the reader's explicit allowlist. The
        stream counts the bytes that were actually read, and the count
        and the purpose are recorded in the ledger when the stream is
        closed.
        """

        return io.TextIOWrapper(
            self.open_member_binary(member_name, purpose=purpose),
            encoding="utf-8",
            newline="",
        )

    def open_member_binary(self, member_name: str, *, purpose: str):
        """Open one explicitly authorized member as a binary stream.

        The stream counts and digests the bytes that were actually read.
        The count, the digest and the purpose are recorded in the ledger
        when the stream is closed, so that a single open of a member
        yields one ledger entry with the exact bytes that were seen.
        """

        self._authorize(member_name)
        archive = zipfile.ZipFile(self._archive_path)
        try:
            names = _archive_member_names(archive)
            if member_name not in names:
                self.ledger.record(
                    member_name,
                    allowed=False,
                    opened=False,
                    reason="authorized member absent from the archive",
                    purpose=purpose,
                )
                raise Algebra2005AccessError(
                    f"{member_name!r} is not present in "
                    f"{self._archive_path.name}"
                )
            binary = archive.open(member_name, "r")
        except BaseException:
            archive.close()
            raise
        return _HashingMemberStream(
            binary,
            archive,
            member_name=member_name,
            ledger=self.ledger,
            purpose=purpose,
        )

    def iter_train_lines(self) -> Iterator[str]:
        """Iterate the authorized TRAIN member's text lines."""

        with self.open_train_member() as handle:
            for line in handle:
                yield line

    def member_sha256(self, member_name: str, *, purpose: str) -> str:
        """SHA-256 of one explicitly authorized member's bytes.

        Only that member is hashed. This is a member-level digest, not a
        whole-archive digest.
        """

        self._authorize(member_name)
        digest = hashlib.sha256()
        bytes_read = 0
        with zipfile.ZipFile(self._archive_path) as archive:
            if member_name not in _archive_member_names(archive):
                self.ledger.record(
                    member_name,
                    allowed=False,
                    opened=False,
                    reason="authorized member absent from the archive",
                    purpose=purpose,
                )
                raise Algebra2005AccessError(
                    f"{member_name!r} is not present in {self._archive_path.name}"
                )
            with archive.open(member_name, "r") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
                    bytes_read += len(chunk)
            self.ledger.record(
                member_name,
                allowed=True,
                opened=True,
                reason="authorized member hashed",
                bytes_read=bytes_read,
                purpose=purpose,
            )
        return digest.hexdigest()

    def train_member_sha256(self) -> str:
        """SHA-256 of the authorized TRAIN member's bytes.

        Only the authorized member is hashed. This is a member-level
        digest, not a whole-archive digest.
        """

        return self.member_sha256(
            self._authorized_member, purpose="TRAIN preparation"
        )


class _HashingMemberStream:
    """A binary member stream that counts and digests the bytes it reads.

    It owns the archive handle, so closing it closes the archive. The
    ledger entry is written on close, with the exact byte count and the
    digest of the bytes that were actually read.
    """

    def __init__(
        self,
        binary: Any,
        archive: zipfile.ZipFile,
        *,
        member_name: str,
        ledger: AccessLedger | None,
        purpose: str | None,
    ) -> None:
        self._binary = binary
        self._archive = archive
        self._member_name = member_name
        self._ledger = ledger
        self._purpose = purpose
        self._digest = hashlib.sha256()
        self._bytes_read = 0
        self._recorded = False
        self._closed = False

    def __enter__(self) -> "_HashingMemberStream":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __iter__(self) -> Iterator[bytes]:
        while True:
            chunk = self._binary.read(1 << 20)
            if not chunk:
                return
            self._count(chunk)
            yield chunk

    def read(self, size: int = -1) -> bytes:
        chunk = self._binary.read(size)
        self._count(chunk)
        return chunk

    def readinto(self, buffer: Any) -> int:
        chunk = self._binary.read(len(buffer))
        self._count(chunk)
        buffer[: len(chunk)] = chunk
        return len(chunk)

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return False

    @property
    def closed(self) -> bool:
        return self._closed

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        raise OSError("the member stream has no file descriptor")

    def read1(self, size: int = -1) -> bytes:
        return self.read(size)

    def readline(self) -> bytes:
        chunk = self._binary.readline()
        self._count(chunk)
        return chunk

    def _count(self, chunk: bytes) -> None:
        self._digest.update(chunk)
        self._bytes_read += len(chunk)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._binary.close()
        finally:
            self._archive.close()
            self._record()

    def _record(self) -> None:
        if self._recorded or self._ledger is None:
            return
        self._recorded = True
        self._ledger.record(
            self._member_name,
            allowed=True,
            opened=True,
            reason="authorized member read",
            bytes_read=self._bytes_read,
            purpose=self._purpose,
        )

    @property
    def bytes_read(self) -> int:
        return self._bytes_read

    @property
    def sha256(self) -> str:
        return self._digest.hexdigest()


class _ArchiveTextStream:
    """A text stream that owns both the member and the archive."""

    def __init__(
        self,
        text: object,
        archive: zipfile.ZipFile,
        *,
        member_name: str | None = None,
        ledger: AccessLedger | None = None,
        purpose: str | None = None,
    ) -> None:
        self._text = text
        self._archive = archive
        self._member_name = member_name
        self._ledger = ledger
        self._purpose = purpose
        self._bytes_read = 0
        self._recorded = False

    def __enter__(self) -> "_ArchiveTextStream":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __iter__(self) -> Iterator[str]:
        return iter(self._text)

    def readline(self) -> str:
        line = self._text.readline()
        self._bytes_read += len(line.encode("utf-8"))
        return line

    def read(self, size: int = -1) -> str:
        chunk = self._text.read(size)
        self._bytes_read += len(chunk.encode("utf-8"))
        return chunk

    def close(self) -> None:
        try:
            self._text.close()
        finally:
            self._archive.close()
            self._record()

    def _record(self) -> None:
        if self._recorded or self._ledger is None or self._member_name is None:
            return
        self._recorded = True
        self._ledger.record(
            self._member_name,
            allowed=True,
            opened=True,
            reason="authorized member read",
            bytes_read=self._bytes_read,
            purpose=self._purpose,
        )
