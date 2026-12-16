"""True BM25 indexing and scoring over versioned PostgreSQL postings."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from uuid import UUID, uuid4

from sqlalchemy import and_, delete, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from atlas_rag.core.config import Settings, get_settings
from atlas_rag.db.models import (
    BM25ActiveIndex,
    BM25DocumentStat,
    BM25IndexVersion,
    BM25TermPosting,
    BM25TermStat,
    EvidenceItem,
    Workspace,
)
from atlas_rag.normalization.text import NORMALIZATION_VERSION, normalize_text
from atlas_rag.retrieval.contracts import EvidenceHit

TOKENIZER_VERSION = f"atlas-unicode-terms-v2:{NORMALIZATION_VERSION}"
INDEX_INSERT_BATCH_SIZE = 250
POSTING_FETCH_SIZE = 512
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06ff]")
_ARABIC_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670\u0640]")
_ARABIC_LETTER_NORM = str.maketrans({
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ى": "ي",
    "ة": "ه",
    "ؤ": "و",
    "ئ": "ي",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
})
_ARABIC_DIGIT_RE = re.compile(r"[٠-٩۰-۹]")
_ARABIC_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")


class BM25IndexBuildError(RuntimeError):
    """A BM25 index snapshot could not be built or published."""


class BM25QueryTooBroadError(RuntimeError):
    """A query matched more postings than the configured processing bound."""


@dataclass(frozen=True)
class BM25RefreshResult:
    index_version_id: UUID
    changed: bool
    document_count: int
    average_document_length: float
    tokenizer_version: str


def tokenize_text(value: str) -> list[str]:
    """Normalize bilingual text, case-fold Latin text, and retain Unicode letters/digits/marks.

    This deterministic rule intentionally performs no stemming or stop-word removal. Arabic
    diacritics stay attached to their word; punctuation and symbols delimit tokens.
    """
    if not isinstance(value, str):
        raise TypeError("BM25 text must be a string")
    normalized = normalize_text(value).casefold()
    tokens: list[str] = []
    current: list[str] = []
    for character in normalized:
        category = unicodedata.category(character)
        if category[0] in {"L", "N", "M"} or character == "_":
            current.append(character)
        elif current:
            tokens.append("".join(current))
            current.clear()
    if current:
        tokens.append("".join(current))
    return tokens


def normalize_bm25_tokens(tokens: list[str]) -> list[str]:
    """Normalize Arabic orthographic variants, digits, and common prefixes for BM25."""
    normalized_tokens: list[str] = []
    for token in tokens:
        if _ARABIC_CHAR_RE.search(token) or _ARABIC_DIGIT_RE.search(token):
            cleaned = _ARABIC_DIACRITICS_RE.sub("", token).translate(_ARABIC_LETTER_NORM)
            if not cleaned:
                continue
            normalized_tokens.append(cleaned)
            for prefix in _ARABIC_PREFIXES:
                if cleaned.startswith(prefix) and len(cleaned) - len(prefix) >= 3:
                    stem = cleaned[len(prefix) :]
                    if stem != cleaned:
                        normalized_tokens.append(stem)
                    break
        else:
            normalized_tokens.append(token)
    return normalized_tokens


def term_frequencies(value: str) -> Counter[str]:
    return Counter(normalize_bm25_tokens(tokenize_text(value)))


def document_length(frequencies: Counter[str]) -> int:
    return sum(frequencies.values())


def bm25_idf(document_count: int, document_frequency: int) -> float:
    if document_count < 0 or not 0 <= document_frequency <= document_count:
        raise ValueError("BM25 document and term frequencies are inconsistent.")
    return math.log1p((document_count - document_frequency + 0.5) / (document_frequency + 0.5))


def bm25_term_score(
    *,
    term_frequency: int,
    document_frequency: int,
    document_length: int,
    average_document_length: float,
    document_count: int,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    """Return Robertson-Sparck Jones BM25 with positive log1p IDF."""
    if term_frequency <= 0:
        return 0.0
    if document_count <= 0 or document_frequency <= 0 or document_frequency > document_count:
        raise ValueError("BM25 corpus statistics are inconsistent.")
    if document_length < term_frequency or average_document_length <= 0:
        raise ValueError("BM25 document length statistics are inconsistent.")
    if not math.isfinite(k1) or k1 <= 0 or not math.isfinite(b) or not 0 <= b <= 1:
        raise ValueError("BM25 parameters require k1 > 0 and 0 <= b <= 1.")
    length_normalizer = 1.0 - b + b * (document_length / average_document_length)
    saturation = term_frequency * (k1 + 1.0) / (term_frequency + k1 * length_normalizer)
    return bm25_idf(document_count, document_frequency) * saturation


def _fingerprint_evidence(session: Session, workspace_id: UUID) -> tuple[str, int]:
    digest = hashlib.sha256()
    count = 0
    statement = (
        select(EvidenceItem.id, EvidenceItem.content)
        .where(EvidenceItem.workspace_id == workspace_id)
        .order_by(EvidenceItem.id)
        .execution_options(yield_per=POSTING_FETCH_SIZE)
    )
    for evidence_id, content in session.execute(statement):
        digest.update(evidence_id.bytes)
        digest.update(b"\0")
        digest.update(content.encode("utf-8"))
        digest.update(b"\0")
        count += 1
    return digest.hexdigest(), count


def _index_tokenizer_version(fingerprint: str) -> str:
    # The existing schema has no corpus hash column; suffix the stable tokenizer ID with the
    # exact evidence snapshot fingerprint to make repeated refreshes detect unchanged corpora.
    return f"{TOKENIZER_VERSION}:sha256={fingerprint}"


def _workspace_lock_key(workspace_id: UUID) -> int:
    return int.from_bytes(hashlib.sha256(workspace_id.bytes).digest()[:8], "big", signed=True)


def _append_batch(
    session: Session,
    version_id: UUID,
    document_rows: list[dict[str, object]],
    posting_rows: list[dict[str, object]],
) -> None:
    if document_rows:
        session.execute(insert(BM25DocumentStat), document_rows)
        document_rows.clear()
    if posting_rows:
        session.execute(insert(BM25TermPosting), posting_rows)
        posting_rows.clear()


def _persist_failed_version(
    session: Session,
    *,
    version_id: UUID,
    workspace_id: UUID,
    tokenizer_version: str,
    document_count: int,
    average_document_length: float,
) -> None:
    session.rollback()
    try:
        session.add(
            BM25IndexVersion(
                id=version_id,
                workspace_id=workspace_id,
                tokenizer_version=tokenizer_version,
                document_count=document_count,
                average_document_length=average_document_length,
                status="failed",
            )
        )
        session.commit()
    except Exception:
        session.rollback()


def build_bm25_index(session: Session, workspace_id: UUID) -> BM25RefreshResult:
    """Build a complete snapshot and atomically publish its active pointer.

    Requires a clean Session so it can take a repeatable-read snapshot. A session-level
    PostgreSQL advisory lock is acquired before that snapshot to serialize workspace builds.
    On failure, the build transaction is rolled back and only a failed version marker is
    committed; the previous active pointer and all its rows remain intact.
    """
    if session.in_transaction():
        raise ValueError("BM25 index builds require a Session with no active transaction.")

    lock_key = _workspace_lock_key(workspace_id)
    locked = False
    version_id: UUID | None = None
    tokenizer_version = TOKENIZER_VERSION
    corpus_size = 0
    avg_length = 0.0
    try:
        session.execute(select(func.pg_advisory_lock(lock_key)))
        session.commit()
        locked = True

        session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
        workspace_exists = session.scalar(select(Workspace.id).where(Workspace.id == workspace_id))
        if workspace_exists is None:
            raise BM25IndexBuildError(f"Workspace {workspace_id} does not exist.")

        fingerprint, corpus_size = _fingerprint_evidence(session, workspace_id)
        tokenizer_version = _index_tokenizer_version(fingerprint)
        active = session.execute(
            select(BM25IndexVersion.id, BM25IndexVersion.document_count, BM25IndexVersion.average_document_length)
            .join(BM25ActiveIndex, BM25ActiveIndex.active_version_id == BM25IndexVersion.id)
            .where(
                BM25ActiveIndex.workspace_id == workspace_id,
                BM25IndexVersion.status == "published",
                BM25IndexVersion.tokenizer_version == tokenizer_version,
            )
        ).first()
        if active is not None:
            session.commit()
            return BM25RefreshResult(
                index_version_id=active.id,
                changed=False,
                document_count=active.document_count,
                average_document_length=active.average_document_length,
                tokenizer_version=tokenizer_version,
            )

        version_id = uuid4()
        version = BM25IndexVersion(
            id=version_id,
            workspace_id=workspace_id,
            tokenizer_version=tokenizer_version,
            status="building",
        )
        session.add(version)
        session.flush()

        document_rows: list[dict[str, object]] = []
        posting_rows: list[dict[str, object]] = []
        document_frequency: Counter[str] = Counter()
        total_length = 0
        built_documents = 0
        evidence_statement = (
            select(EvidenceItem.id, EvidenceItem.content)
            .where(EvidenceItem.workspace_id == workspace_id)
            .order_by(EvidenceItem.id)
            .execution_options(yield_per=POSTING_FETCH_SIZE)
        )
        for evidence_id, content in session.execute(evidence_statement):
            frequencies = term_frequencies(content)
            length = document_length(frequencies)
            total_length += length
            built_documents += 1
            document_rows.append(
                {
                    "index_version_id": version_id,
                    "evidence_id": evidence_id,
                    "document_length": length,
                }
            )
            for term, frequency in frequencies.items():
                posting_rows.append(
                    {
                        "index_version_id": version_id,
                        "term": term,
                        "evidence_id": evidence_id,
                        "term_frequency": frequency,
                    }
                )
                document_frequency[term] += 1
            if len(document_rows) >= INDEX_INSERT_BATCH_SIZE:
                _append_batch(session, version_id, document_rows, posting_rows)
        _append_batch(session, version_id, document_rows, posting_rows)

        avg_length = total_length / built_documents if built_documents else 0.0
        version.document_count = built_documents
        version.average_document_length = avg_length
        if document_frequency:
            term_stats = [
                {
                    "index_version_id": version_id,
                    "term": term,
                    "document_frequency": frequency,
                }
                for term, frequency in document_frequency.items()
            ]
            for offset in range(0, len(term_stats), INDEX_INSERT_BATCH_SIZE):
                session.execute(insert(BM25TermStat), term_stats[offset : offset + INDEX_INSERT_BATCH_SIZE])

        old_active_id = session.scalar(
            select(BM25ActiveIndex.active_version_id).where(BM25ActiveIndex.workspace_id == workspace_id)
        )
        if old_active_id is not None:
            session.execute(
                update(BM25IndexVersion)
                .where(BM25IndexVersion.id == old_active_id)
                .values(status="retired")
            )
        version.status = "published"
        version.published_at = func.now()
        pointer = insert(BM25ActiveIndex).values(
            workspace_id=workspace_id,
            active_version_id=version_id,
            published_at=func.now(),
        )
        session.execute(
            pointer.on_conflict_do_update(
                index_elements=[BM25ActiveIndex.workspace_id],
                set_={
                    "active_version_id": pointer.excluded.active_version_id,
                    "published_at": pointer.excluded.published_at,
                },
            )
        )
        session.commit()
        return BM25RefreshResult(
            index_version_id=version_id,
            changed=True,
            document_count=built_documents,
            average_document_length=avg_length,
            tokenizer_version=tokenizer_version,
        )
    except Exception as error:
        if version_id is not None:
            _persist_failed_version(
                session,
                version_id=version_id,
                workspace_id=workspace_id,
                tokenizer_version=tokenizer_version,
                document_count=corpus_size,
                average_document_length=avg_length,
            )
        else:
            session.rollback()
        if isinstance(error, BM25IndexBuildError):
            raise
        raise BM25IndexBuildError(f"BM25 index build failed for workspace {workspace_id}.") from error
    finally:
        if session.in_transaction():
            session.rollback()
        if locked:
            try:
                session.execute(select(func.pg_advisory_unlock(lock_key)))
                session.commit()
            except Exception:
                session.rollback()


def _rank_score_map(scores: dict[UUID, float], top_k: int) -> list[tuple[UUID, float]]:
    return sorted(scores.items(), key=lambda item: (-item[1], item[0].int))[:top_k]


def search_bm25(
    session: Session,
    workspace_id: UUID,
    query: str,
    *,
    top_k: int | None = None,
    source_id: UUID | None = None,
    document_id: UUID | None = None,
    settings: Settings | None = None,
) -> list[EvidenceHit]:
    """Score active-version postings with BM25 in Python using one MVCC-consistent SQL read."""
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    terms = tuple(dict.fromkeys(normalize_bm25_tokens(tokenize_text(query))))
    if not terms:
        return []

    config = settings or get_settings()
    limit = config.retrieval_top_k if top_k is None else top_k
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("top_k must be an integer between 1 and 100.")
    if len(terms) > config.bm25_max_query_terms:
        raise ValueError(f"Query has {len(terms)} unique terms; maximum is {config.bm25_max_query_terms}.")

    statement = (
        select(
            EvidenceItem,
            BM25TermPosting.term_frequency,
            BM25TermStat.document_frequency,
            BM25DocumentStat.document_length,
            BM25IndexVersion.document_count,
            BM25IndexVersion.average_document_length,
            BM25IndexVersion.id,
        )
        .join(BM25TermPosting, BM25TermPosting.evidence_id == EvidenceItem.id)
        .join(
            BM25DocumentStat,
            and_(
                BM25DocumentStat.index_version_id == BM25TermPosting.index_version_id,
                BM25DocumentStat.evidence_id == BM25TermPosting.evidence_id,
            ),
        )
        .join(
            BM25TermStat,
            and_(
                BM25TermStat.index_version_id == BM25TermPosting.index_version_id,
                BM25TermStat.term == BM25TermPosting.term,
            ),
        )
        .join(BM25IndexVersion, BM25IndexVersion.id == BM25TermPosting.index_version_id)
        .join(
            BM25ActiveIndex,
            and_(
                BM25ActiveIndex.active_version_id == BM25IndexVersion.id,
                BM25ActiveIndex.workspace_id == EvidenceItem.workspace_id,
            ),
        )
        .where(
            EvidenceItem.workspace_id == workspace_id,
            BM25IndexVersion.status == "published",
            BM25TermPosting.term.in_(terms),
        )
        .order_by(BM25TermPosting.evidence_id, BM25TermPosting.term)
        .limit(config.bm25_max_postings + 1)
        .execution_options(yield_per=POSTING_FETCH_SIZE)
    )
    if source_id is not None:
        statement = statement.where(EvidenceItem.source_id == source_id)
    if document_id is not None:
        statement = statement.where(EvidenceItem.document_id == document_id)

    scores: dict[UUID, float] = {}
    evidence_by_id: dict[UUID, EvidenceItem] = {}
    active_version_id: UUID | None = None
    rows_seen = 0
    for evidence, tf, df, length, corpus_count, average_length, version_id in session.execute(statement):
        rows_seen += 1
        if rows_seen > config.bm25_max_postings:
            raise BM25QueryTooBroadError(
                f"Query exceeded the configured limit of {config.bm25_max_postings} matching postings."
            )
        if not math.isfinite(average_length) or average_length <= 0:
            raise BM25IndexBuildError("Active BM25 version has invalid average document length statistics.")
        score = bm25_term_score(
            term_frequency=tf,
            document_frequency=df,
            document_length=length,
            average_document_length=average_length,
            document_count=corpus_count,
            k1=config.bm25_k1,
            b=config.bm25_b,
        )
        scores[evidence.id] = scores.get(evidence.id, 0.0) + score
        evidence_by_id[evidence.id] = evidence
        active_version_id = version_id

    return [
        EvidenceHit(
            evidence_id=evidence_id,
            workspace_id=evidence_by_id[evidence_id].workspace_id,
            score=score,
            channel="bm25",
            source_id=evidence_by_id[evidence_id].source_id,
            document_id=evidence_by_id[evidence_id].document_id,
            content=evidence_by_id[evidence_id].content,
            provenance=evidence_by_id[evidence_id].provenance,
            index_version_id=active_version_id,
        )
        for evidence_id, score in _rank_score_map(scores, limit)
    ]


def cleanup_obsolete_bm25_versions(
    session: Session,
    workspace_id: UUID,
    *,
    keep_retired: int = 1,
) -> int:
    """Delete old failed/retired snapshots; active readers retain their MVCC statement view."""
    if isinstance(keep_retired, bool) or not isinstance(keep_retired, int) or keep_retired < 0:
        raise ValueError("keep_retired must be a non-negative integer.")
    retained = (
        select(BM25IndexVersion.id)
        .where(
            BM25IndexVersion.workspace_id == workspace_id,
            BM25IndexVersion.status.in_(["retired", "failed"]),
        )
        .order_by(BM25IndexVersion.created_at.desc(), BM25IndexVersion.id.desc())
        .limit(keep_retired)
    )
    active_reference = select(BM25ActiveIndex.workspace_id).where(
        BM25ActiveIndex.workspace_id == workspace_id,
        BM25ActiveIndex.active_version_id == BM25IndexVersion.id,
    )
    deleted = session.execute(
        delete(BM25IndexVersion)
        .where(
            BM25IndexVersion.workspace_id == workspace_id,
            BM25IndexVersion.status.in_(["retired", "failed"]),
            BM25IndexVersion.id.not_in(retained),
            ~active_reference.exists(),
        )
        .returning(BM25IndexVersion.id)
    ).scalars().all()
    session.commit()
    return len(deleted)
