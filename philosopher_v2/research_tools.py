"""Sandboxed Internet & Literature Research Engine for Philosopher v4.0.

Supports BOTH live HTTPS research mode AND deterministic offline replay mode
over ``philosopher_v2/offline_research_index.json`` plus repo-jailed local KB
BM25 search:
  - ``search_arxiv: <query>``     Official ``https://export.arxiv.org/api/query`` (Atom XML)
  - ``search_openalex: <query>``  Official ``https://api.openalex.org/works`` (JSON)
  - ``fetch_url: <url>``          Strictly allowlisted HTTPS research domains ONLY,
                                  SSRF IP/DNS protection, 10s timeout, 256 KB cap,
                                  and clean HTML-to-text extraction
  - ``search_local_kb: <query>``  Pure-Python BM25 over ``docs/*.md``, ``LAB_NOTEBOOK.md``,
                                  and ``learning/*.md`` (strictly path-jailed)
  - ``propose_upgrade: <json>``   Schema validation + strict anti-hallucination citation
                                  guard requiring every cited source to appear in the
                                  current session's ``<obs>`` ledger

Security & hygiene invariants:
  - Zero ``eval``/``exec``/``compile``/``subprocess``/dynamic ``__import__``.
  - Zero hardcoded IPv4 literals, emails, or local user paths.
  - Every redirect hop is re-validated against the HTTPS allowlist + DNS IP filter.
"""

from __future__ import annotations

import ipaddress
import json
import math
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Sequence

from philosopher_v2.tool_sandbox import (
    ToolResult,
    ToolSandbox,
    parse_strict_json,
)

# ---------------------------------------------------------------------------
# Security Constants & Allowlists
# ---------------------------------------------------------------------------

ALLOWED_RESEARCH_DOMAINS: frozenset[str] = frozenset(
    {
        "arxiv.org",
        "export.arxiv.org",
        "api.openalex.org",
        "en.wikipedia.org",
        "huggingface.co",
        "aclanthology.org",
        "openreview.net",
        "raw.githubusercontent.com",
    }
)

VALID_MUTATION_TYPES: frozenset[str] = frozenset(
    {
        "architecture",
        "routing",
        "optimizer",
        "objective",
        "tokenizer",
        "memory",
        "abstention",
        "curriculum",
        "tooling",
        "wsp",
        "rsi_loop",
    }
)

HTTP_TIMEOUT_SECONDS = 10.0
MAX_FETCH_BYTES = 256 * 1024  # 256 KB strict cap
MAX_REDIRECTS = 3
USER_AGENT = "PhilosopherMicroRSI-Research/4.0 (+https://github.com/Manageriii/philosopher-micro-rsi)"

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OFFLINE_INDEX_PATH = Path(__file__).resolve().parent / "offline_research_index.json"

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.]*[a-z0-9]|[a-z0-9]+")
_ARXIV_ID_RE = re.compile(r"^(?:arxiv:)?(\d{4}\.\d{4,5})(?:v\d+)?$", re.IGNORECASE)
_ARXIV_URL_RE = re.compile(
    r"^https?://(?:export\.)?arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?$",
    re.IGNORECASE,
)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was", "were",
        "be", "been", "for", "on", "with", "that", "this", "by", "as", "at", "from",
        "it", "its", "we", "our", "they", "their", "can", "may", "into", "via", "using",
        "used", "use", "based", "towards", "toward", "how", "what", "which", "when",
        "where", "why", "not", "no", "but", "than", "then", "also", "such", "more",
        "most", "have", "has", "had", "does", "do", "did", "will", "would", "should",
    }
)


class ResearchSecurityError(ValueError):
    """Raised when a URL, IP address, or filesystem path violates sandbox policy."""


# ---------------------------------------------------------------------------
# SSRF-Safe URL Validation & Bounded HTTPS Client
# ---------------------------------------------------------------------------

def is_forbidden_ip(ip_str: str) -> bool:
    """Returns True if ``ip_str`` is private, loopback, link-local, reserved, or non-global."""
    try:
        addr = ipaddress.ip_address(ip_str.strip())
    except ValueError:
        return True
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    ):
        return True
    if not addr.is_global:
        return True
    return False


def _resolve_and_verify_host_ips(hostname: str) -> list[str]:
    """Resolves DNS for ``hostname`` and blocks any private/loopback/link-local address."""
    try:
        infos = socket.getaddrinfo(hostname, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ResearchSecurityError(f"DNS resolution failed for {hostname!r}: {exc}") from exc
    ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        ip_str = str(sockaddr[0])
        if is_forbidden_ip(ip_str):
            raise ResearchSecurityError(f"SSRF blocked: {hostname!r} resolved to non-global IP")
        ips.append(ip_str)
    if not ips:
        raise ResearchSecurityError(f"DNS resolution returned no addresses for {hostname!r}")
    return ips


def validate_research_url(url: str, *, resolve_dns: bool = False) -> str:
    """Strictly validates a research URL against the HTTPS domain allowlist & SSRF checks."""
    raw = url.strip()
    if not raw or len(raw) > 2048:
        raise ResearchSecurityError("Empty or overlong URL")
    if any(ch in raw for ch in ("\r", "\n", "\x00")):
        raise ResearchSecurityError("Control characters forbidden in URL")

    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme.lower() != "https":
        raise ResearchSecurityError(f"Only HTTPS URLs are allowed (got {parsed.scheme!r})")
    if parsed.username is not None or parsed.password is not None:
        raise ResearchSecurityError("Embedded URL credentials are forbidden")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ResearchSecurityError("URL missing hostname")

    # Reject raw IP literals immediately (covers loopback, link-local, private IPv4/IPv6).
    try:
        ipaddress.ip_address(host)
        raise ResearchSecurityError("Direct IP address URLs are forbidden (SSRF protection)")
    except ValueError:
        pass

    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local") or host.endswith(".internal"):
        raise ResearchSecurityError(f"Local/internal host {host!r} is forbidden")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ResearchSecurityError("Invalid URL port") from exc
    if port is not None and port != 443:
        raise ResearchSecurityError(f"Non-HTTPS port {port} is forbidden")

    if host not in ALLOWED_RESEARCH_DOMAINS:
        raise ResearchSecurityError(
            f"Domain {host!r} is not in allowlisted research domains"
        )

    if resolve_dns:
        _resolve_and_verify_host_ips(host)

    return raw


class _SafeHTTPSRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validates every redirect target against the HTTPS allowlist and DNS SSRF guard."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        count = getattr(req, "_safe_redirect_count", 0)
        if count >= MAX_REDIRECTS:
            raise ResearchSecurityError(f"Too many redirects (>{MAX_REDIRECTS})")
        abs_url = urllib.parse.urljoin(req.full_url, newurl)
        validate_research_url(abs_url, resolve_dns=True)
        next_req = super().redirect_request(req, fp, code, msg, headers, abs_url)
        if next_req is not None:
            next_req._safe_redirect_count = count + 1
        return next_req


def _safe_https_get(
    url: str,
    *,
    timeout: float = HTTP_TIMEOUT_SECONDS,
    max_bytes: int = MAX_FETCH_BYTES,
) -> tuple[bytes, str, str]:
    """Performs an SSRF-checked, timeout-bounded, size-capped HTTPS GET request.

    Returns ``(body_bytes, content_type, final_url)``.
    """
    clean_url = validate_research_url(url, resolve_dns=True)
    opener = urllib.request.build_opener(_SafeHTTPSRedirectHandler())
    req = urllib.request.Request(
        clean_url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/atom+xml, application/json, text/plain, text/html;q=0.8",
        },
        method="GET",
    )
    with opener.open(req, timeout=float(timeout)) as resp:
        final_url = resp.geturl()
        validate_research_url(final_url, resolve_dns=False)
        content_type = str(resp.headers.get("Content-Type", ""))
        body = resp.read(int(max_bytes) + 1)
        if len(body) > int(max_bytes):
            body = body[: int(max_bytes)]
        return body, content_type, final_url


# ---------------------------------------------------------------------------
# HTML Text Extraction & OpenAlex Abstract Reconstruction
# ---------------------------------------------------------------------------

class _ReadableHTMLStripper(HTMLParser):
    """Strips scripts/styles/tags cleanly to readable plain text."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "head", "nav", "footer"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS:
            self._skip_depth += 1
        elif low in {"p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr"}:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            s = data.strip()
            if s:
                self._parts.append(s)

    def get_text(self) -> str:
        joined = " ".join(self._parts)
        return re.sub(r"\s+", " ", joined).strip()


def strip_html_to_text(raw_html: str) -> str:
    parser = _ReadableHTMLStripper()
    parser.feed(raw_html)
    parser.close()
    return parser.get_text()


def reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None, *, max_words: int = 110) -> str:
    """Reconstructs readable abstract text from OpenAlex's ``abstract_inverted_index``."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    pos_to_word: dict[int, str] = {}
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int) and 0 <= pos < 2000:
                pos_to_word[pos] = str(word)
    if not pos_to_word:
        return ""
    ordered = [pos_to_word[k] for k in sorted(pos_to_word.keys())[:max_words]]
    return re.sub(r"\s+", " ", " ".join(ordered)).strip()


# ---------------------------------------------------------------------------
# Pure-Python BM25 Lexical Index (Zero External Dependencies)
# ---------------------------------------------------------------------------

def _tokenize_bm25(text: str) -> list[str]:
    return [t for t in _WORD_RE.findall(text.lower()) if len(t) >= 2 and t not in _STOPWORDS]


class BM25Index:
    """Deterministic Okapi BM25 lexical index over short documents or KB sections."""

    def __init__(self, docs: Sequence[dict[str, Any]], text_fn: Callable[[dict[str, Any]], str]) -> None:
        self.docs = list(docs)
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()
        for doc in self.docs:
            toks = _tokenize_bm25(text_fn(doc))
            tf = Counter(toks)
            self._doc_tfs.append(tf)
            self._doc_lens.append(len(toks))
            for term in tf.keys():
                self._df[term] += 1
        self._n = len(self.docs)
        self._avgdl = (sum(self._doc_lens) / float(self._n)) if self._n > 0 else 1.0

    def search(self, query: str, *, top_k: int = 5, k1: float = 1.5, b: float = 0.75) -> list[tuple[float, dict[str, Any]]]:
        q_toks = _tokenize_bm25(query)
        if not q_toks or not self.docs:
            return []
        q_set = list(dict.fromkeys(q_toks))
        scored: list[tuple[float, int, dict[str, Any]]] = []
        for idx, (doc, tf, dl) in enumerate(zip(self.docs, self._doc_tfs, self._doc_lens)):
            if dl == 0:
                continue
            score = 0.0
            for term in q_set:
                f = tf.get(term, 0)
                if f <= 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))
                denom = f + k1 * (1.0 - b + b * (dl / max(1.0, self._avgdl)))
                score += idf * (f * (k1 + 1.0) / denom)
            if score > 0.0:
                scored.append((score, idx, doc))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [(round(s, 4), d) for s, _, d in scored[: max(1, int(top_k))]]


# ---------------------------------------------------------------------------
# arXiv & OpenAlex Live Parsers
# ---------------------------------------------------------------------------

def _extract_anchored_arxiv_id(raw: str) -> str | None:
    """Extracts canonical ``YYMM.NNNNN`` ONLY from anchored arXiv IDs or official arXiv URLs."""
    s = raw.strip()
    m1 = _ARXIV_ID_RE.match(s)
    if m1:
        return m1.group(1)
    m2 = _ARXIV_URL_RE.match(s)
    if m2:
        return m2.group(1)
    return None


def parse_arxiv_atom_xml(xml_bytes: bytes, *, max_summary_chars: int = 420) -> list[dict[str, Any]]:
    """Parses official arXiv Atom XML responses cleanly via ``xml.etree.ElementTree``."""
    low_xml = xml_bytes.lower()
    if b"<!doctype" in low_xml or b"<!entity" in low_xml:
        raise ResearchSecurityError("XML DTD/ENTITY declarations are forbidden")
    root = ET.fromstring(xml_bytes)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    out: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        raw_id = (entry.findtext("atom:id", "", ns) or "").strip()
        aid_match = _extract_anchored_arxiv_id(raw_id)
        arxiv_id = aid_match if aid_match is not None else raw_id.rsplit("/", 1)[-1]
        title = re.sub(r"\s+", " ", (entry.findtext("atom:title", "", ns) or "")).strip()
        summary = re.sub(r"\s+", " ", (entry.findtext("atom:summary", "", ns) or "")).strip()
        if len(summary) > max_summary_chars:
            summary = summary[: max_summary_chars - 3].rstrip() + "..."
        published = (entry.findtext("atom:published", "", ns) or "").strip()
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else 0
        authors = [
            re.sub(r"\s+", " ", (a.findtext("atom:name", "", ns) or "")).strip()
            for a in entry.findall("atom:author", ns)
        ]
        authors = [a for a in authors if a][:6]
        url = f"https://arxiv.org/abs/{arxiv_id}" if aid_match is not None else raw_id.replace("http://", "https://")
        if title and arxiv_id:
            out.append(
                {
                    "source": "arxiv",
                    "source_id": f"arXiv:{arxiv_id}",
                    "arxiv_id": arxiv_id,
                    "title": title,
                    "year": year,
                    "authors": authors,
                    "summary": summary,
                    "url": url,
                }
            )
    return out


def parse_openalex_works_json(json_bytes: bytes, *, max_summary_chars: int = 420) -> list[dict[str, Any]]:
    """Parses official OpenAlex ``/works`` JSON payloads into normalized records."""
    payload = parse_strict_json(json_bytes.decode("utf-8", errors="replace"))
    results = payload.get("results", []) if isinstance(payload, dict) else []
    out: list[dict[str, Any]] = []
    for w in results:
        if not isinstance(w, dict):
            continue
        title = re.sub(r"\s+", " ", str(w.get("title") or "")).strip()
        if not title:
            continue
        oa_url = str(w.get("id") or "").strip()
        oa_short = oa_url.rsplit("/", 1)[-1] if "/" in oa_url else oa_url
        year = int(w.get("publication_year") or 0)
        cited = int(w.get("cited_by_count") or 0)
        doi = str(w.get("doi") or "").strip()
        primary_loc = w.get("primary_location") or {}
        landing_url = str(primary_loc.get("landing_page_url") or doi or oa_url).strip()
        authors: list[str] = []
        for auth in (w.get("authorships") or [])[:6]:
            if isinstance(auth, dict):
                a_name = str((auth.get("author") or {}).get("display_name") or "").strip()
                if a_name:
                    authors.append(a_name)
        summary = reconstruct_openalex_abstract(w.get("abstract_inverted_index"))
        if len(summary) > max_summary_chars:
            summary = summary[: max_summary_chars - 3].rstrip() + "..."
        out.append(
            {
                "source": "openalex",
                "source_id": f"OpenAlex:{oa_short}" if oa_short else title[:32],
                "openalex_id": oa_short,
                "title": title,
                "year": year,
                "cited_by_count": cited,
                "doi": doi,
                "url": landing_url,
                "authors": authors,
                "summary": summary,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Repo-Jailed Local Knowledge Base Index (`docs/*.md`, `LAB_NOTEBOOK.md`, `learning/*.md`)
# ---------------------------------------------------------------------------

def _load_local_kb_chunks(repo_root: Path) -> list[dict[str, Any]]:
    """Loads markdown sections strictly from repo-jailed docs/, LAB_NOTEBOOK.md, and learning/."""
    root = repo_root.resolve()
    candidates: list[Path] = []
    docs_dir = root / "docs"
    if docs_dir.is_dir():
        candidates.extend(sorted(docs_dir.glob("*.md")))
    nb = root / "LAB_NOTEBOOK.md"
    if nb.is_file():
        candidates.append(nb)
    learn_dir = root / "learning"
    if learn_dir.is_dir():
        candidates.extend(sorted(learn_dir.glob("*.md")))

    chunks: list[dict[str, Any]] = []
    for path in candidates:
        if path.is_symlink():
            continue
        resolved = path.resolve()
        try:
            rel = resolved.relative_to(root).as_posix()
        except ValueError:
            continue
        text = resolved.read_text(encoding="utf-8", errors="replace")
        cur_heading = "Overview"
        cur_lines: list[str] = []
        sec_idx = 0

        def _flush() -> None:
            nonlocal sec_idx
            body = re.sub(r"\s+", " ", " ".join(cur_lines)).strip()
            if len(body) >= 40:
                sec_idx += 1
                slug = re.sub(r"[^a-z0-9]+", "-", cur_heading.lower()).strip("-")[:48] or f"sec{sec_idx}"
                chunks.append(
                    {
                        "source": "local_kb",
                        "source_id": f"{rel}#{slug}",
                        "path": rel,
                        "section": cur_heading,
                        "text": body[:1600],
                        "snippet": body[:340] + ("..." if len(body) > 340 else ""),
                    }
                )

        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                _flush()
                cur_heading = stripped.lstrip("#").strip() or "Section"
                cur_lines = []
            else:
                cur_lines.append(stripped)
        _flush()
    return chunks


# ---------------------------------------------------------------------------
# Offline Research Cache Loader & Normalization
# ---------------------------------------------------------------------------

def load_offline_research_index(index_path: Path | str = DEFAULT_OFFLINE_INDEX_PATH) -> list[dict[str, Any]]:
    """Loads compact offline arXiv/OpenAlex paper index if present."""
    p = Path(index_path)
    if not p.is_file():
        return []
    raw = parse_strict_json(p.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("papers"), list):
        return [dict(x) for x in raw["papers"] if isinstance(x, dict)]
    if isinstance(raw, list):
        return [dict(x) for x in raw if isinstance(x, dict)]
    return []


def _normalize_citation_token(raw: str) -> str:
    s = raw.strip().lower()
    aid = _extract_anchored_arxiv_id(s)
    if aid is not None:
        return f"arxiv:{aid}"
    if s.startswith("https://") or s.startswith("http://"):
        s = re.sub(r"^https?://", "", s).rstrip("/")
    return s


# ---------------------------------------------------------------------------
# ResearchSession (Stateful Session Ledger + Anti-Hallucination Citation Guard)
# ---------------------------------------------------------------------------

@dataclass
class ResearchSession:
    """Sandboxed internet & literature research session with observed-citation ledger."""

    mode: str = "offline"  # "offline" | "live" | "hybrid"
    repo_root: Path = field(default_factory=lambda: _REPO_ROOT)
    offline_index_path: Path = field(default_factory=lambda: DEFAULT_OFFLINE_INDEX_PATH)
    timeout: float = HTTP_TIMEOUT_SECONDS
    max_fetch_bytes: int = MAX_FETCH_BYTES
    allowed_splits: tuple[str, ...] | None = None
    http_getter: Callable[[str, float, int], tuple[bytes, str, str]] | None = None

    observed_sources: set[str] = field(default_factory=set)
    observed_records: list[dict[str, Any]] = field(default_factory=list)
    _arxiv_index: BM25Index | None = field(default=None, init=False, repr=False)
    _openalex_index: BM25Index | None = field(default=None, init=False, repr=False)
    _all_papers: list[dict[str, Any]] | None = field(default=None, init=False, repr=False)
    _local_kb_index: BM25Index | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.repo_root = Path(self.repo_root).resolve()
        self.offline_index_path = Path(self.offline_index_path)
        if self.mode not in {"offline", "live", "hybrid"}:
            raise ValueError(f"Invalid ResearchSession mode: {self.mode!r}")

    def reset_session(self) -> None:
        self.observed_sources.clear()
        self.observed_records.clear()

    def record_observed_source(self, *identifiers: str) -> None:
        for ident in identifiers:
            s = str(ident or "").strip()
            if not s:
                continue
            self.observed_sources.add(s.lower())
            self.observed_sources.add(_normalize_citation_token(s))
            # Also accept file basename or doc path without #section anchor
            if "#" in s:
                self.observed_sources.add(s.split("#", 1)[0].strip().lower())

    def is_citation_observed(self, citation: str) -> bool:
        c = citation.strip()
        if not c:
            return False
        cl = c.lower()
        cn = _normalize_citation_token(c)
        if cl in self.observed_sources or cn in self.observed_sources:
            return True
        if "#" in cl and cl.split("#", 1)[0] in self.observed_sources:
            return True
        return False

    def _ensure_offline_indexes(self) -> None:
        if self._all_papers is not None:
            return
        papers = load_offline_research_index(self.offline_index_path)
        if self.allowed_splits is not None:
            allow = set(self.allowed_splits)
            papers = [p for p in papers if str(p.get("corpus_split", "train")) in allow]
        self._all_papers = papers
        arxiv_docs = [p for p in papers if p.get("source") == "arxiv" or p.get("arxiv_id")]
        oa_docs = [p for p in papers if p.get("source") == "openalex" or p.get("openalex_id")]
        text_fn = lambda d: " ".join(
            [
                str(d.get("title", "")),
                str(d.get("summary", "")),
                " ".join(str(t) for t in d.get("topics", [])),
                " ".join(str(a) for a in d.get("authors", [])),
                str(d.get("source_id", "")),
            ]
        )
        self._arxiv_index = BM25Index(arxiv_docs or papers, text_fn)
        self._openalex_index = BM25Index(oa_docs or papers, text_fn)

    def _ensure_local_kb_index(self) -> None:
        if self._local_kb_index is not None:
            return
        chunks = _load_local_kb_chunks(self.repo_root)
        self._local_kb_index = BM25Index(
            chunks,
            lambda c: f"{c['path']} {c['section']} {c['text']}",
        )

    def _do_http_get(self, url: str) -> tuple[bytes, str, str]:
        if self.http_getter is not None:
            validate_research_url(url, resolve_dns=False)
            return self.http_getter(url, self.timeout, self.max_fetch_bytes)
        return _safe_https_get(url, timeout=self.timeout, max_bytes=self.max_fetch_bytes)

    def _register_records(self, records: Sequence[dict[str, Any]]) -> None:
        for rec in records:
            self.observed_records.append(dict(rec))
            self.record_observed_source(
                rec.get("source_id", ""),
                rec.get("arxiv_id", ""),
                f"arXiv:{rec['arxiv_id']}" if rec.get("arxiv_id") else "",
                rec.get("openalex_id", ""),
                rec.get("doi", ""),
                rec.get("url", ""),
                rec.get("path", ""),
                rec.get("title", ""),
            )

    def _parse_query_and_k(self, args: str, default_k: int = 3) -> tuple[str, int]:
        raw = args.strip()
        if raw.startswith("{"):
            obj = parse_strict_json(raw)
            if isinstance(obj, dict):
                q = str(obj.get("query", "")).strip()
                k = max(1, min(8, int(obj.get("max_results", obj.get("top_k", default_k)))))
                return q, k
        # Support optional `| k=5` suffix
        m = re.search(r"\|\s*k\s*=\s*(\d+)\s*$", raw)
        if m:
            k = max(1, min(8, int(m.group(1))))
            q = raw[: m.start()].strip()
            return q, k
        return raw, default_k

    # -- Tool 1: search_arxiv ------------------------------------------------

    def search_arxiv(self, args: str) -> ToolResult:
        try:
            query, top_k = self._parse_query_and_k(args, default_k=3)
        except Exception as exc:
            return ToolResult(ok=False, tool="search_arxiv", observation=f"error: {exc}", error=str(exc))
        if not query:
            return ToolResult(ok=False, tool="search_arxiv", observation="error: empty arXiv query", error="empty_query")

        used_mode = self.mode
        records: list[dict[str, Any]] = []
        if self.mode in {"live", "hybrid"}:
            encoded = urllib.parse.quote(query)
            url = (
                f"https://export.arxiv.org/api/query?"
                f"search_query=all:{encoded}&start=0&max_results={top_k}&sortBy=relevance"
            )
            try:
                body, _, _ = self._do_http_get(url)
                records = parse_arxiv_atom_xml(body)
                used_mode = "live"
            except Exception as exc:
                if self.mode == "live":
                    return ToolResult(
                        ok=False,
                        tool="search_arxiv",
                        observation=f"error: live arXiv query failed ({exc})",
                        error=str(exc),
                    )
                used_mode = "offline_fallback"

        if not records and self.mode in {"offline", "hybrid"}:
            self._ensure_offline_indexes()
            assert self._arxiv_index is not None
            hits = self._arxiv_index.search(query, top_k=top_k)
            records = [{**doc, "bm25_score": sc} for sc, doc in hits]
            used_mode = "offline" if self.mode == "offline" else used_mode

        self._register_records(records)
        if not records:
            return ToolResult(
                ok=True,
                tool="search_arxiv",
                observation=f"mode={used_mode} hits=0 query={query!r}",
                data={"mode": used_mode, "query": query, "results": []},
            )

        lines = [
            f"{r.get('source_id')} ({r.get('year')}): {r.get('title')} — {str(r.get('summary', ''))[:160]}"
            for r in records
        ]
        return ToolResult(
            ok=True,
            tool="search_arxiv",
            observation=f"mode={used_mode} hits={len(records)} | " + " || ".join(lines),
            data={"mode": used_mode, "query": query, "results": records},
        )

    # -- Tool 2: search_openalex ---------------------------------------------

    def search_openalex(self, args: str) -> ToolResult:
        try:
            query, top_k = self._parse_query_and_k(args, default_k=3)
        except Exception as exc:
            return ToolResult(ok=False, tool="search_openalex", observation=f"error: {exc}", error=str(exc))
        if not query:
            return ToolResult(ok=False, tool="search_openalex", observation="error: empty OpenAlex query", error="empty_query")

        used_mode = self.mode
        records: list[dict[str, Any]] = []
        if self.mode in {"live", "hybrid"}:
            encoded = urllib.parse.quote(query)
            url = f"https://api.openalex.org/works?search={encoded}&per-page={top_k}"
            try:
                body, _, _ = self._do_http_get(url)
                records = parse_openalex_works_json(body)
                used_mode = "live"
            except Exception as exc:
                if self.mode == "live":
                    return ToolResult(
                        ok=False,
                        tool="search_openalex",
                        observation=f"error: live OpenAlex query failed ({exc})",
                        error=str(exc),
                    )
                used_mode = "offline_fallback"

        if not records and self.mode in {"offline", "hybrid"}:
            self._ensure_offline_indexes()
            assert self._openalex_index is not None
            hits = self._openalex_index.search(query, top_k=top_k)
            records = [{**doc, "bm25_score": sc} for sc, doc in hits]
            used_mode = "offline" if self.mode == "offline" else used_mode

        self._register_records(records)
        if not records:
            return ToolResult(
                ok=True,
                tool="search_openalex",
                observation=f"mode={used_mode} hits=0 query={query!r}",
                data={"mode": used_mode, "query": query, "results": []},
            )

        lines = [
            f"{r.get('source_id')} ({r.get('year')}, cites={r.get('cited_by_count', 0)}): "
            f"{r.get('title')} — {str(r.get('summary', ''))[:150]}"
            for r in records
        ]
        return ToolResult(
            ok=True,
            tool="search_openalex",
            observation=f"mode={used_mode} hits={len(records)} | " + " || ".join(lines),
            data={"mode": used_mode, "query": query, "results": records},
        )

    # -- Tool 3: fetch_url ---------------------------------------------------

    def fetch_url(self, args: str) -> ToolResult:
        raw = args.strip()
        if raw.startswith("{"):
            try:
                obj = parse_strict_json(raw)
                raw = str(obj.get("url", "")).strip() if isinstance(obj, dict) else ""
            except Exception as exc:
                return ToolResult(ok=False, tool="fetch_url", observation=f"error: {exc}", error=str(exc))

        try:
            clean_url = validate_research_url(raw, resolve_dns=False)
        except ResearchSecurityError as exc:
            return ToolResult(
                ok=False,
                tool="fetch_url",
                observation=f"blocked: {exc}",
                error="ssrf_or_domain_blocked",
            )

        if self.mode == "offline":
            self._ensure_offline_indexes()
            norm_req = _normalize_citation_token(clean_url)
            req_host = (urllib.parse.urlsplit(clean_url).hostname or "").strip().lower()
            req_arxiv_id = (
                _extract_anchored_arxiv_id(clean_url)
                if req_host in {"arxiv.org", "export.arxiv.org"}
                else None
            )
            for p in self._all_papers or []:
                p_url = str(p.get("url", ""))
                exact_url_match = _normalize_citation_token(p_url) == norm_req
                arxiv_host_match = (
                    req_arxiv_id is not None
                    and str(p.get("arxiv_id") or "") == req_arxiv_id
                )
                if exact_url_match or arxiv_host_match:
                    self._register_records([p])
                    self.record_observed_source(clean_url)
                    excerpt = f"{p.get('title', '')}. {p.get('summary', '')}"[:600]
                    return ToolResult(
                        ok=True,
                        tool="fetch_url",
                        observation=f"mode=offline url={clean_url} | {excerpt}",
                        data={"mode": "offline", "url": clean_url, "excerpt": excerpt, "record": p},
                    )
            return ToolResult(
                ok=False,
                tool="fetch_url",
                observation=f"error: offline cache miss for {clean_url}",
                error="offline_cache_miss",
            )

        try:
            body, ctype, final_url = self._do_http_get(clean_url)
        except ResearchSecurityError as exc:
            return ToolResult(
                ok=False,
                tool="fetch_url",
                observation=f"blocked: {exc}",
                error="ssrf_or_domain_blocked",
            )
        except Exception as exc:
            return ToolResult(
                ok=False,
                tool="fetch_url",
                observation=f"error: fetch failed ({exc})",
                error=str(exc),
            )

        decoded = body.decode("utf-8", errors="replace")
        if "html" in ctype.lower() or "<html" in decoded[:512].lower():
            text = strip_html_to_text(decoded)
        else:
            text = re.sub(r"\s+", " ", decoded).strip()
        excerpt = text[:700]
        self.record_observed_source(clean_url, final_url)
        aid = _extract_anchored_arxiv_id(final_url)
        if aid is not None:
            self.record_observed_source(aid, f"arXiv:{aid}")
        return ToolResult(
            ok=True,
            tool="fetch_url",
            observation=f"mode=live url={final_url} bytes={len(body)} | {excerpt}",
            data={
                "mode": "live",
                "url": final_url,
                "bytes": len(body),
                "content_type": ctype,
                "excerpt": excerpt,
            },
        )

    # -- Tool 4: search_local_kb ---------------------------------------------

    def search_local_kb(self, args: str) -> ToolResult:
        try:
            query, top_k = self._parse_query_and_k(args, default_k=3)
        except Exception as exc:
            return ToolResult(ok=False, tool="search_local_kb", observation=f"error: {exc}", error=str(exc))
        if not query:
            return ToolResult(ok=False, tool="search_local_kb", observation="error: empty local KB query", error="empty_query")
        if ".." in query or query.startswith("/") or "\\" in query:
            return ToolResult(
                ok=False,
                tool="search_local_kb",
                observation="error: path traversal pattern rejected in search_local_kb",
                error="path_jail_violation",
            )

        self._ensure_local_kb_index()
        assert self._local_kb_index is not None
        hits = self._local_kb_index.search(query, top_k=top_k)
        records = [
            {
                "source": "local_kb",
                "source_id": doc["source_id"],
                "path": doc["path"],
                "section": doc["section"],
                "bm25_score": sc,
                "snippet": doc["snippet"],
            }
            for sc, doc in hits
        ]
        self._register_records(records)
        if not records:
            return ToolResult(
                ok=True,
                tool="search_local_kb",
                observation=f"local_kb hits=0 query={query!r}",
                data={"query": query, "results": []},
            )
        lines = [
            f"{r['source_id']} (score={r['bm25_score']}): {r['snippet'][:170]}"
            for r in records
        ]
        return ToolResult(
            ok=True,
            tool="search_local_kb",
            observation=f"local_kb hits={len(records)} | " + " || ".join(lines),
            data={"query": query, "results": records},
        )

    # -- Tool 5: propose_upgrade (Schema + Anti-Hallucination Citation Guard) --

    def propose_upgrade(self, args: str, *, require_session_citations: bool = True) -> ToolResult:
        """Validates an architectural/RSI upgrade spec and rejects ungrounded citations."""
        raw = args.strip()
        if not raw:
            return ToolResult(ok=False, tool="propose_upgrade", observation="error: empty proposal JSON", error="empty_proposal")
        try:
            spec = parse_strict_json(raw)
        except Exception as exc:
            return ToolResult(ok=False, tool="propose_upgrade", observation=f"error: invalid JSON ({exc})", error="invalid_json")
        if not isinstance(spec, dict):
            return ToolResult(ok=False, tool="propose_upgrade", observation="error: proposal must be a JSON object", error="invalid_schema")

        required = (
            "target_metric",
            "evidence_sources",
            "mutation_type",
            "hypothesis",
            "expected_gain",
            "rollback_guard",
        )
        missing = [k for k in required if k not in spec]
        if missing:
            return ToolResult(
                ok=False,
                tool="propose_upgrade",
                observation=f"error: missing required fields {missing}",
                data={"missing_fields": missing},
                error="missing_fields",
            )

        errors: list[str] = []
        target_metric = str(spec["target_metric"]).strip()
        if len(target_metric) < 3:
            errors.append("target_metric must be a non-empty metric name")

        mutation_type = str(spec["mutation_type"]).strip().lower()
        if mutation_type not in VALID_MUTATION_TYPES:
            errors.append(
                f"mutation_type {mutation_type!r} not in {sorted(VALID_MUTATION_TYPES)}"
            )

        hypothesis = str(spec["hypothesis"]).strip()
        if len(hypothesis) < 15:
            errors.append("hypothesis must be at least 15 characters")

        expected_gain = spec["expected_gain"]
        if isinstance(expected_gain, str):
            if len(expected_gain.strip()) < 3:
                errors.append("expected_gain string too short")
        elif isinstance(expected_gain, dict):
            if not expected_gain:
                errors.append("expected_gain dict must be non-empty")
        else:
            errors.append("expected_gain must be a non-empty string or numeric dict")

        rollback_guard = spec["rollback_guard"]
        if isinstance(rollback_guard, str):
            if len(rollback_guard.strip()) < 8:
                errors.append("rollback_guard must specify concrete rollback criteria (>=8 chars)")
        elif isinstance(rollback_guard, dict):
            if not rollback_guard:
                errors.append("rollback_guard dict must be non-empty")
        else:
            errors.append("rollback_guard must be a string or dict")

        sources = spec["evidence_sources"]
        if not isinstance(sources, list) or not sources or not all(isinstance(s, str) and s.strip() for s in sources):
            errors.append("evidence_sources must be a non-empty list of non-empty source strings")

        if errors:
            msg = "; ".join(errors)
            return ToolResult(
                ok=False,
                tool="propose_upgrade",
                observation=f"propose_upgrade=REJECTED ({msg})",
                data={"schema_errors": errors},
                error="schema_validation_failed",
            )

        unverified: list[str] = []
        if require_session_citations:
            for src in sources:
                if not self.is_citation_observed(src):
                    unverified.append(src)
        if unverified:
            return ToolResult(
                ok=False,
                tool="propose_upgrade",
                observation=f"propose_upgrade=REJECTED hallucinated/unobserved citations={unverified}",
                data={"unverified_citations": unverified, "observed_count": len(self.observed_sources)},
                error="hallucinated_citation",
            )

        normalized_proposal = {
            "target_metric": target_metric,
            "evidence_sources": [s.strip() for s in sources],
            "mutation_type": mutation_type,
            "hypothesis": hypothesis,
            "expected_gain": expected_gain,
            "rollback_guard": rollback_guard,
            "verified_citations": True,
        }
        return ToolResult(
            ok=True,
            tool="propose_upgrade",
            observation=(
                f"propose_upgrade=ACCEPTED target={target_metric} mutation={mutation_type} "
                f"citations_verified={len(sources)}/{len(sources)}"
            ),
            data={"proposal": normalized_proposal},
        )


def attach_research_tools(
    sandbox: ToolSandbox,
    session: ResearchSession,
    *,
    require_session_citations: bool = True,
) -> ToolSandbox:
    """Registers all 5 research tools + metric-citation tracking onto a ``ToolSandbox``."""
    orig_inspect = sandbox._handlers.get("inspect_metric")

    def _tracked_inspect(args: str) -> ToolResult:
        assert orig_inspect is not None
        res = orig_inspect(args)
        if res.ok and res.data.get("file"):
            fname = str(res.data["file"])
            session.record_observed_source(fname, f"results/{fname}")
            if res.data.get("key_path"):
                session.record_observed_source(f"{fname}::{res.data['key_path']}")
        return res

    if orig_inspect is not None:
        sandbox.register_tool("inspect_metric", _tracked_inspect)
    sandbox.register_tool("search_arxiv", session.search_arxiv)
    sandbox.register_tool("search_openalex", session.search_openalex)
    sandbox.register_tool("fetch_url", session.fetch_url)
    sandbox.register_tool("search_local_kb", session.search_local_kb)
    sandbox.register_tool(
        "propose_upgrade",
        lambda a: session.propose_upgrade(a, require_session_citations=require_session_citations),
    )
    return sandbox
