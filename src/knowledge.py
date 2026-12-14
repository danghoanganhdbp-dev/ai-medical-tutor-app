"""Knowledge Engine — Read-only Markdown RAG & GitHub Private Repo Sync + External Guide Support."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from src.storage import HybridStorage, new_id, parse_github_repo, utc_now_iso


@dataclass
class KnowledgeChunk:
    subject_id: str
    file_path: str
    heading: str
    content: str
    score: float
    source_tag: str = "SOURCE"


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).replace("đ", "d").replace("Đ", "D")


def _tokenize(text: str) -> List[str]:
    lowered = text.lower()
    raw_tokens = re.findall(r"[0-9a-zA-ZÀ-ỹ]+", lowered)
    folded_tokens = re.findall(r"[0-9a-zA-Z]+", _strip_accents(lowered))
    # Combine accented and ASCII-folded tokens in O(n) for fast startup indexing
    raw_set = set(raw_tokens)
    return raw_tokens + [t for t in folded_tokens if t not in raw_set]


def split_markdown_chunks(markdown_text: str, file_path: str, subject_id: str) -> List[KnowledgeChunk]:
    """Split a Markdown file into semantic sections by headings without mutating source text."""
    lines = markdown_text.splitlines()
    chunks: List[KnowledgeChunk] = []
    current_heading = Path(file_path).stem
    buffer: List[str] = []

    for line in lines:
        heading_match = re.match(r"^(#{1,4})\s+(.+)$", line.strip())
        if heading_match:
            body = "\n".join(buffer).strip()
            if body:
                chunks.append(
                    KnowledgeChunk(
                        subject_id=subject_id,
                        file_path=file_path,
                        heading=current_heading,
                        content=body,
                        score=0.0,
                    )
                )
            current_heading = heading_match.group(2).strip()
            buffer = []
        else:
            buffer.append(line)

    tail = "\n".join(buffer).strip()
    if tail:
        chunks.append(
            KnowledgeChunk(
                subject_id=subject_id,
                file_path=file_path,
                heading=current_heading,
                content=tail,
                score=0.0,
            )
        )
    return chunks


class KnowledgeEngine:
    """Indexes local Markdown knowledge bases and syncs read-only copies from GitHub."""

    def __init__(self, storage: HybridStorage, knowledge_dir: Path) -> None:
        self.storage = storage
        self.knowledge_dir = Path(knowledge_dir)
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self._chunks_by_subject: Dict[str, List[KnowledgeChunk]] = {}
        self._index_by_subject: Dict[str, Dict[str, Any]] = {}

    def _build_ram_index(self, subject_id: str, chunks: List[KnowledgeChunk]) -> None:
        """Build in-memory inverted index once so search() runs in milliseconds."""
        postings: Dict[str, List[tuple[int, int]]] = {}
        doc_freq: Dict[str, int] = {}
        for idx, ch in enumerate(chunks):
            toks = _tokenize(f"{ch.heading} {ch.heading} {ch.content}")
            if not toks:
                continue
            tf_counts: Dict[str, int] = {}
            for t in toks:
                tf_counts[t] = tf_counts.get(t, 0) + 1
            for term, tf in tf_counts.items():
                postings.setdefault(term, []).append((idx, tf))
                doc_freq[term] = doc_freq.get(term, 0) + 1
        self._chunks_by_subject[subject_id] = chunks
        self._index_by_subject[subject_id] = {
            "total_docs": len(chunks),
            "postings": postings,
            "doc_freq": doc_freq,
        }

    def load_ram_index_only(self, subject_id: str) -> int:
        """Load Markdown chunks into RAM index without writing SQLite (fast startup)."""
        sdir = self.get_subject_dir(subject_id)
        md_files = sorted(sdir.rglob("*.md"))
        chunks: List[KnowledgeChunk] = []
        for md_file in md_files:
            text = md_file.read_text(encoding="utf-8", errors="replace")
            rel_path = str(md_file.relative_to(self.knowledge_dir)).replace("\\", "/")
            chunks.extend(split_markdown_chunks(text, rel_path, subject_id))
        self._build_ram_index(subject_id, chunks)
        return len(chunks)

    def get_subject_dir(self, subject_id: str) -> Path:
        sdir = self.knowledge_dir / subject_id
        sdir.mkdir(parents=True, exist_ok=True)
        return sdir

    def sync_local_markdown(self, subject_id: str) -> Dict[str, Any]:
        """Scan knowledge_base/<subject_id>/*.md (read-only), index chunks, and register topics in 1 transaction."""
        sdir = self.get_subject_dir(subject_id)
        md_files = sorted(sdir.rglob("*.md"))
        chunks: List[KnowledgeChunk] = []
        now = utc_now_iso()
        indexed_files = 0

        with self.storage.connect() as conn:
            existing_topics = {
                r["title"]: r["id"]
                for r in conn.execute("SELECT id, title FROM topics WHERE subject_id = ?", (subject_id,)).fetchall()
            }
            for md_file in md_files:
                text = md_file.read_text(encoding="utf-8", errors="replace")
                rel_path = str(md_file.relative_to(self.knowledge_dir)).replace("\\", "/")
                sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
                title = self._extract_doc_title(text, md_file.stem)

                conn.execute(
                    """
                    INSERT INTO knowledge_sources (id, subject_id, file_path, title, sha256, synced_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(subject_id, file_path) DO UPDATE SET
                        title = excluded.title,
                        sha256 = excluded.sha256,
                        synced_at = excluded.synced_at,
                        updated_at = excluded.updated_at
                    """,
                    (new_id("src"), subject_id, rel_path, title, sha, now, now),
                )

                if title in existing_topics:
                    conn.execute(
                        "UPDATE topics SET source_type = 'github_md', source_ref = ?, updated_at = ? WHERE id = ?",
                        (rel_path, now, existing_topics[title]),
                    )
                else:
                    tid = new_id("top")
                    conn.execute(
                        """
                        INSERT INTO topics (id, subject_id, title, source_type, source_ref, difficulty_level, importance, created_at, updated_at)
                        VALUES (?, ?, ?, 'github_md', ?, 2, 3, ?, ?)
                        """,
                        (tid, subject_id, title, rel_path, now, now),
                    )
                    existing_topics[title] = tid

                file_chunks = split_markdown_chunks(text, rel_path, subject_id)
                chunks.extend(file_chunks)
                indexed_files += 1

        self._build_ram_index(subject_id, chunks)
        return {
            "subject_id": subject_id,
            "files_indexed": indexed_files,
            "chunks_indexed": len(chunks),
        }

    @staticmethod
    def _extract_doc_title(markdown_text: str, fallback: str) -> str:
        for line in markdown_text.splitlines():
            m = re.match(r"^#\s+(.+)$", line.strip())
            if m:
                return m.group(1).strip()
        return fallback.replace("_", " ").replace("-", " ").strip()

    def sync_from_github(
        self,
        subject_id: str,
        repo: str,
        token: str = "",
        branch: str = "main",
        subdir: str = "",
    ) -> Dict[str, Any]:
        """Download read-only copies of .md files from a GitHub repo (supports Private repos with token)."""
        clean_repo = parse_github_repo(repo)
        if not clean_repo:
            return {"status": "error", "message": "Chưa nhập đường dẫn GitHub Repo hợp lệ (ví dụ: username/repo)."}

        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"

        tree_url = f"https://api.github.com/repos/{clean_repo}/git/trees/{branch}"
        try:
            resp = requests.get(tree_url, headers=headers, params={"recursive": "1"}, timeout=15)
            if resp.status_code == 404:
                return {
                    "status": "error",
                    "message": "Không tìm thấy repo hoặc branch (hoặc Repo Private chưa có GitHub Token có quyền đọc).",
                }
            if resp.status_code in (401, 403):
                return {
                    "status": "error",
                    "message": f"Lỗi xác thực GitHub ({resp.status_code}). Vui lòng kiểm tra lại GITHUB_TOKEN.",
                }
            if resp.status_code != 200:
                return {"status": "error", "message": f"GitHub API lỗi {resp.status_code}: {resp.text[:200]}"}

            tree_items = resp.json().get("tree", [])
            prefix = subdir.strip("/")
            md_items = [
                item
                for item in tree_items
                if item.get("type") == "blob"
                and item.get("path", "").lower().endswith(".md")
                and (not prefix or item.get("path", "").startswith(prefix + "/") or item.get("path", "") == prefix)
            ]

            sdir = self.get_subject_dir(subject_id)
            downloaded = 0
            for item in md_items:
                remote_path = item["path"]
                rel_local = remote_path[len(prefix) + 1 :] if prefix and remote_path.startswith(prefix + "/") else remote_path
                raw_url = f"https://api.github.com/repos/{clean_repo}/contents/{remote_path}"
                file_resp = requests.get(
                    raw_url,
                    headers={**headers, "Accept": "application/vnd.github.raw+json"},
                    params={"ref": branch},
                    timeout=15,
                )
                if file_resp.status_code == 200:
                    target = sdir / rel_local
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(file_resp.text, encoding="utf-8")
                    downloaded += 1

            index_res = self.sync_local_markdown(subject_id)
            return {
                "status": "synced",
                "files_downloaded": downloaded,
                "files_indexed": index_res["files_indexed"],
                "chunks_indexed": index_res["chunks_indexed"],
                "message": f"Đã đồng bộ {downloaded} file Markdown từ {clean_repo}.",
            }
        except requests.RequestException as exc:
            return {
                "status": "offline",
                "message": f"Không thể kết nối GitHub ({exc.__class__.__name__}). Hệ thống tiếp tục dùng dữ liệu Local.",
            }

    def register_external_guide_topics(self, subject_id: str, titles: List[str]) -> List[Dict[str, Any]]:
        """Register external syllabus topics ([Đề cương ngoài]) without requiring PDF upload."""
        created: List[Dict[str, Any]] = []
        for title in titles:
            clean = title.strip()
            if not clean:
                continue
            topic = self.storage.upsert_topic(
                subject_id=subject_id,
                title=clean,
                source_type="external_guide",
                source_ref="Đề cương ngoài",
            )
            created.append(topic)
        return created

    def list_sources(self, subject_id: str) -> List[Dict[str, Any]]:
        with self.storage.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM knowledge_sources WHERE subject_id = ? ORDER BY file_path ASC",
                (subject_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def search(self, subject_id: str, query: str, top_k: int = 4) -> List[KnowledgeChunk]:
        """Fast in-memory inverted-index TF-IDF search over Markdown chunks with SOURCE attribution."""
        if subject_id not in self._index_by_subject:
            self.load_ram_index_only(subject_id)

        chunks = self._chunks_by_subject.get(subject_id, [])
        if not chunks:
            return []

        q_tokens = set(_tokenize(query))
        if not q_tokens:
            return chunks[:top_k]

        idx_data = self._index_by_subject[subject_id]
        total_docs = idx_data["total_docs"]
        postings = idx_data["postings"]
        doc_freq = idx_data["doc_freq"]

        scores_by_chunk: Dict[int, float] = {}
        for qt in q_tokens:
            df = doc_freq.get(qt, 0)
            if df == 0:
                continue
            idf = math.log((total_docs + 1) / (df + 1)) + 1.0
            for chunk_idx, tf in postings.get(qt, ()):
                scores_by_chunk[chunk_idx] = scores_by_chunk.get(chunk_idx, 0.0) + (1.0 + math.log(tf)) * idf

        top_indices = sorted(scores_by_chunk.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [
            KnowledgeChunk(
                subject_id=chunks[i].subject_id,
                file_path=chunks[i].file_path,
                heading=chunks[i].heading,
                content=chunks[i].content,
                score=round(sc, 4),
                source_tag="SOURCE",
            )
            for i, sc in top_indices
        ]
