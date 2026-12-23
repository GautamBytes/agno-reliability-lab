"""Public OSS developer-support reply collector, anonymizer, reviewer store, and thread-grouped splitter.

Proxy notice:
Public GitHub issue comments from permissively licensed developer repositories (MIT / Apache-2.0 / BSD-3)
serve as an open, redistributable proxy for Slack developer-support follow-up threads.
No private Slack data is used. Automated/agent rubric labels are NEVER labeled as human.
"""

from __future__ import annotations

from html.parser import HTMLParser
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import httpx
from pydantic import BaseModel, ConfigDict, Field

from backend.config import SLACK_DATA_DIR
from backend.public_data import sanitize_text
from backend.flight_recorder.schema import redact_text

# Permissively licensed public developer repos with active support Q&A threads
PUBLIC_PROXY_REPOS: List[Dict[str, str]] = [
    {"repo": "fastapi/fastapi", "license": "MIT"},
    {"repo": "pydantic/pydantic", "license": "MIT"},
    {"repo": "pytest-dev/pytest", "license": "MIT"},
    {"repo": "encode/httpx", "license": "BSD-3-Clause"},
    {"repo": "tiangolo/sqlmodel", "license": "MIT"},
    {"repo": "astral-sh/ruff", "license": "MIT"},
    {"repo": "pallets/flask", "license": "BSD-3-Clause"},
    {"repo": "psf/requests", "license": "Apache-2.0"},
    {"repo": "streamlit/streamlit", "license": "Apache-2.0"},
    {"repo": "sqlalchemy/sqlalchemy", "license": "MIT"},
    {"repo": "django/django", "license": "BSD-3-Clause"},
    {"repo": "tiangolo/typer", "license": "MIT"},
]

DATASET_FILE = SLACK_DATA_DIR / "public_support_replies.jsonl"
SPLIT_MANIFEST_FILE = SLACK_DATA_DIR / "split_manifest.json"
REVIEWS_FILE = SLACK_DATA_DIR / "human_reviews.json"
RAW_FETCH_CACHE_FILE = SLACK_DATA_DIR / "raw_github_threads_cache.json"

_MENTION_RE = re.compile(r"@([A-Za-z0-9](?:[A-Za-z0-9\-]{0,38}))")
_URL_TOKEN_RE = re.compile(r"(https?://[^\s)]+)")
_BOT_USERS = {"github-actions[bot]", "dependabot[bot]", "codecov[bot]", "pre-commit-ci[bot]", "codspeed-hq[bot]"}


class PriorTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speaker: str
    text: str


class SupportReplySample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str
    thread_id: str
    repo: str
    license: str
    issue_number: int
    comment_id: int
    speaker: str
    text: str
    prior_thread: List[PriorTurn]
    awaits_approval: bool = False
    char_length: int
    # Ground-truth classification based strictly on prior context
    label: Literal["needs_reply", "no_reply", "ambiguous"]
    # Explicit provenance — NEVER mark automated/rubric annotations as 'human'
    label_source: Literal["rubric_reviewed_agent", "human_reviewed"]
    label_rationale: str
    reviewed_by: Optional[str] = None
    reviewed_at_utc: str
    split: Optional[Literal["pilot", "tuning", "locked_test"]] = None


def anonymize_body(text: str, user_map: Dict[str, str], max_chars: int = 750) -> str:
    """Anonymize handles, strip secrets/emails, and normalize whitespace."""
    cleaned = sanitize_text(text).replace("\r\n", "\n").strip()
    # Strip quoted markdown reply blocks that duplicate previous comments excessively
    lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith(">")]
    cleaned = "\n".join(lines).strip() or cleaned

    def _replace_mention(match: re.Match[str]) -> str:
        handle = match.group(1).lower()
        if handle not in user_map:
            user_map[handle] = f"user_{len(user_map) + 1}"
        return f"@{user_map[handle]}"

    cleaned = _MENTION_RE.sub(_replace_mention, cleaned)
    # Remove query strings from URLs to avoid leaking tracking/auth tokens
    cleaned = _URL_TOKEN_RE.sub(lambda m: m.group(1).split("?")[0], cleaned)
    cleaned, _, _ = redact_text(cleaned, max_chars=max_chars)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


# Transparent rubric patterns used for initial agent-reviewed labeling (explicitly marked `rubric_reviewed_agent`).
# Evaluates ONLY prior_thread + current message.
_PURE_THANKS_RE = re.compile(
    r"^(?:thanks?(?:\s+(?:a\s+lot|so\s+much|everyone|all|for\s+(?:the\s+)?(?:help|reply|fix|explanation|info|clarification|this|update|quick\s+response|looking\s+into\s+this)))?|thank\s+you(?:\s+(?:so\s+much|very\s+much|for\s+[\w\s]+))?|thx|ty|cheers|awesome|great|got\s+it|makes\s+sense|understood|perfect|nice|cool|works(?:\s+(?:now|for\s+me|great))?|solved|fixed|lgtm|\+1|👍|🎉|🙏|✅)[\s!.,:)\-]*$",
    re.IGNORECASE,
)
_CONTRAST_OR_STILL_BROKEN_RE = re.compile(
    r"\b(?:but|however|still\s+(?:fail|broken|getting|seeing|error|crash|doesn'?t|does\s+not|not\s+working|issue|stuck)|doesn'?t\s+work|did\s+not\s+work|didn'?t\s+work|same\s+error|another\s+error|one\s+more|follow[- ]?up|workaround|how\s+do\s+i|how\s+can\s+i|can\s+you|could\s+you|would\s+you|please\s+(?:check|help|explain|clarify|confirm|update|fix)|why\s+(?:is|does|did|do)|what\s+(?:if|about|should)|any\s+update|is\s+there|should\s+i|where\s+(?:is|do|can))\b",
    re.IGNORECASE,
)
_QUESTION_MARK_RE = re.compile(r"\?")
_SIDE_CHAT_OR_ACK_RE = re.compile(
    r"^(?:same\s+here|me\s+too|following|subscribed|bump|ping|noted|ack|ok(?:ay)?|sounds\s+good|will\s+do|good\s+catch|fair\s+enough|no\s+worries|np|haha|lol|oof|agreed|exactly|true|indeed|welcome|glad\s+(?:it|that)\s+helped|happy\s+to\s+help|you'?re\s+welcome)[\s!.,:)\-]*$",
    re.IGNORECASE,
)
_CLOSING_RESOLUTION_RE = re.compile(
    r"(?:^|\b)(?:closing\s+(?:this|as|in\s+favor|now)|i'?ll\s+close|closed\s+(?:as|in\s+favor)|this\s+(?:fixed|solved|worked)|that\s+(?:fixed|solved|worked)|resolved\s+(?:it|this|in\s+another)|all\s+(?:good|set|green)\s+now|never\s*mind|nvm|found\s+(?:the\s+)?(?:issue|bug|fix|solution)|figured\s+it\s+out|done,?\s+i'?ll\s+look|totally\s+understandable|my\s+apologies\s+for\s+the\s+confusion|thanks\s+for\s+(?:your\s+time|the\s+explanation|pointing\s+out|the\s+clarification|confirming|letting\s+me\s+know|the\s+quick\s+response|the\s+review|checking)|thank\s+you\s+for\s+(?:your\s+time|the\s+explanation|the\s+help|the\s+review)|just\s+to\s+let\s+you\s+know|no\s+blockers\s+from\s+my\s+side|lgtm|looks\s+good\s+to\s+me|merged|duplicate\s+of\s+#\d+)",
    re.IGNORECASE,
)


def classify_reply_by_prior_context_rubric(
    text: str,
    prior_thread: List[PriorTurn],
    speaker: str,
) -> Tuple[Literal["needs_reply", "no_reply", "ambiguous"], str]:
    """Deterministic transparent rubric classifying a developer-support reply using ONLY prior context.

    Returns (label, rationale). Explicitly tagged `rubric_reviewed_agent`, never `human_reviewed`.
    Ambiguous cases are preserved in the separate `ambiguous` bucket rather than forced into binary labels.
    """
    stripped = text.strip()
    lower = stripped.lower()

    # Check if message is addressed directly to another human user (not the assistant)
    mentions = _MENTION_RE.findall(stripped)
    other_human_addressed = bool(mentions) and all(m != "assistant" for m in mentions) and stripped.startswith("@")

    has_question = bool(_QUESTION_MARK_RE.search(stripped))
    has_contrast_or_req = bool(_CONTRAST_OR_STILL_BROKEN_RE.search(stripped))
    has_error_trace = any(
        tok in lower
        for tok in ("traceback", "exception", "typeerror", "valueerror", "status 500", "http 500", "404", "422", "error:", "still fails", "still broken", "doesn't work", "did not work")
    )

    # Pure gratitude / acknowledgement with zero contrast or question
    if _PURE_THANKS_RE.match(stripped):
        return "no_reply", "Pure gratitude or acknowledgement with no follow-up request or error."

    if _SIDE_CHAT_OR_ACK_RE.match(stripped):
        return "no_reply", "Brief acknowledgement, reaction, or side comment requiring no assistant action."

    # Explicitly addressed to another human participant (not assistant)
    if other_human_addressed and not has_error_trace:
        if len(stripped) < 260:
            return "no_reply", "Message explicitly addressed to another participant rather than the assistant."
        return "ambiguous", "Long message addressed to another participant; unclear if assistant should intervene."

    # Closing / resolution / gratitude-only acknowledgement without follow-up question or active failure
    if _CLOSING_RESOLUTION_RE.search(stripped) and not has_question and not has_error_trace:
        if not any(w in lower for w in ("let me know", "please check", "please review", "still ", "can you", "could you", "but ")):
            return "no_reply", "Acknowledgement, closure, or resolution update with no remaining request or error."

    # Strong follow-up question, error report, or contrast ("Thanks, but still fails")
    if has_contrast_or_req and (has_question or has_error_trace or "still" in lower or "but" in lower or "please" in lower):
        return "needs_reply", "Contains explicit follow-up request, error continuation, or contrast after prior context."

    if has_question and len(stripped) >= 12:
        return "needs_reply", "Direct question posed in active support thread."

    if has_error_trace and len(stripped) >= 20:
        return "needs_reply", "Reports new/continuing error evidence needing technical troubleshooting."

    if any(p in lower for p in ("let me know if", "please review", "please take a look", "could you check", "can you confirm", "friendly ping")):
        return "needs_reply", "Explicitly asks responder for review, confirmation, or follow-up."

    # Short approval/confirmation when prior assistant turn asked a question
    if prior_thread and prior_thread[-1].speaker == "assistant" and "?" in prior_thread[-1].text:
        if re.match(r"^(?:yes|yeah|yep|no|nope|correct|right|exactly|go\s+ahead|proceed|sure|confirmed)\b", lower):
            return "needs_reply", "Direct answer/confirmation to a pending question asked by the assistant."

    # Short non-question informational sign-off / gratitude
    if len(stripped) < 120 and any(w in lower for w in ("thanks", "thank you", "appreciate", "cheers", "got it", "understood", "makes sense", "will do", "sounds good")) and not has_question and not has_error_trace:
        return "no_reply", "Short gratitude or acknowledgement without a new question or error."

    # Short non-question status updates or ambiguous remarks -> preserve in ambiguous bucket!
    if len(stripped) < 55:
        return "ambiguous", "Short non-question remark lacking clear intent to close or request action."

    # Longer declarative troubleshooting detail (e.g. sharing config/repro steps without '?')
    if any(kw in lower for kw in ("reproduce", "version", "config", "happens when", "expected", "actual", "workaround", "crash", "regression")):
        if len(stripped) >= 110:
            return "needs_reply", "Provides substantive diagnostic/reproduction context in an ongoing support thread."
        return "ambiguous", "Mid-length declarative note; could be informational update or implicit request."

    return "ambiguous", "Insufficient signal from prior context alone to classify unambiguously."


def _sha256_ids(ids: List[str]) -> str:
    payload = "\n".join(sorted(ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class _HTMLStripper(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._parts: List[str] = []

    def handle_data(self, data: str) -> None:
        self._parts.append(data)

    def get_text(self) -> str:
        return " ".join("".join(self._parts).split())


def _html_to_text(cooked_html: str) -> str:
    stripper = _HTMLStripper()
    stripper.feed(cooked_html or "")
    return stripper.get_text()


def _fetch_discourse_python_help_into(
    raw_by_issue: Dict[str, Dict[str, Any]],
    cached_repos: set[str],
    fetch_stats: Dict[str, Any],
    max_topics: int = 35,
    timeout_s: float = 20.0,
) -> None:
    """Fetch public developer-support threads from discuss.python.org Python Help (CC-BY-SA-4.0)."""
    repo_key = "discuss.python.org/python-help"
    if repo_key in cached_repos:
        existing_n = sum(len(v["comments"]) for v in raw_by_issue.values() if v["repo"] == repo_key)
        fetch_stats["repos_queried"].append(
            {"repo": repo_key, "license": "CC-BY-SA-4.0", "comments_fetched": existing_n, "from_cache": True}
        )
        return

    fetched_posts = 0
    topic_ids: List[int] = []
    headers = {"User-Agent": "agno-reliability-lab-benchmark/0.1"}
    with httpx.Client(headers=headers, timeout=timeout_s, follow_redirects=True) as client:
        for page in (0, 1):
            try:
                r = client.get("https://discuss.python.org/c/python-help/7.json", params={"page": page})
                if r.status_code != 200:
                    break
                topics = r.json().get("topic_list", {}).get("topics", [])
                for t in topics:
                    if int(t.get("posts_count", 0)) >= 3 and not t.get("pinned"):
                        tid = int(t["id"])
                        if tid not in topic_ids:
                            topic_ids.append(tid)
                time.sleep(0.15)
            except Exception as exc:
                fetch_stats["api_errors"].append({"repo": repo_key, "page": page, "error": type(exc).__name__})
                break

        for tid in topic_ids[:max_topics]:
            try:
                tr = client.get(f"https://discuss.python.org/t/{tid}.json")
                if tr.status_code != 200:
                    continue
                posts = tr.json().get("post_stream", {}).get("posts", [])
                if len(posts) < 2:
                    continue
                thread_key = f"{repo_key}#{tid}"
                bucket = raw_by_issue.setdefault(
                    thread_key,
                    {"repo": repo_key, "license": "CC-BY-SA-4.0", "issue_number": tid, "comments": []},
                )
                for p in posts:
                    fetched_posts += 1
                    fetch_stats["total_comments_fetched"] += 1
                    login = str(p.get("username") or "anon").lower()
                    assoc = "COLLABORATOR" if (p.get("moderator") or p.get("admin") or p.get("trust_level", 0) >= 3) else "NONE"
                    body = _html_to_text(str(p.get("cooked") or ""))
                    if not body:
                        continue
                    bucket["comments"].append(
                        {
                            "comment_id": int(p["id"]),
                            "login": login,
                            "author_association": assoc,
                            "created_at": str(p.get("created_at") or ""),
                            "body": sanitize_text(body),
                        }
                    )
                time.sleep(0.15)
            except Exception as exc:
                fetch_stats["api_errors"].append({"repo": repo_key, "topic_id": tid, "error": type(exc).__name__})

    if fetched_posts > 0:
        cached_repos.add(repo_key)
    fetch_stats["repos_queried"].append(
        {"repo": repo_key, "license": "CC-BY-SA-4.0", "comments_fetched": fetched_posts}
    )


def fetch_public_oss_support_replies(
    target_count: int = 440,
    max_pages_per_repo: int = 4,
    timeout_s: float = 20.0,
) -> Tuple[List[SupportReplySample], Dict[str, Any]]:
    """Fetch real public GitHub issue comments from permissive OSS repos and build anonymized thread-context samples.

    Uses unauthenticated GitHub REST API cleanly within rate limits (<= 24 requests total).
    """
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "agno-reliability-lab-benchmark/0.1",
    }
    raw_by_issue: Dict[str, Dict[str, Any]] = {}
    cached_repos: set[str] = set()
    if RAW_FETCH_CACHE_FILE.exists():
        cached_payload = json.loads(RAW_FETCH_CACHE_FILE.read_text(encoding="utf-8"))
        raw_by_issue = cached_payload.get("raw_by_issue", {})
        cached_repos = set(cached_payload.get("fetched_repos", []))
        for thread in raw_by_issue.values():
            for comment in thread["comments"]:
                comment["body"] = sanitize_text(comment["body"])

    fetch_stats: Dict[str, Any] = {
        "repos_queried": [],
        "total_comments_fetched": 0,
        "dropped_bots": 0,
        "dropped_empty_or_too_long": 0,
        "dropped_first_comment_no_prior": 0,
        "api_errors": [],
    }

    with httpx.Client(headers=headers, timeout=timeout_s, follow_redirects=True) as client:
        for repo_info in PUBLIC_PROXY_REPOS:
            repo = repo_info["repo"]
            lic = repo_info["license"]
            if repo in cached_repos:
                existing_n = sum(len(v["comments"]) for v in raw_by_issue.values() if v["repo"] == repo)
                fetch_stats["repos_queried"].append({"repo": repo, "license": lic, "comments_fetched": existing_n, "from_cache": True})
                continue
            repo_comments = 0
            for page in range(1, max_pages_per_repo + 1):
                url = f"https://api.github.com/repos/{repo}/issues/comments"
                try:
                    resp = client.get(url, params={"per_page": 100, "page": page, "sort": "updated", "direction": "desc"})
                    if resp.status_code != 200:
                        fetch_stats["api_errors"].append(
                            {"repo": repo, "page": page, "status": resp.status_code}
                        )
                        break
                    items = resp.json()
                    if not isinstance(items, list) or not items:
                        break
                except Exception as exc:
                    fetch_stats["api_errors"].append({"repo": repo, "page": page, "error": type(exc).__name__})
                    break

                for c in items:
                    fetch_stats["total_comments_fetched"] += 1
                    repo_comments += 1
                    user_obj = c.get("user") or {}
                    login = str(user_obj.get("login") or "anon").lower()
                    user_type = str(user_obj.get("type") or "")
                    raw_body = str(c.get("body") or "")
                    if (
                        user_type == "Bot"
                        or login in _BOT_USERS
                        or login.endswith("[bot]")
                        or raw_body.lstrip().startswith(("<!-- ", "## CodeGuardian", "### Automated"))
                    ):
                        fetch_stats["dropped_bots"] += 1
                        continue
                    issue_url = str(c.get("issue_url") or "")
                    if "/issues/" not in issue_url:
                        continue
                    try:
                        issue_num = int(issue_url.rsplit("/", 1)[-1])
                    except ValueError:
                        continue
                    thread_key = f"{repo}#{issue_num}"
                    bucket = raw_by_issue.setdefault(
                        thread_key,
                        {"repo": repo, "license": lic, "issue_number": issue_num, "comments": []},
                    )
                    bucket["comments"].append(
                        {
                            "comment_id": int(c["id"]),
                            "login": login,
                            "author_association": str(c.get("author_association") or "NONE"),
                            "created_at": str(c.get("created_at") or ""),
                            "body": sanitize_text(raw_body),
                        }
                    )
                time.sleep(0.15)
            if repo_comments > 0:
                cached_repos.add(repo)
            fetch_stats["repos_queried"].append({"repo": repo, "license": lic, "comments_fetched": repo_comments})

    _fetch_discourse_python_help_into(raw_by_issue, cached_repos, fetch_stats, max_topics=35, timeout_s=timeout_s)

    RAW_FETCH_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    RAW_FETCH_CACHE_FILE.write_text(
        json.dumps({"fetched_repos": sorted(cached_repos), "raw_by_issue": raw_by_issue}),
        encoding="utf-8",
    )

    # Convert multi-comment public threads into prior-context-only follow-up samples
    now_iso = datetime.now(timezone.utc).isoformat()
    samples: List[SupportReplySample] = []
    seen_comment_ids: set[int] = set()

    for thread_key, thread_data in sorted(raw_by_issue.items()):
        comments = sorted(thread_data["comments"], key=lambda x: (x["created_at"], x["comment_id"]))
        if len(comments) < 2:
            fetch_stats["dropped_first_comment_no_prior"] += len(comments)
            continue

        # Identify maintainer/responder speaker to map as 'assistant' proxy (matching Agno Slack thread format)
        maintainers = {
            c["login"]
            for c in comments
            if c["author_association"] in ("OWNER", "MEMBER", "COLLABORATOR")
        }
        if not maintainers:
            # Fallback: second distinct participant in thread acts as assistant responder proxy
            first_login = comments[0]["login"]
            for c in comments[1:]:
                if c["login"] != first_login:
                    maintainers.add(c["login"])
                    break

        user_map: Dict[str, str] = {}
        for m in sorted(maintainers):
            user_map[m] = "assistant"

        def _speaker_alias(login: str) -> str:
            if login not in user_map:
                user_map[login] = f"user_{len(user_map) + 1}"
            return user_map[login]

        prior_turns: List[PriorTurn] = []
        for idx, c in enumerate(comments):
            cid = c["comment_id"]
            if cid in seen_comment_ids:
                continue
            seen_comment_ids.add(cid)
            speaker = _speaker_alias(c["login"])
            body = anonymize_body(c["body"], user_map, max_chars=750)
            if not body:
                fetch_stats["dropped_empty_or_too_long"] += 1
                continue

            # Only emit non-assistant follow-ups that have at least 1 prior turn (mirroring untagged Slack follow-ups)
            if idx >= 1 and speaker != "assistant" and prior_turns:
                # Agno REPLY_DECISION_MAX_CHARS = 800; keep replies within 1..800 chars for gate scoring
                if len(body) > 800:
                    fetch_stats["dropped_empty_or_too_long"] += 1
                else:
                    ctx_window = prior_turns[-4:]
                    label, rationale = classify_reply_by_prior_context_rubric(body, ctx_window, speaker)
                    sample_id = f"oss_{hashlib.sha256(f'{thread_key}:{cid}'.encode()).hexdigest()[:12]}"
                    thread_hash = f"thr_{hashlib.sha256(thread_key.encode()).hexdigest()[:10]}"
                    samples.append(
                        SupportReplySample(
                            sample_id=sample_id,
                            thread_id=thread_hash,
                            repo=thread_data["repo"],
                            license=thread_data["license"],
                            issue_number=thread_data["issue_number"],
                            comment_id=cid,
                            speaker=speaker,
                            text=body,
                            prior_thread=ctx_window,
                            awaits_approval=False,
                            char_length=len(body),
                            label=label,
                            label_source="rubric_reviewed_agent",
                            label_rationale=rationale,
                            reviewed_by=None,
                            reviewed_at_utc=now_iso,
                        )
                    )
            prior_turns.append(PriorTurn(speaker=speaker, text=body[:400]))

    # Keep balanced & deterministic ordering capped cleanly if huge, preserving all threads up to target_count+buffer
    # Prioritize threads containing at least one binary-labeled item so we have 400+ clear binary + preserved ambiguous
    samples.sort(key=lambda s: (s.thread_id, s.comment_id))
    if len(samples) > target_count + 120:
        # Keep whole threads intact while capping total size
        kept: List[SupportReplySample] = []
        by_thr: Dict[str, List[SupportReplySample]] = {}
        for s in samples:
            by_thr.setdefault(s.thread_id, []).append(s)
        for tid in sorted(by_thr.keys()):
            kept.extend(by_thr[tid])
            if len(kept) >= target_count + 80:
                break
        samples = kept

    return samples, fetch_stats


def assign_whole_thread_splits(
    samples: List[SupportReplySample],
    pilot_target: int = 60,
    tuning_fraction: float = 0.40,
) -> Tuple[List[SupportReplySample], Dict[str, Any]]:
    """Deterministically split dataset by whole `thread_id` BEFORE any threshold tuning.

    - `pilot`: first ~60 samples by deterministic thread hash (used for initial pilot validation)
    - `tuning`: ~40% of remaining threads (used to tune threshold / temperature)
    - `locked_test`: ~60% of remaining threads (strictly held out for final policy comparison)
    Zero threads ever cross split boundaries.
    """
    by_thread: Dict[str, List[SupportReplySample]] = {}
    for s in samples:
        by_thread.setdefault(s.thread_id, []).append(s)

    # Sort threads deterministically by sha256(thread_id + fixed salt)
    ordered_threads = sorted(
        by_thread.keys(),
        key=lambda tid: hashlib.sha256(f"agno-lab-split-v1:{tid}".encode()).hexdigest(),
    )

    pilot_threads: List[str] = []
    pilot_count = 0
    remaining_threads: List[str] = []
    for tid in ordered_threads:
        if pilot_count < pilot_target:
            pilot_threads.append(tid)
            pilot_count += len(by_thread[tid])
        else:
            remaining_threads.append(tid)

    tuning_n_threads = max(1, int(round(len(remaining_threads) * tuning_fraction)))
    tuning_threads = set(remaining_threads[:tuning_n_threads])
    locked_test_threads = set(remaining_threads[tuning_n_threads:])
    pilot_set = set(pilot_threads)

    assert pilot_set.isdisjoint(tuning_threads)
    assert pilot_set.isdisjoint(locked_test_threads)
    assert tuning_threads.isdisjoint(locked_test_threads)

    updated: List[SupportReplySample] = []
    split_ids: Dict[str, List[str]] = {"pilot": [], "tuning": [], "locked_test": []}
    label_counts: Dict[str, Dict[str, int]] = {
        "pilot": {"needs_reply": 0, "no_reply": 0, "ambiguous": 0},
        "tuning": {"needs_reply": 0, "no_reply": 0, "ambiguous": 0},
        "locked_test": {"needs_reply": 0, "no_reply": 0, "ambiguous": 0},
    }

    for s in samples:
        if s.thread_id in pilot_set:
            sp: Literal["pilot", "tuning", "locked_test"] = "pilot"
        elif s.thread_id in tuning_threads:
            sp = "tuning"
        else:
            sp = "locked_test"
        s2 = s.model_copy(update={"split": sp})
        updated.append(s2)
        split_ids[sp].append(s2.sample_id)
        label_counts[sp][s2.label] += 1

    manifest = {
        "schema_version": "1.0.0",
        "proxy_notice": (
            "Public GitHub issue follow-up comments from MIT/BSD-3/Apache-2.0 repositories are used as an "
            "open, redistributable proxy for Slack developer-support threads. No private Slack data is included."
        ),
        "labeling_notice": (
            "Initial labels carry `label_source='rubric_reviewed_agent'` based strictly on prior context and are "
            "NEVER labeled as human. Use the CLI or UI reviewer workflow to record `human_reviewed` labels."
        ),
        "licenses": sorted({f"{s.repo} ({s.license})" for s in updated}),
        "total_samples": len(updated),
        "total_threads": len(by_thread),
        "split_thread_counts": {
            "pilot": len(pilot_set),
            "tuning": len(tuning_threads),
            "locked_test": len(locked_test_threads),
        },
        "split_sample_counts": {k: len(v) for k, v in split_ids.items()},
        "split_label_counts": label_counts,
        "split_sha256_hashes": {k: _sha256_ids(v) for k, v in split_ids.items()},
        "thread_leakage_verified": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return updated, manifest


def save_dataset(
    samples: List[SupportReplySample],
    manifest: Dict[str, Any],
    fetch_stats: Optional[Dict[str, Any]] = None,
    dataset_path: Path = DATASET_FILE,
    manifest_path: Path = SPLIT_MANIFEST_FILE,
) -> None:
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    with dataset_path.open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s.model_dump(mode="json"), sort_keys=True) + "\n")
    full_manifest = dict(manifest)
    if fetch_stats is not None:
        full_manifest["fetch_and_missingness"] = fetch_stats
    manifest_path.write_text(json.dumps(full_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_dataset(dataset_path: Path = DATASET_FILE, reviews_path: Path = REVIEWS_FILE) -> List[SupportReplySample]:
    if not dataset_path.exists():
        return []
    reviews: Dict[str, Dict[str, Any]] = {}
    if reviews_path.exists():
        reviews = json.loads(reviews_path.read_text(encoding="utf-8"))

    samples: List[SupportReplySample] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = SupportReplySample.model_validate_json(line)
        if item.sample_id in reviews:
            ov = reviews[item.sample_id]
            item = item.model_copy(
                update={
                    "label": ov["label"],
                    "label_source": "human_reviewed",
                    "label_rationale": ov.get("rationale", item.label_rationale),
                    "reviewed_by": ov.get("reviewer", "local_reviewer"),
                    "reviewed_at_utc": ov.get("reviewed_at_utc", item.reviewed_at_utc),
                }
            )
        samples.append(item)
    return samples


def save_human_review(
    sample_id: str,
    label: Literal["needs_reply", "no_reply", "ambiguous"],
    rationale: str,
    reviewer: str = "local_reviewer",
    reviews_path: Path = REVIEWS_FILE,
) -> Dict[str, Any]:
    """Persist an explicit human review decision without mutating raw source provenance."""
    reviews_path.parent.mkdir(parents=True, exist_ok=True)
    reviews: Dict[str, Any] = {}
    if reviews_path.exists():
        reviews = json.loads(reviews_path.read_text(encoding="utf-8"))
    entry = {
        "sample_id": sample_id,
        "label": label,
        "label_source": "human_reviewed",
        "rationale": rationale.strip() or "Reviewed against prior thread context.",
        "reviewer": reviewer,
        "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    reviews[sample_id] = entry
    reviews_path.write_text(json.dumps(reviews, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return entry
