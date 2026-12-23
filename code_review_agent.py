import sys
import os
import re
from typing import TypedDict

from dotenv import load_dotenv
from github import Auth, Github
from github.GithubException import GithubException
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

script_dir = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(script_dir, ".env"))

# Change the model name here if Google retires it (one place for all four steps)
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

# Cap the diff size so one huge PR can't use up your quota or exceed the model limit.
MAX_DIFF_CHARS = 60_000


# ── State ────────────────────────────────────────────────────────────────────

class ReviewState(TypedDict):
    pr_url: str
    pr_title: str | None
    pr_description: str | None
    pr_diff: str | None
    pr_files: list[dict] | None
    error: str | None
    bugs_review: str | None
    style_review: str | None
    security_review: str | None
    final_report: str | None


# ── Helpers ──────────────────────────────────────────────────────────────────

def parse_pr_url(url: str) -> tuple[str, str, int]:
    pattern = r"(?:https?://)?github\.com/([^/]+)/([^/]+)/pull/(\d+)"
    match = re.match(pattern, url.strip())
    if not match:
        raise ValueError(
            f"Invalid PR URL: {url}\n"
            f"Expected format: https://github.com/owner/repo/pull/123"
        )
    return match.group(1), match.group(2), int(match.group(3))


def to_text(content) -> str:
    """Gemini may return a plain string or a list of content blocks.
    Always return plain text so the rest of the app can rely on a string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part if isinstance(part, str) else part.get("text", "")
            for part in content
        )
    return str(content)


# ── Nodes ────────────────────────────────────────────────────────────────────

def fetch_pr_data(state: ReviewState) -> dict:
    try:
        owner, repo, pr_number = parse_pr_url(state["pr_url"])
    except ValueError as e:
        return {"error": str(e)}

    token = os.getenv("GITHUB_TOKEN")
    if not token:
        return {"error": "GITHUB_TOKEN not set in environment or .env file"}

    try:
        g = Github(auth=Auth.Token(token))
        repository = g.get_repo(f"{owner}/{repo}")
        pr = repository.get_pull(pr_number)
    except GithubException as e:
        msg = e.data.get("message", str(e)) if hasattr(e, "data") and e.data else str(e)
        return {"error": f"GitHub API error: {msg}"}

    # A hosted copy uses YOUR token, so never expose private repositories.
    if repository.private:
        return {"error": "Only public repositories can be reviewed."}

    files = []
    diff_parts = []
    for f in pr.get_files():
        files.append({
            "filename": f.filename,
            "status": f.status,
            "patch": f.patch or "",
        })
        if f.patch:
            diff_parts.append(f"--- {f.filename} ({f.status}) ---\n{f.patch}")

    diff = "\n\n".join(diff_parts)
    if len(diff) > MAX_DIFF_CHARS:
        diff = diff[:MAX_DIFF_CHARS] + "\n\n[... diff truncated because the pull request is large ...]"

    return {
        "pr_title": pr.title,
        "pr_description": pr.body or "(no description)",
        "pr_diff": diff,
        "pr_files": files,
        "error": None,
    }


def review_bugs(state: ReviewState) -> dict:
    if state.get("error"):
        return {"bugs_review": f"Skipped — {state['error']}"}

    prompt = f"""You are an expert code reviewer specializing in correctness and logic bugs.

Analyze the following pull request diff and identify any correctness or logic bugs.

**PR Title:** {state['pr_title']}
**PR Description:** {state['pr_description']}

**Diff:**
```
{state['pr_diff']}
```

For each bug found, provide:
1. **File and location** (filename and approximate line in the diff)
2. **Severity** (Critical / Major / Minor)
3. **Description** of the bug
4. **Suggestion** for how to fix it

If no bugs are found, state that the code looks correct.
Focus only on correctness issues: off-by-one errors, null/None handling, race conditions,
incorrect logic, missing edge cases, type mismatches, wrong return values, and similar defects.
Do NOT comment on style or security — other reviewers handle those."""

    try:
        response = llm.invoke(prompt)
        return {"bugs_review": to_text(response.content)}
    except Exception as e:
        return {"bugs_review": f"Error during bug review: {e}"}


def review_style(state: ReviewState) -> dict:
    if state.get("error"):
        return {"style_review": f"Skipped — {state['error']}"}

    prompt = f"""You are an expert code reviewer specializing in code style and best practices.

Analyze the following pull request diff for code style issues.

**PR Title:** {state['pr_title']}
**PR Description:** {state['pr_description']}

**Diff:**
```
{state['pr_diff']}
```

For each style issue found, provide:
1. **File and location** (filename and approximate line in the diff)
2. **Category** (Naming / Formatting / Readability / Documentation / Best Practice / DRY)
3. **Description** of the issue
4. **Suggestion** for improvement

Focus only on style concerns: variable naming conventions, function length, code duplication,
missing docstrings, inconsistent formatting, dead code, overly complex expressions,
magic numbers, and similar maintainability issues.
Do NOT comment on correctness bugs or security — other reviewers handle those."""

    try:
        response = llm.invoke(prompt)
        return {"style_review": to_text(response.content)}
    except Exception as e:
        return {"style_review": f"Error during style review: {e}"}


def review_security(state: ReviewState) -> dict:
    if state.get("error"):
        return {"security_review": f"Skipped — {state['error']}"}

    prompt = f"""You are an expert security auditor reviewing code for vulnerabilities.

Analyze the following pull request diff for security vulnerabilities.

**PR Title:** {state['pr_title']}
**PR Description:** {state['pr_description']}

**Diff:**
```
{state['pr_diff']}
```

For each vulnerability found, provide:
1. **File and location** (filename and approximate line in the diff)
2. **Severity** (Critical / High / Medium / Low)
3. **CWE Category** (if applicable, e.g., CWE-79 XSS, CWE-89 SQL Injection)
4. **Description** of the vulnerability
5. **Remediation** steps

Look for: SQL injection, XSS, command injection, path traversal, hardcoded secrets/credentials,
insecure deserialization, missing input validation, improper authentication/authorization,
sensitive data exposure, insecure dependencies, and similar security concerns.
Do NOT comment on correctness bugs or style — other reviewers handle those."""

    try:
        response = llm.invoke(prompt)
        return {"security_review": to_text(response.content)}
    except Exception as e:
        return {"security_review": f"Error during security review: {e}"}


def summarize(state: ReviewState) -> dict:
    if state.get("error"):
        return {"final_report": f"Review could not be completed.\nError: {state['error']}"}

    prompt = f"""You are a senior engineering lead. Combine the following three independent code reviews
into a single, well-structured final report for the pull request.

**PR Title:** {state['pr_title']}
**PR Description:** {state['pr_description']}

---
**Correctness Review:**
{state['bugs_review']}

---
**Style Review:**
{state['style_review']}

---
**Security Review:**
{state['security_review']}

---

Produce a final report with these sections:
1. **Executive Summary** — 2-3 sentence overall assessment and a recommendation (Approve / Request Changes / Needs Discussion)
2. **Critical Issues** — any Critical or High severity findings from any category (if none, say "None")
3. **Correctness Findings** — summarized from the bugs review
4. **Style Findings** — summarized from the style review
5. **Security Findings** — summarized from the security review
6. **Overall Recommendation** — final verdict with reasoning

Be concise. Do not repeat verbatim — synthesize and deduplicate. If reviewers found no issues
in a category, note that positively."""

    try:
        response = llm.invoke(prompt)
        return {"final_report": to_text(response.content)}
    except Exception as e:
        return {"final_report": f"Error during summarization: {e}"}


# ── Graph ────────────────────────────────────────────────────────────────────

graph = StateGraph(ReviewState)

graph.add_node("fetch_pr_data", fetch_pr_data)
graph.add_node("review_bugs", review_bugs)
graph.add_node("review_style", review_style)
graph.add_node("review_security", review_security)
graph.add_node("summarize", summarize)

graph.add_edge(START, "fetch_pr_data")

# Fan-out: fetch → 3 parallel reviewers
graph.add_edge("fetch_pr_data", "review_bugs")
graph.add_edge("fetch_pr_data", "review_style")
graph.add_edge("fetch_pr_data", "review_security")

# Fan-in: 3 reviewers → summarize
graph.add_edge("review_bugs", "summarize")
graph.add_edge("review_style", "summarize")
graph.add_edge("review_security", "summarize")

graph.add_edge("summarize", END)

app = graph.compile()


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) != 2:
        print("Usage: python code_review_agent.py <github_pr_url>")
        print("Example: python code_review_agent.py https://github.com/owner/repo/pull/123")
        sys.exit(1)

    pr_url = sys.argv[1]

    if not os.getenv("GOOGLE_API_KEY"):
        print("Error: GOOGLE_API_KEY not set. Add it to .env file.")
        sys.exit(1)
    if not os.getenv("GITHUB_TOKEN"):
        print("Error: GITHUB_TOKEN not set. Add it to .env file.")
        sys.exit(1)

    print(f"Reviewing PR: {pr_url}")
    print("Running parallel reviews (bugs, style, security)...\n")

    result = app.invoke({
        "pr_url": pr_url,
        "pr_title": None,
        "pr_description": None,
        "pr_diff": None,
        "pr_files": None,
        "error": None,
        "bugs_review": None,
        "style_review": None,
        "security_review": None,
        "final_report": None,
    })

    print("=" * 80)
    print("CODE REVIEW REPORT")
    print("=" * 80)
    print(f"PR: {result.get('pr_title', 'Unknown')}")
    print(f"URL: {pr_url}")
    print("=" * 80)
    print()

    if result.get("final_report"):
        print(result["final_report"])
    else:
        print("No report generated.")
        if result.get("error"):
            print(f"Error: {result['error']}")


if __name__ == "__main__":
    main()