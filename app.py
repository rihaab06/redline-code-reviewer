import json
import os

from flask import Flask, Response, jsonify, render_template, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.middleware.proxy_fix import ProxyFix

from code_review_agent import app as review_app
from code_review_agent import parse_pr_url

flask_app = Flask(__name__)

# Hosting platforms put a proxy in front of the app; this makes the real
# visitor IP available so rate limiting works per person.
flask_app.wsgi_app = ProxyFix(flask_app.wsgi_app, x_for=1)

limiter = Limiter(get_remote_address, app=flask_app, storage_uri="memory://")

# Limits protect your free Gemini quota from being used up by strangers.
# Change them in your host's environment settings, no code edit needed.
PER_VISITOR_LIMIT = os.getenv("RATE_LIMIT", "5 per hour;20 per day")
GLOBAL_LIMIT = os.getenv("GLOBAL_LIMIT", "200 per day")


@flask_app.errorhandler(429)
def too_many_requests(_e):
    return jsonify(error="Too many reviews right now. Please try again later."), 429


@flask_app.route("/")
def index():
    return render_template("dashboard.html")


@flask_app.route("/health")
def health():
    return {"status": "ok"}


@flask_app.route("/review", methods=["POST"])
@limiter.limit(PER_VISITOR_LIMIT)
@limiter.limit(GLOBAL_LIMIT, key_func=lambda: "global")
def review():
    body = request.get_json(silent=True) or {}
    pr_url = str(body.get("pr_url", "")).strip()

    if not pr_url or len(pr_url) > 300:
        return jsonify(error="Please enter a pull request link."), 400
    try:
        parse_pr_url(pr_url)
    except ValueError:
        return jsonify(error="That doesn't look like a pull request link. "
                             "Use https://github.com/owner/repo/pull/123"), 400

    def generate():
        initial_state = {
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
        }

        try:
            for chunk in review_app.stream(initial_state, stream_mode="updates"):
                for node_name, updates in chunk.items():
                    event = {"node": node_name, "status": "done", "data": {}}

                    if "error" in updates and updates["error"]:
                        event["status"] = "error"
                        event["data"]["error"] = updates["error"]
                    elif "pr_title" in updates:
                        event["data"]["pr_title"] = updates.get("pr_title")
                        event["data"]["pr_description"] = updates.get("pr_description")
                        event["data"]["files_count"] = len(updates.get("pr_files") or [])
                    elif "bugs_review" in updates:
                        event["data"]["review"] = updates["bugs_review"]
                    elif "style_review" in updates:
                        event["data"]["review"] = updates["style_review"]
                    elif "security_review" in updates:
                        event["data"]["review"] = updates["security_review"]
                    elif "final_report" in updates:
                        event["data"]["report"] = updates["final_report"]

                    yield f"data: {json.dumps(event)}\n\n"

            yield f"data: {json.dumps({'node': '__end__', 'status': 'done', 'data': {}})}\n\n"

        except Exception as e:
            flask_app.logger.exception("Review failed")
            yield f"data: {json.dumps({'node': '__error__', 'status': 'error', 'data': {'error': 'Something went wrong while reviewing. Please try again.'}})}\n\n"

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    # Local use only. On a host, gunicorn starts the app instead (see Procfile).
    flask_app.run(debug=os.getenv("FLASK_DEBUG") == "1", port=int(os.getenv("PORT", 5001)))