"""Deploy the service to a Hugging Face Docker Space via the Hub API (no git).

Uploads the app code, catalog, Dockerfile, requirements, and README (which carries
the HF Space header) to a Space, creating it if needed. The embedding index is
rebuilt inside the Docker image, so we don't upload it.

Usage:
  # token can be passed or read from HF_TOKEN env var
  python deploy_hf.py --space <user>/<space-name> --token hf_xxx

Then set the GEMINI_API_KEY secret on the Space (Settings -> Variables & secrets),
or pass --gemini-key to have this script set it for you.
"""

from __future__ import annotations

import argparse
import os
import sys

from huggingface_hub import HfApi

# Only these paths are needed to build+run the image. Everything else (venv,
# secrets, raw HTML, dev scripts, embeddings cache) is excluded.
ALLOW = [
    "app/**",
    "data/catalog.json",
    "Dockerfile",
    "requirements.txt",
    "README.md",
    ".dockerignore",
]
IGNORE = [
    ".venv/**",
    "**/__pycache__/**",
    ".env",
    "data/raw_html/**",
    "data/embeddings.*",
    "data/slug_snapshots.json",
    "scraper/**",
    "eval/**",
    "tests/**",
    "GenAI_SampleConversations/**",
    "*.pdf",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, help="<user>/<space-name>")
    ap.add_argument("--token", default=os.getenv("HF_TOKEN"), help="HF write token (or $HF_TOKEN)")
    ap.add_argument("--gemini-key", default="", help="optional: set GEMINI_API_KEY secret on the Space")
    ap.add_argument("--groq-key", default="", help="optional: set GROQ_API_KEY secret on the Space")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    if not args.token:
        sys.exit("No token. Pass --token or set HF_TOKEN (create one at https://huggingface.co/settings/tokens).")

    api = HfApi(token=args.token)
    api.create_repo(repo_id=args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
    print(f"Space ready: https://huggingface.co/spaces/{args.space}")

    if args.gemini_key:
        api.add_space_secret(repo_id=args.space, key="GEMINI_API_KEY", value=args.gemini_key)
        print("Set GEMINI_API_KEY secret.")
    if args.groq_key:
        api.add_space_secret(repo_id=args.space, key="GROQ_API_KEY", value=args.groq_key)
        print("Set GROQ_API_KEY secret.")

    api.upload_folder(
        repo_id=args.space,
        repo_type="space",
        folder_path=os.path.dirname(os.path.abspath(__file__)),
        allow_patterns=ALLOW,
        ignore_patterns=IGNORE,
        commit_message="Deploy SHL Assessment Recommender",
    )
    host = args.space.replace("/", "-")
    print("Uploaded. The Space will build the Docker image (first build ~a few minutes).")
    print(f"  Health: https://{host}.hf.space/health")
    print(f"  Chat:   https://{host}.hf.space/chat")


if __name__ == "__main__":
    main()
