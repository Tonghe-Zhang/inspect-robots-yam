"""Private credentials and explicit recovery for remote robot sessions."""

from __future__ import annotations

import argparse
import base64
import getpass
import json
import os
import time
from pathlib import Path
from urllib.parse import urlsplit


class RemoteConnectionError(RuntimeError):
    """The remote connection failed; playback must remain held until recovery."""


def expired(token: str, *, now: float | None = None) -> bool:
    """Use JWT expiry only to stop early, never as authentication verification."""
    try:
        part = token.split(".")[1]
        expiry = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))["exp"]
        return float(expiry) <= (time.time() if now is None else now) + 5
    except (IndexError, ValueError, KeyError, TypeError):
        return False  # Opaque tokens are checked by the server.


def token_ready(path: Path) -> bool:
    """Check local presence and expiry without exposing the token."""
    try:
        token = path.read_text().strip()
        return bool(token) and not expired(token)
    except OSError:
        return False


def save_private(path: Path, text: str) -> None:
    """Replace a private credential or explicit resume marker atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    import tempfile

    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".credentials-")
    temp = Path(name)
    with os.fdopen(fd, "w") as stream:
        stream.write(text)
    os.chmod(temp, 0o600)
    temp.replace(path)


def prepare(endpoint: str | None, token_file: str, *, renew: bool = False) -> str:
    """Prompt before hardware startup, or from a separate recovery terminal."""
    while not endpoint or urlsplit(endpoint).scheme != "wss" or not urlsplit(endpoint).hostname:
        endpoint = input("Remote model WebSocket endpoint (wss://...): ").strip()
    path = Path(token_file).expanduser()
    if renew or not token_ready(path):
        while True:
            token = getpass.getpass("Funnel token (hidden): ").strip()
            if token and not expired(token):
                save_private(path, token)
                break
            print("Token is empty or expired; enter a new token.")
    os.environ["OMNI_TOKEN_FILE"] = str(path)
    return endpoint


def main() -> None:
    """Prompt for renewal and explicit resume outside the operator console."""
    parser = argparse.ArgumentParser(description="Renew credentials while the robot holds position")
    parser.add_argument("--token-file", required=True)
    parser.add_argument("--resume-file", required=True)
    args = parser.parse_args()
    # This command changes credentials only; the running client owns the endpoint.
    prepare("wss://configured-endpoint/", args.token_file, renew=True)
    if input("Create a fresh model episode and resume motion? Type RESUME: ").strip() == "RESUME":
        save_private(Path(args.resume_file), "resume")
    else:
        print("Credentials updated. Robot remains paused.")


if __name__ == "__main__":
    main()
