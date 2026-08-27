"""Shared IQM token loading for the beast_deploy scripts.

Prefers a token file (checked at a few sensible relative locations) over
re-typing/exporting the token each session; falls back to a pre-exported
IQM_TOKEN env var, then an interactive prompt.

We read the file ourselves and set IQM_TOKEN directly, rather than pointing
cudaq/iqm-client at it via IQM_TOKENS_FILE/tokens_file= -- those expect a
specific (possibly structured/JSON) tokens-file format we haven't confirmed
this file matches; treating it as a plain string sidesteps that assumption
entirely.
"""
import getpass
import os
from pathlib import Path

TOKEN_FILENAME = ".iqmclient_eqe1_token"


def load_iqm_token() -> str:
    if "IQM_TOKEN" in os.environ:
        return os.environ["IQM_TOKEN"]

    here = Path(__file__).resolve().parent
    candidates = [
        here / TOKEN_FILENAME,
        here.parent / TOKEN_FILENAME,
        Path.home() / TOKEN_FILENAME,
    ]
    for path in candidates:
        if path.exists():
            token = path.read_text().strip()
            os.environ["IQM_TOKEN"] = token
            print(f"IQM_TOKEN loaded from {path}")
            return token

    token = getpass.getpass("IQM Resonance API token: ")
    os.environ["IQM_TOKEN"] = token
    return token
