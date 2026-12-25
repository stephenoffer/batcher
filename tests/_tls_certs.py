"""Throwaway certificates for a test that needs a TLS handshake to really happen."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from batcher.config import ShuffleTlsConfig

SERVER_NAME = "shuffle.test"


def shuffle_tls(directory: Path) -> ShuffleTlsConfig:
    """A CA, and a server certificate it signed for `SERVER_NAME`, written under `directory`."""
    if shutil.which("openssl") is None:
        pytest.skip("openssl is not installed")

    def openssl(*args: str) -> None:
        subprocess.run(["openssl", *args], cwd=directory, check=True, capture_output=True)

    new_key = ("-newkey", "rsa:2048", "-nodes", "-keyout")
    openssl("req", "-x509", *new_key, "ca.key", "-out", "ca.pem", "-days", "2", "-subj", "/CN=ca")
    openssl("req", *new_key, "server.key", "-out", "server.csr", "-subj", f"/CN={SERVER_NAME}")
    (directory / "san.txt").write_text(
        f"subjectAltName=DNS:{SERVER_NAME}\nbasicConstraints=CA:FALSE\n"
    )
    signed_by = ("-CA", "ca.pem", "-CAkey", "ca.key", "-CAcreateserial", "-extfile", "san.txt")
    openssl("x509", "-req", "-in", "server.csr", "-out", "server.pem", "-days", "2", *signed_by)
    return ShuffleTlsConfig(
        enabled=True,
        ca_cert_path=str(directory / "ca.pem"),
        server_cert_path=str(directory / "server.pem"),
        server_key_path=str(directory / "server.key"),
        server_name=SERVER_NAME,
    )
