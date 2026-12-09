"""A verified token must expire, and OIDC discovery must not fetch signing keys in plaintext.

Two ways a credential check passed while proving less than it claimed:

* A token with no `exp`, or an `exp` that is not a finite number, verified and then never
  expired, because a principal with no expiry is treated as current forever.
* `JwtVerifier.from_issuer` fetched the discovery document, and then the key set, from
  whatever URL it was given, ``http://`` included. Whoever answers a plaintext fetch
  chooses the keys, and so can mint any token. Loopback stays allowed: that traffic never
  leaves the machine, and a local development issuer is what the OIDC tests run against.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import time

import pytest

from batcher.governance.authn import AuthenticationError, HmacTokenVerifier, JwtVerifier, verifiers

pytestmark = pytest.mark.unit

_KEY = "expiry-test-key"


def _signed(claims_json: str) -> str:
    """An HMAC token over a raw claims document, signed with the right key."""
    payload = base64.urlsafe_b64encode(claims_json.encode()).decode().rstrip("=")
    sig = hmac.new(_KEY.encode(), payload.encode(), hashlib.sha256).digest()
    return f"{payload}.{base64.urlsafe_b64encode(sig).decode().rstrip('=')}"


@pytest.mark.parametrize(
    "exp",
    [
        "",
        ', "exp": null',
        ', "exp": "9999999999"',
        ', "exp": true',
        ', "exp": NaN',
        ', "exp": Infinity',
    ],
    ids=["absent", "null", "string", "bool", "nan", "infinity"],
)
def test_an_hmac_token_without_a_finite_numeric_expiry_is_rejected(exp: str) -> None:
    token = _signed(f'{{"sub": "ana", "roles": ["analyst"]{exp}}}')
    with pytest.raises(AuthenticationError, match="no numeric expiry"):
        HmacTokenVerifier(key=_KEY).verify(token)


def test_an_hmac_token_with_an_expiry_carries_it_onto_the_principal() -> None:
    later = time.time() + 60
    principal = HmacTokenVerifier(key=_KEY).verify(
        _signed(json.dumps({"sub": "ana", "exp": later}))
    )
    assert principal.expires_at == later


# --- discovery -------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _fresh_discovery_cache():
    verifiers._discovered.clear()
    yield
    verifiers._discovered.clear()


@pytest.mark.parametrize(
    "issuer", ["http://idp.example", "http://10.0.0.5/realm", "ftp://idp.example", "idp.example"]
)
def test_a_non_https_issuer_is_refused_before_anything_is_fetched(monkeypatch, issuer) -> None:
    fetched: list[str] = []
    monkeypatch.setattr("urllib.request.urlopen", lambda url, timeout: fetched.append(url))
    with pytest.raises(AuthenticationError, match="not https"):
        JwtVerifier.from_issuer(issuer, audience="batcher")
    assert fetched == []


def _publishing(monkeypatch, jwks_uri: str) -> None:
    """Answer every discovery fetch with a document naming `jwks_uri`."""
    document = json.dumps({"jwks_uri": jwks_uri}).encode()
    monkeypatch.setattr("urllib.request.urlopen", lambda url, timeout: io.BytesIO(document))


def test_an_https_issuer_publishing_a_plaintext_key_set_is_refused(monkeypatch) -> None:
    _publishing(monkeypatch, "http://keys.example/jwks.json")
    with pytest.raises(AuthenticationError, match="jwks_uri"):
        JwtVerifier.from_issuer("https://idp.example", audience="batcher")


@pytest.mark.parametrize(
    ("issuer", "jwks_uri"),
    [
        ("https://idp.example", "https://keys.example/jwks.json"),
        ("http://localhost:8080/realm", "http://localhost:8080/realm/certs"),
        ("http://127.0.0.1:9000", "http://[::1]:9000/jwks.json"),
    ],
    ids=["https", "localhost", "loopback-ip"],
)
def test_https_or_loopback_discovery_binds_to_the_published_keys(monkeypatch, issuer, jwks_uri):
    _publishing(monkeypatch, jwks_uri)
    assert JwtVerifier.from_issuer(issuer, audience="batcher").jwks_url == jwks_uri


@pytest.mark.parametrize(
    "jwks_url",
    ["http://idp.example/jwks.json", "ftp://idp.example/jwks.json"],
    ids=["plain-http", "not-http"],
)
def test_an_explicit_plaintext_key_set_is_refused_at_construction(jwks_url) -> None:
    """`jwks_url=` skips discovery, so it must carry the same https rule discovery does."""
    with pytest.raises(AuthenticationError, match="not https"):
        JwtVerifier(jwks_url=jwks_url, issuer="https://idp.example", audience="batcher")


@pytest.mark.parametrize(
    "jwks_url", ["https://idp.example/jwks.json", "http://127.0.0.1:8080/jwks.json"]
)
def test_an_https_or_loopback_key_set_is_accepted(jwks_url) -> None:
    verifier = JwtVerifier(jwks_url=jwks_url, issuer="https://idp.example", audience="batcher")
    assert verifier.jwks_url == jwks_url
