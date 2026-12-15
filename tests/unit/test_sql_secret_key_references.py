"""SQL text cannot name a server secret as the key of `aes_*` or `hmac_sha256`.

The Python API takes ``key='env:NAME'`` (or ``file:``/``cmd:``) so a key never enters a plan:
the data plane reads it on the machine that runs the query. From SQL text, which can come
from any client a server answers, that same resolution was an oracle on the server's keys:
``SELECT aes_decrypt(ssn, 'env:AES_KEY')`` returned the plaintext an `Encrypt` mask hid, and
``hmac_sha256('guess', 'env:HMAC_KEY')`` let a caller test guesses against a `Pseudonymize`
mask. SQL now refuses a reference there, while governance masks, which the catalog builds as
expressions rather than parsing from SQL, keep applying to SQL reads.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

import batcher as bt
from batcher._internal.errors import SQLUnsupportedError
from batcher.governance import Encrypt, Pseudonymize
from batcher.plan.functions.security import _KEY_REF_SCHEMES

pytestmark = pytest.mark.unit

_KEY = "ab" * 32  # the secret behind the reference: 32 bytes as hex
_SSN = "123-45-6789"


@pytest.fixture(autouse=True)
def _server_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BC_TEST_SQL_KEY", _KEY)


@pytest.fixture
def session() -> bt.Session:
    """A column encrypted under the server's key, as an `Encrypt` mask would leave it."""
    encrypted = bt.from_pydict({"ssn": [_SSN]}).select(
        c=bt.aes_encrypt(bt.col("ssn"), "env:BC_TEST_SQL_KEY")
    )
    s = bt.Session()
    s.register("t", encrypted)
    return s


@pytest.mark.parametrize("scheme", _KEY_REF_SCHEMES)
@pytest.mark.parametrize(
    "template",
    [
        "SELECT aes_decrypt(c, '{ref}') AS p FROM t",
        "SELECT aes_decrypt(c, key => '{ref}') AS p FROM t",
        "SELECT aes_encrypt('guess', '{ref}') AS p",
        "SELECT hmac_sha256('guess', '{ref}') AS p",
        "SELECT * FROM t WHERE c IN (SELECT aes_encrypt('guess', '{ref}'))",
    ],
)
def test_a_key_reference_in_sql_text_is_refused(session, scheme, template) -> None:
    ref = f"{scheme}BC_TEST_SQL_KEY"
    with pytest.raises(SQLUnsupportedError, match="secret reference"):
        session.sql(template.format(ref=ref))


def test_a_bound_parameter_is_refused_like_a_literal(session) -> None:
    """A `?` binds as a literal before translation, which is how a Flight SQL client sends it."""
    with pytest.raises(SQLUnsupportedError, match="secret reference"):
        session.sql("SELECT aes_decrypt(c, ?) AS p FROM t", params=["env:BC_TEST_SQL_KEY"])


def test_a_sql_filter_string_on_a_dataset_is_refused_too(session) -> None:
    encrypted = session.sql("SELECT c FROM t")
    with pytest.raises(SQLUnsupportedError, match="secret reference"):
        encrypted.filter("aes_decrypt(c, 'env:BC_TEST_SQL_KEY') = '123-45-6789'")


def test_an_inline_key_is_still_accepted_because_it_is_the_callers_own() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the inline-key SecurityWarning
        got = bt.sql("SELECT hmac_sha256('a@x.com', 'my-key') AS p").to_pydict()
        want = bt.from_pydict({"e": ["a@x.com"]}).select(p=bt.hmac_sha256(bt.col("e"), "my-key"))
    assert got == want.to_pydict()


def test_the_python_api_still_resolves_a_reference(session) -> None:
    """The refusal is SQL's: a pipeline author's own code may still use the server key."""
    out = session.table("t").select(p=bt.aes_decrypt(bt.col("c"), "env:BC_TEST_SQL_KEY"))
    assert out.to_pydict() == {"p": [_SSN]}


# --- governance masks keep working through SQL -----------------------------------------


@pytest.fixture
def lake(tmp_path: Path) -> tuple[bt.Session, str]:
    """A session over a storage-backed catalog table, so SQL reads it inside the block."""
    catalog = bt.Catalog.from_directory(str(tmp_path / "wh"), name="wh")
    catalog.create_table("people", bt.from_pydict({"id": [1], "ssn": [_SSN]}))
    s = bt.Session()
    s.catalog.attach(catalog)
    s.sql("USE wh.main")
    return s, str(tmp_path / "wh" / "main" / "people")


@pytest.mark.parametrize(
    ("mask", "expected"),
    [
        (Encrypt("env:BC_TEST_SQL_KEY"), lambda c: bt.aes_encrypt(c, "env:BC_TEST_SQL_KEY")),
        (Pseudonymize("env:BC_TEST_SQL_KEY"), lambda c: bt.hmac_sha256(c, "env:BC_TEST_SQL_KEY")),
    ],
    ids=["encrypt", "pseudonymize"],
)
def test_a_masked_column_read_through_sql_still_shows_the_mask(lake, mask, expected) -> None:
    session, path = lake
    catalog = bt.SecurityCatalog().mask_column(path, "ssn", mask)
    with bt.security(catalog, bt.Principal("ana", roles=["analyst"])):
        got = session.sql("SELECT ssn FROM people").to_pydict()
    want = bt.from_pydict({"ssn": [_SSN]}).select(ssn=expected(bt.col("ssn"))).to_pydict()
    assert got == want
    assert got["ssn"] != [_SSN]


def test_explain_shows_the_reference_and_never_the_resolved_key(lake) -> None:
    session, path = lake
    catalog = bt.SecurityCatalog().mask_column(path, "ssn", Encrypt("env:BC_TEST_SQL_KEY"))
    with bt.security(catalog, bt.Principal("ana", roles=["analyst"])):
        governed = session.sql("SELECT ssn FROM people")
    rendered = governed.explain(format="json")
    assert "env:BC_TEST_SQL_KEY" in rendered
    assert _KEY not in rendered
    # Positive control: the JSON renders each key slot as written, so a key that were in
    # the plan would be in it.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the inline-key SecurityWarning
        inline = bt.from_pydict({"ssn": [_SSN]}).select(c=bt.aes_encrypt(bt.col("ssn"), _KEY))
    assert _KEY in inline.explain(format="json")
