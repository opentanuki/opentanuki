"""Public Ed25519 keys that this release trusts, keyed by permanent key ID.

Trust comes only from this file. A manifest can revoke a key but cannot add
one, and no configuration file or environment variable can extend the list.

Each entry gives the standard Base64 encoding of the 32-byte raw public key
and the roles it may sign: ``manifest`` (manifest.signed.json),
``leaderboards`` (maps/{id}/leaders.signed.json) and ``artifacts``
(artifacts/{digest}.json).

Rotation:

1. Generate the new key offline under a fresh ID. IDs are never reused.
2. Release the package with both the old and the new key listed here.
3. Sign with both keys (the ``signatures`` envelope form) until releases
   without the new key are no longer supported, then sign with the new key.
4. Publish a manifest that revokes the old ID. Clients persist revocations.
5. Remove the old key in a later release.
"""

KEYS = {
    "ot-v1-a": {
        "public_key": "sefSnLa2Xz2E1UZfVhszDkqImPwthkZKqYBNT/u8Tpc=",
        "roles": ["manifest", "leaderboards", "artifacts"],
    },
}
