"""
solid_auth.py - Solid-OIDC client-credentials authentication for CSS v7

Implements the machine-to-machine ("client credentials") flow that the
Community Solid Server provides for headless agents, so the FL sidecar and
the FL server can make requests AS a WebID instead of anonymously:

  1. The actor holds a credentials pair (id, secret) bound to its WebID,
     created once via the CSS account API (see setup_identities.py).
  2. It exchanges (id, secret) at the server's /.oidc/token endpoint for a
     short-lived access token. CSS requires the token request - and every
     subsequent resource request - to carry a DPoP proof: a tiny one-time
     JWT signed with a locally generated EC key, binding the token to this
     client and to the exact URL+method being called (RFC 9449).
  3. Resource requests then send:
       Authorization: DPoP <access_token>
       DPoP: <proof for this URL+method>
     CSS resolves the token to the WebID and the pod's ACL decides access.

Usage:
    session = SolidSession(idp_base, client_id, client_secret)
    resp = session.get("http://localhost:3001/RDFoutput...ttl")
    resp = session.put(url, data=..., headers={"Content-Type": "text/turtle"})

If no credentials are configured (AUTH_ENABLED off), callers should fall
back to plain requests - that keeps the system runnable without identities.
"""

import base64
import logging
import threading
import time
import uuid

import jwt  # pyjwt
import requests
from cryptography.hazmat.primitives.asymmetric import ec

log = logging.getLogger("solid_auth")

# ANSI colors for headline log lines (Docker/PowerShell terminals render
# these; set NO_COLOR=1 to disable).
import os as _os
if _os.environ.get("NO_COLOR"):
    CYN = RST = ""
else:
    CYN, RST = "\033[96m", "\033[0m"


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


class SolidSession:
    """A requests-like session that authenticates as a WebID against CSS."""

    def __init__(self, idp_base, client_id, client_secret):
        """
        idp_base:      base URL of the CSS that issued the credentials,
                       e.g. http://localhost:3001 (its /.oidc/token is used)
        client_id /
        client_secret: pair from the CSS account API (client-credentials)
        """
        self.idp_base = idp_base.rstrip("/")
        self.client_id = client_id
        self.client_secret = client_secret

        # One EC P-256 keypair per session lifetime; every DPoP proof is
        # signed with it so the access token stays bound to this process.
        self._key = ec.generate_private_key(ec.SECP256R1())
        pub = self._key.public_key().public_numbers()
        self._jwk = {
            "kty": "EC",
            "crv": "P-256",
            "x": _b64url(pub.x.to_bytes(32, "big")),
            "y": _b64url(pub.y.to_bytes(32, "big")),
        }

        self._token = None
        self._token_expiry = 0  # epoch seconds
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # DPoP + token plumbing
    # ------------------------------------------------------------------

    def _dpop_proof(self, url, method):
        """One-time DPoP proof JWT for this exact URL + HTTP method."""
        htu = url.split("?")[0].split("#")[0]  # spec: no query, no fragment
        payload = {
            "htu": htu,
            "htm": method.upper(),
            "jti": str(uuid.uuid4()),
            "iat": int(time.time()),
        }
        return jwt.encode(
            payload,
            self._key,
            algorithm="ES256",
            headers={"typ": "dpop+jwt", "jwk": self._jwk},
        )

    def _fetch_token(self):
        """Exchange (id, secret) for an access token at /.oidc/token."""
        token_url = f"{self.idp_base}/.oidc/token"
        basic = base64.b64encode(
            f"{self.client_id}:{self.client_secret}".encode()
        ).decode()
        resp = requests.post(
            token_url,
            headers={
                "Authorization": f"Basic {basic}",
                "DPoP": self._dpop_proof(token_url, "POST"),
                "Content-Type": "application/x-www-form-urlencoded",
            },
            data="grant_type=client_credentials&scope=webid",
            timeout=30,
        )
        resp.raise_for_status()
        body = resp.json()
        self._token = body["access_token"]
        # Refresh 60 s before actual expiry to avoid mid-request expiry.
        self._token_expiry = time.time() + int(body.get("expires_in", 600)) - 60
        log.info(f"{CYN}[AUTH] Access token obtained from {self.idp_base} "
                 f"(valid ~{int(body.get('expires_in', 600))}s){RST}")

    def _ensure_token(self):
        with self._lock:
            if self._token is None or time.time() >= self._token_expiry:
                self._fetch_token()
            return self._token

    # ------------------------------------------------------------------
    # requests-like interface
    # ------------------------------------------------------------------

    def request(self, method, url, **kwargs):
        token = self._ensure_token()
        headers = kwargs.pop("headers", {}) or {}
        headers["Authorization"] = f"DPoP {token}"
        headers["DPoP"] = self._dpop_proof(url, method)
        return requests.request(method, url, headers=headers, **kwargs)

    def get(self, url, **kwargs):
        return self.request("GET", url, **kwargs)

    def head(self, url, **kwargs):
        return self.request("HEAD", url, **kwargs)

    def put(self, url, **kwargs):
        return self.request("PUT", url, **kwargs)

    def post(self, url, **kwargs):
        return self.request("POST", url, **kwargs)

    def delete(self, url, **kwargs):
        return self.request("DELETE", url, **kwargs)
