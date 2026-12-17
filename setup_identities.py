"""
setup_identities.py - one-time WebID + ACL setup for the FL federation

Creates, via the CSS v7 account API:
  - one agent identity PER LAB, on that lab's own CSS:
      WebID  http://localhost:300N/fl-agent/profile/card#me
  - one FL-server identity PER LAB, also on that lab's CSS:
      WebID  http://localhost:300N/fl-server/profile/card#me
    Each lab issues the aggregator its own credential - like a per-lab
    data-sharing agreement. (The paper's single cross-server server WebID
    requires resolvable issuer hostnames; with localhost-based local
    deployment that is unreliable, so locally each CSS issues its own.
    In the cloud deployment with real DNS names, switch back to ONE
    server WebID trusted across all labs.)

For each identity it stores client-credentials (id/secret) in
fl_identities.json (gitignored - treat like a password file).

It then REPLACES the public test .acl files with scoped ones:
  data/labN/.acl     agent WebID -> Read/Write/Control (the lab itself)
                     FL server   -> NOTHING (cannot touch raw data)
                     anonymous   -> NOTHING
  data/labN/fl/.acl  agent WebID -> Read/Write/Control (publishes weights)
                     FL server   -> READ ONLY (pulls weights)
                     anonymous   -> NOTHING

Run AFTER the CSS containers are up:
    python setup_identities.py
Idempotent: re-running logs in instead of re-creating, and rewrites ACLs.
"""

import json
import sys
from pathlib import Path

import requests

REPO = Path(__file__).parent
IDENTITY_FILE = REPO / "fl_identities.json"

LABS = [1, 2, 3, 4, 5, 6]
PASSWORD = "decide-fl-demo-password"  # local demo only; rotate for cloud
# Passwords from earlier manual experiments, tried as login fallbacks so the
# script stays idempotent against pre-existing accounts.
LEGACY_PASSWORDS = ["test-agent-lab1-pw"]


def _controls(base, auth=None):
    headers = {"Accept": "application/json"}
    if auth:
        headers["Authorization"] = f"CSS-Account-Token {auth}"
    resp = requests.get(f"{base}/.account/", headers=headers, timeout=10)
    resp.raise_for_status()
    return resp.json()["controls"]


def ensure_account(base, email):
    """Log in if the account exists, otherwise create it. Returns auth token."""
    controls = _controls(base)
    # Try login first (idempotency) - current password, then any older ones.
    for pw in [PASSWORD] + LEGACY_PASSWORDS:
        resp = requests.post(
            controls["password"]["login"],
            json={"email": email, "password": pw},
            headers={"Accept": "application/json"},
            timeout=10,
        )
        if resp.status_code == 200:
            print(f"  [ok] account exists: {email}")
            return resp.json()["authorization"]

    # Create account, then attach the password login.
    resp = requests.post(
        controls["account"]["create"],
        headers={"Accept": "application/json"},
        timeout=10,
    )
    resp.raise_for_status()
    auth = resp.json()["authorization"]
    controls = _controls(base, auth)
    resp = requests.post(
        controls["password"]["create"],
        json={"email": email, "password": PASSWORD},
        headers={
            "Accept": "application/json",
            "Authorization": f"CSS-Account-Token {auth}",
        },
        timeout=10,
    )
    resp.raise_for_status()
    print(f"  [created] account: {email}")
    return auth


def ensure_pod(base, auth, name):
    """Create pod `name` (gives a WebID); tolerate 'already exists'."""
    controls = _controls(base, auth)
    resp = requests.post(
        controls["account"]["pod"],
        json={"name": name},
        headers={
            "Accept": "application/json",
            "Authorization": f"CSS-Account-Token {auth}",
        },
        timeout=10,
    )
    web_id = f"{base}/{name}/profile/card#me"
    if resp.status_code in (200, 201):
        print(f"  [created] pod + WebID: {web_id}")
    else:
        print(f"  [ok] pod exists: {web_id}")
    return web_id


def create_credentials(base, auth, name, web_id):
    """Create a fresh client-credentials pair bound to the WebID."""
    controls = _controls(base, auth)
    resp = requests.post(
        controls["account"]["clientCredentials"],
        json={"name": name, "webId": web_id},
        headers={
            "Accept": "application/json",
            "Authorization": f"CSS-Account-Token {auth}",
        },
        timeout=10,
    )
    resp.raise_for_status()
    body = resp.json()
    print(f"  [created] client credentials: {body['id'][:30]}...")
    return {"id": body["id"], "secret": body["secret"]}


ROOT_ACL = """@prefix acl: <http://www.w3.org/ns/auth/acl#>.

# Root ACL - raw lab data.
# Only the lab's own FL agent may read/write here. The FL server has NO
# access to raw data by design (the server is only ever
# granted the weights). Anonymous agents get nothing.
<#lab-agent>
    a acl:Authorization;
    acl:agent <{agent_webid}>;
    acl:accessTo <./>;
    acl:default <./>;
    acl:mode acl:Read, acl:Write, acl:Control.
"""

FL_ACL = """@prefix acl: <http://www.w3.org/ns/auth/acl#>.

# /fl/ ACL - FL exchange area (config, weights, status).
# The lab agent manages it; the FL SERVER may only READ here - this is the
# single door through which model weights leave the lab (paper steps 4-5).
<#lab-agent>
    a acl:Authorization;
    acl:agent <{agent_webid}>;
    acl:accessTo <./>;
    acl:default <./>;
    acl:mode acl:Read, acl:Write, acl:Control.

<#fl-server-read-only>
    a acl:Authorization;
    acl:agent <{server_webid}>;
    acl:accessTo <./>;
    acl:default <./>;
    acl:mode acl:Read.
"""


def write_acls(lab, agent_webid, server_webid):
    lab_dir = REPO / "data" / f"lab{lab}"
    (lab_dir / ".acl").write_text(
        ROOT_ACL.format(agent_webid=agent_webid), newline="\n"
    )
    fl_dir = lab_dir / "fl"
    fl_dir.mkdir(exist_ok=True)
    (fl_dir / ".acl").write_text(
        FL_ACL.format(agent_webid=agent_webid, server_webid=server_webid),
        newline="\n",
    )
    print(f"  [acl] data/lab{lab}/.acl + data/lab{lab}/fl/.acl written")


def main():
    identities = {"labs": {}, "server": {}}

    for lab in LABS:
        base = f"http://localhost:300{lab}"

        # --- the lab's own FL agent identity ---------------------------------
        print(f"Lab {lab} agent identity ({base}):")
        try:
            auth = ensure_account(base, f"agent-lab{lab}@decide.local")
        except Exception as e:
            print(f"  [FAIL] {base} unreachable or account error: {e}")
            sys.exit(1)
        agent_webid = ensure_pod(base, auth, "fl-agent")
        creds = create_credentials(base, auth, f"agent-lab{lab}-token", agent_webid)
        identities["labs"][str(lab)] = {"idp": base, "webId": agent_webid, **creds}

        # --- the FL server's identity AT this lab ----------------------------
        # Each lab's CSS issues the aggregator a credential of its own, so
        # token validation never needs to cross servers (see module docstring).
        print(f"Lab {lab} server identity ({base}):")
        auth = ensure_account(base, "fl-server@decide.local")
        server_webid = ensure_pod(base, auth, "fl-server")
        creds = create_credentials(base, auth, f"fl-server-lab{lab}-token", server_webid)
        identities["server"][str(lab)] = {"idp": base, "webId": server_webid, **creds}

        write_acls(lab, agent_webid, server_webid)

    IDENTITY_FILE.write_text(json.dumps(identities, indent=2), newline="\n")
    print(f"\nCredentials written to {IDENTITY_FILE.name} (gitignored - do not commit!)")
    print("Next: restart the stack so agents/server pick up their identities.")


if __name__ == "__main__":
    main()
