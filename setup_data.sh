#!/usr/bin/env bash
# setup_data.sh - Prepare per-lab ./data directories for six CSS containers
#
# Each lab gets its own CSS container on a dedicated port (3001-3006).
# CSS is started with -f /data -b http://localhost:300N/ so storage,
# healthcheck, and sidecar POD_URLs all share the same base URL with no
# identifier-space mismatch.
#
# Directory layout produced:
#   data/lab1/RDFoutputCattleSampleLab1.ttl
#   data/lab1/ontology/LiveStockHealthOntology.rdf
#   data/lab2/RDFoutputCattleSampleLab2.ttl
#   data/lab2/ontology/LiveStockHealthOntology.rdf
#   ...
#   data/lab6/RDFoutputCattleSampleLab6.ttl
#   data/lab6/ontology/LiveStockHealthOntology.rdf
#
# Run once before docker-compose up:
#   bash setup_data.sh
#
# Then start the stack:
#   docker-compose up --build css1 sidecar-lab1   # validate one lab first
#   docker-compose up --build                     # bring up all six labs

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$SCRIPT_DIR/data"

echo "Setting up per-lab CSS data directories at $DATA_DIR"
echo ""

# ---------------------------------------------------------------------------
# Helper - copies src to dst, prints OK or MISSING
# ---------------------------------------------------------------------------
copy_file() {
    local src="$1"
    local dst="$2"
    local label="$3"

    if [ -f "$src" ]; then
        mkdir -p "$(dirname "$dst")"
        cp "$src" "$dst"
        echo "  [OK] $label -> ${dst#"$SCRIPT_DIR"/}"
    else
        echo "  [MISSING] $label - source not found: ${src#"$SCRIPT_DIR"/}"
        echo "            Fetch it from the Solid Pod or copy it manually."
    fi
}

# ---------------------------------------------------------------------------
# Ontology file - copied into every lab's subdirectory so each CSS serves
# its own isolated copy. Sidecars reference http://localhost:300N/ontology/...
# ---------------------------------------------------------------------------
echo "Ontology (copied into each lab directory):"
for lab in 1 2 3 4 5 6; do
    copy_file \
        "$SCRIPT_DIR/ontology.rdf" \
        "$DATA_DIR/lab${lab}/ontology/LiveStockHealthOntology.rdf" \
        "ontology.rdf -> lab${lab}"
done

echo ""

# ---------------------------------------------------------------------------
# Lab TTL files - each file goes into its own lab directory under the path
# that matches the sidecar's POD_URL:
#   http://localhost:300N/RDFoutputCattleSampleLabN.ttl
#
# Local files (lab1.ttl, lab2.ttl ...) must be present in the repo root.
# Labs 3-6: fetch from the Solid Pod before running those sidecars.
# ---------------------------------------------------------------------------
echo "Lab TTL files:"
for lab in 1 2 3 4 5 6; do
    copy_file \
        "$SCRIPT_DIR/lab${lab}.ttl" \
        "$DATA_DIR/lab${lab}/RDFoutputCattleSampleLab${lab}.ttl" \
        "lab${lab}.ttl"
done

echo ""

# ---------------------------------------------------------------------------
# Root ACL per lab - REQUIRED.
# CSS v7 denies ALL requests when no ACL document exists for the root
# container ("No ACL document found ..." -> 401 Unauthorized), so each lab's
# data directory first gets a root .acl granting public read/write;
# setup_identities.py then replaces it with WebID-scoped ACLs
# (agent WebID = read raw data; FL server WebID = read weights only),
# following the architecture in doi.org/10.1145/3589335.3651950.
# ---------------------------------------------------------------------------
echo "Root ACLs (public bootstrap - only written if MISSING; setup_identities.py locks them down):"
for lab in 1 2 3 4 5 6; do
    mkdir -p "$DATA_DIR/lab${lab}"
    # Do NOT overwrite an existing ACL: setup_identities.py replaces this with a
    # scoped (FL-agent-only) ACL, and re-running setup_data must not undo that.
    if [ -f "$DATA_DIR/lab${lab}/.acl" ]; then
        echo "  [KEEP] data/lab${lab}/.acl already exists - preserving current ACL (not overwriting)"
        continue
    fi
    cat > "$DATA_DIR/lab${lab}/.acl" <<'EOF'
@prefix acl: <http://www.w3.org/ns/auth/acl#>.
@prefix foaf: <http://xmlns.com/foaf/0.1/>.

# Bootstrap root ACL. Grants everyone read+write so the pods start;
# setup_identities.py replaces it with WebID-scoped authorizations.
<#public>
    a acl:Authorization;
    acl:agentClass foaf:Agent;
    acl:accessTo <./>;
    acl:default <./>;
    acl:mode acl:Read, acl:Write, acl:Control.
EOF
    echo "  [OK] data/lab${lab}/.acl (public bootstrap - run setup_identities.py to lock down)"
done

echo ""

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo "Data directory contents:"
find "$DATA_DIR" -type f 2>/dev/null | sort | sed "s|$SCRIPT_DIR/||" || true

echo ""
echo "Each CSS container mounts its own data/labN/ directory:"
for lab in 1 2 3 4 5 6; do
    echo "  css${lab}  -> http://localhost:300${lab}/"
done
echo ""
echo "Next step: docker-compose up --build css1 sidecar-lab1"
