# FL on Solid Pods — PowerShell Cheat Sheet
**Setup:** 6 labs, each = own CSS (Solid pod, ports 3001–3006) + FL agent (sidecar) · 1 FL aggregator (:7071)
**Always start here:**
```powershell
cd "C:\Users\saban\Saba Work\Fl_04-06-2026\ontology_driven_horizontal_federated_learning_BRD"
```

---

## 0. START / STOP the whole system

```powershell
# First time only (or after deleting data/): prepare data dirs + ACLs
bash setup_data.sh

# Start everything: aggregator + dashboard + 6 CSS + 6 agents (14 containers)
docker compose up -d --build fl-server fl-dashboard css1 css2 css3 css4 css5 css6 sidecar-lab1 sidecar-lab2 sidecar-lab3 sidecar-lab4 sidecar-lab5 sidecar-lab6

# Control panel UI:  http://localhost:8090

# Stop everything (keeps data)
docker compose down

# Stop everything AND wipe trained model state (fresh start)
docker compose down -v
```

---

## 1. HEALTH CHECK — is everything running?

```powershell
# All 13 containers with status and ports
docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"

# Each lab has its OWN Solid server on its own port (expect 200 six times)
foreach ($n in 1..6) { $code = curl.exe -s -o NUL -w "%{http_code}" "http://localhost:300$n/RDFoutputCattleSampleLab$n.ttl"; "Lab $n  http://localhost:300$n  ->  $code" }

# Aggregator status: submissions = rounds received, has_global = model exists
curl.exe -s "http://localhost:7071/api/fl_server?action=status"

# Which labs are participating in FL right now? (green = in, yellow = out)
.\fl-toggle.ps1 -Lab all -Action status
```

---

## 2. LIVE DEMO A — "data changes → agent retrains automatically"

```powershell
# Step A1. Show Lab 1's training history so far
docker logs ontology_driven_horizontal_federated_learning_brd-sidecar-lab1-1 2>&1 | Select-String "Training complete|Weights submitted"

# Step A2. Note the current submission count at the aggregator
curl.exe -s "http://localhost:7071/api/fl_server?action=status"

# Step A3. THE DEMO — upload (changed) data to Lab 1's pod via Solid Protocol
curl.exe -s -o NUL -w "PUT: %{http_code}`n" -X PUT http://localhost:3001/RDFoutputCattleSampleLab1.ttl -H "Content-Type: text/turtle" --data-binary "@data/lab1/RDFoutputCattleSampleLab1.ttl"

# Step A4. Watch the agent react LIVE (within ~60s: "Data change detected" →
#          "Training complete" → "Weights submitted")    [Ctrl+C stops watching]
docker logs -f --since 1m ontology_driven_horizontal_federated_learning_brd-sidecar-lab1-1

# Step A5. Submission count went up by 1 → new weights were aggregated (FedAvg)
curl.exe -s "http://localhost:7071/api/fl_server?action=status"
```

**Story to tell:** *"A lab uploads new diagnostic results to its own Solid pod. Its FL agent
notices by itself, retrains locally, and only model weights leave the lab. Raw data never moves."*

---

## 3. LIVE DEMO B — "pods are storage by default; FL is opt-in" (Ruben's rule)

**Use the web dashboard: http://localhost:8090** — 6 lab cards with Join/Leave buttons,
live aggregator stats, auto-refresh every 5 s.

### Guided script (~5 min, two windows: browser + PowerShell)

**Setup (once):**
1. **Browser**: open **http://localhost:8090** → 6 green cards, header says "6/6 labs participating"
2. **PowerShell window** — watch Lab 3's agent live (leave running; Ctrl+C to stop later):
```powershell
cd "C:\Users\saban\Saba Work\Fl_04-06-2026\ontology_driven_horizontal_federated_learning_BRD"
docker logs -f --since 1m ontology_driven_horizontal_federated_learning_brd-sidecar-lab3-1
```

**Part 1 — Leave the federation:**

3. **Browser**: click **"Leave federation"** on Lab 3 → dot turns grey, header shows **5/6**
4. **Logs window**, within max 60 s:
   `[Lab 3] FL DEACTIVATED — leaving federation (pod back to storage only)`

**Part 2 — Prove it ignores data while out (the key proof):**

5. **Second PowerShell window** — note the counter, then change the pod data:
```powershell
cd "C:\Users\saban\Saba Work\Fl_04-06-2026\ontology_driven_horizontal_federated_learning_BRD"
curl.exe -s "http://localhost:7071/api/fl_server?action=status"        # note 'submissions'
curl.exe -s -o NUL -w "PUT: %{http_code}`n" -X PUT http://localhost:3003/RDFoutputCattleSampleLab3.ttl -H "Content-Type: text/turtle" --data-binary "@data/lab3/RDFoutputCattleSampleLab3.ttl"
```
6. **Wait ~90 s.** Logs window stays SILENT — no "Data change detected", no training. Confirm
   the counter did NOT move:
```powershell
curl.exe -s "http://localhost:7071/api/fl_server?action=status"        # same number = PASS
```

**Part 3 — Rejoin and catch up:**

7. **Browser**: click **"Join federation"** on Lab 3 → dot green, **6/6**
8. **Logs window**, within 60 s:
   `[Lab 3] FL ACTIVATED — joining federation, training on current pod data`
   → `Training complete — Val R²: <value>, samples: 1,152` (~1–2 min; Lab 3 is the big dataset)
   → `Weights submitted successfully`
9. Counter went up by exactly **1** (also ticks live on the dashboard header):
```powershell
curl.exe -s "http://localhost:7071/api/fl_server?action=status"
```

**Pass criteria:** (4) DEACTIVATED appears · (6) data change ignored + counter frozen ·
(8) ACTIVATED + trains on missed data · (9) counter +1.

Tip: use **Lab 4** instead for a faster run (14 samples, trains in seconds).

**Story to tell:** *"Participation is sovereign and revocable. The opt-in lives INSIDE the pod
as a Solid resource — the pod owner flips one switch to join or leave. While out, even data
changes are ignored: the pod is just storage. The dashboard holds no state — the pods are
the single source of truth."*

### Same demo without the browser (script only)
```powershell
.\fl-toggle.ps1 -Lab 3 -Action off     # leave
.\fl-toggle.ps1 -Lab 3 -Action on      # rejoin
.\fl-toggle.ps1 -Lab all -Action status
```

---

## 4. TOGGLE COMMANDS (quick reference)

```powershell
.\fl-toggle.ps1 -Lab all -Action status   # show every lab's state
.\fl-toggle.ps1 -Lab 3   -Action off      # lab 3 leaves the federation
.\fl-toggle.ps1 -Lab 3   -Action on       # lab 3 rejoins
.\fl-toggle.ps1 -Lab all -Action on       # everyone in
.\fl-toggle.ps1 -Lab all -Action off      # everyone out (full stop, agents idle)
```
No deleting/restoring files — only the `fl:active true/false` flag inside the pod flips.
Agents notice within one poll cycle (~60s), no restarts needed.

---

## 5. LOGS & DEBUGGING

```powershell
# Follow one agent live (replace lab1 with lab2..lab6)
docker logs -f ontology_driven_horizontal_federated_learning_brd-sidecar-lab1-1

# Last training results from ALL agents at once
docker compose logs --since 30m sidecar-lab1 sidecar-lab2 sidecar-lab3 sidecar-lab4 sidecar-lab5 sidecar-lab6 2>&1 | Select-String "Training complete|ACTIVATED|DEACTIVATED"

# Errors anywhere?
docker compose logs --since 30m 2>&1 | Select-String "ERROR|Traceback|Pipeline error"

# One lab's CSS server logs (ACL problems show here as 401/“No ACL document”)
docker logs ontology_driven_horizontal_federated_learning_brd-css1-1

# Restart a single misbehaving agent
docker compose restart sidecar-lab1

# Look at a pod's content directly in the browser:
#   http://localhost:3001/RDFoutputCattleSampleLab1.ttl   (Lab 1 data)
#   http://localhost:3001/fl/config.ttl                   (Lab 1 FL opt-in flag)
```

---

## 6. AGGREGATOR (FL server) COMMANDS

```powershell
# Status: submissions, total samples, is there a global model?
curl.exe -s "http://localhost:7071/api/fl_server?action=status"

# Reset the global model (fresh FedAvg state — e.g. before a clean demo run)
curl.exe -s "http://localhost:7071/api/fl_server?action=reset"
```

---

## 🆘 COMMON PROBLEMS

| Symptom | Fix |
|---|---|
| `401 Unauthorized` from CSS | `bash setup_data.sh` (recreates the `.acl` files), then `docker compose restart css1` (etc.) |
| Agent logs "WebSocket unavailable — falling back to polling" | **Normal.** Polling works; event-driven mode is optional CSS config (later) |
| Agent doesn't react to data change | Wait full 60s (poll interval); check lab is ACTIVE: `.\fl-toggle.ps1 -Lab all -Action status` |
| `docker: command not found` / pipe error | Start Docker Desktop, wait for green whale |
| Sidecar exits immediately | `docker logs <sidecar>` — usually CSS wasn't healthy yet; `docker compose restart <sidecar>` |
| Everything weird | `docker compose down -v` → `bash setup_data.sh` → start again (section 0) |

---
*Architecture: per-pod-agent pattern (Arana et al., WWW'24, DOI 10.1145/3589335.3651950)
+ sidecar colocation + FL-activation opt-in. Contact: saba.noor@ugent.be*
