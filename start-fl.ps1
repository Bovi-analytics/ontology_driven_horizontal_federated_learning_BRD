# =============================================================================
# start-fl.ps1  -  ONE-CLICK fresh-start launcher for the DECIDE FL demo.
#
# Runs the whole sequence automatically, with big colored pop-out banners:
#   1. start the stack            2. wait until pods + server are healthy
#   3. activate all 6 labs        4. reset the global model (fresh start)
#   5. restart the 6 sidecars     6. verify FL is actually training
#   7. open the dashboard
#
# Just run:   .\start-fl.ps1
# Stop later: .\stop-fl.ps1
# =============================================================================

param([switch]$NoFollow, [switch]$NoBrowser)   # -NoFollow skips the live log stream at the end; -NoBrowser does not open the dashboard

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# ---- visual helpers (colors + big boxes only; no symbols) -------------------
function Banner([string]$Text, [string]$Color = "Cyan") {
    $w = 70
    $bar = ("=" * $w)
    $inner = $w - 2
    if ($Text.Length -gt $inner) { $Text = $Text.Substring(0, $inner) }
    $padL = [int](($inner - $Text.Length) / 2)
    $padR = $inner - $Text.Length - $padL
    $mid = "|" + (" " * $padL) + $Text + (" " * $padR) + "|"
    Write-Host ""
    Write-Host $bar -ForegroundColor $Color
    Write-Host $mid -ForegroundColor $Color
    Write-Host $bar -ForegroundColor $Color
    Write-Host ""
}
function Step([int]$n, [string]$Text) {
    Write-Host ("  [STEP {0}/8]  {1}" -f $n, $Text) -ForegroundColor White
}
function Info([string]$Text) { Write-Host ("     " + $Text) -ForegroundColor DarkGray }
function Die([string]$Text)  { Banner $Text "Red"; exit 1 }

# ---- wait until a URL answers (treat 200/401/403 as 'up') -------------------
function Wait-Url([string]$Url, [int]$TimeoutSec = 150) {
    $ok = @(200, 401, 403)
    $sw = [Diagnostics.Stopwatch]::StartNew()
    while ($sw.Elapsed.TotalSeconds -lt $TimeoutSec) {
        try {
            $r = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 8
            if ($ok -contains [int]$r.StatusCode) { return $true }
        } catch {
            $c = $_.Exception.Response.StatusCode.value__
            if ($c -and ($ok -contains [int]$c)) { return $true }
        }
        Start-Sleep -Seconds 3
    }
    return $false
}

$SERVICES = @("fl-server","fl-dashboard","css1","css2","css3","css4","css5","css6",
              "sidecar-lab1","sidecar-lab2","sidecar-lab3","sidecar-lab4","sidecar-lab5","sidecar-lab6")
$SIDE = @("sidecar-lab1","sidecar-lab2","sidecar-lab3","sidecar-lab4","sidecar-lab5","sidecar-lab6")

Banner "DECIDE  -  FEDERATED LEARNING  -  ONE-CLICK FRESH START" "Magenta"

# ---- pre-flight checks ------------------------------------------------------
docker info *> $null
if ($LASTEXITCODE -ne 0) { Die "DOCKER IS NOT RUNNING  -  start Docker Desktop, wait for the green whale, then re-run" }
if (-not (Test-Path ".\fl_identities.json")) {
    Die "FIRST-TIME SETUP MISSING  -  run setup_data.sh + python setup_identities.py first (see RUN_ON_NEW_PC.md)"
}

# ---- STEP 1: start the stack ------------------------------------------------
Step 1 "Starting the stack (aggregator + dashboard + 6 pods + 6 agents)..."
Info "Each lab = its own Solid pod (private data store) + its own FL agent sitting next to it -"
Info "like 6 physically separate labs. 1 central aggregator + 1 web dashboard tie them together."
docker compose up -d --build $SERVICES | Out-Null
if ($LASTEXITCODE -ne 0) { Die "FAILED TO START THE STACK  -  see docker output above" }
Banner "STACK STARTED" "Cyan"

# ---- STEP 2: wait until pods + server + dashboard are healthy ---------------
Step 2 "Waiting for the 6 pods, aggregator and dashboard to be ready..."
foreach ($n in 1..6) {
    if (Wait-Url ("http://localhost:300{0}/" -f $n)) { Info ("Lab {0} pod (port 300{0}) ready" -f $n) }
    else { Die ("LAB {0} POD DID NOT COME UP on port 300{0}" -f $n) }
}
if (-not (Wait-Url "http://localhost:7071/api/fl_server?action=status")) { Die "AGGREGATOR (port 7071) DID NOT COME UP" }
Info "Aggregator (port 7071) ready"
if (-not (Wait-Url "http://localhost:8090/")) { Die "DASHBOARD (port 8090) DID NOT COME UP" }
Info "Dashboard (port 8090) ready"
Banner "6 PODS + AGGREGATOR + DASHBOARD HEALTHY" "Green"

# ---- STEP 3: ensure data is LOCKED (only each lab's FL agent may read it) ---
# Re-locking regenerates credentials, so only do it if the data is actually
# open - this keeps the dashboard's authenticated agent sessions stable across
# every activate/deactivate.
Step 3 "Checking data access control (only the FL agent may read raw data)..."
function Get-RawCode([int]$n) {
    try {
        $r = Invoke-WebRequest -Uri ("http://localhost:300{0}/RDFoutputCattleSampleLab{0}.ttl" -f $n) -UseBasicParsing -TimeoutSec 8
        return [int]$r.StatusCode
    } catch {
        $c = $_.Exception.Response.StatusCode.value__
        if ($c) { return [int]$c } else { return 0 }
    }
}
$rawCode = Get-RawCode 1
if ($rawCode -eq 401 -or $rawCode -eq 403) {
    Info ("raw data already locked (anonymous -> HTTP {0})" -f $rawCode)
} else {
    Info ("raw data is OPEN (HTTP {0}) - locking it down now..." -f $rawCode)
    python setup_identities.py *> $null
    if ($LASTEXITCODE -ne 0) { Die "FAILED TO APPLY ACLs (setup_identities.py)" }
    # css enforces the new ACL; dashboard reloads the (possibly new) agent creds
    docker compose restart css1 css2 css3 css4 css5 css6 fl-dashboard | Out-Null
    foreach ($n in 1..6) { if (-not (Wait-Url ("http://localhost:300{0}/" -f $n))) { Die ("LAB {0} POD DID NOT COME BACK after ACL lock" -f $n) } }
    if (-not (Wait-Url "http://localhost:8090/")) { Die "DASHBOARD DID NOT COME BACK after ACL lock" }
    $rawCode = Get-RawCode 1
}
if ($rawCode -eq 401 -or $rawCode -eq 403) {
    Banner "DATA LOCKED  -  ONLY THE FL AGENT CAN READ" "Green"
} else {
    Banner ("WARNING: RAW DATA RETURNED HTTP {0}  (EXPECTED 401/403)" -f $rawCode) "Red"
}

# ---- STEP 4: activate all 6 labs (must be ON before sidecars start) ---------
Step 4 "Activating federated learning on all 6 labs..."
Info "Activating = writing each lab's opt-in flag into its own pod (authenticated as that lab's FL agent)."
Info "Only then does a pod take part; otherwise it stays plain storage."
foreach ($n in 1..6) {
    try { Invoke-RestMethod -Method Post -Uri ("http://localhost:8090/api/toggle/{0}/on" -f $n) -TimeoutSec 15 | Out-Null
          Info ("Lab {0} activated" -f $n) }
    catch { Die ("FAILED TO ACTIVATE LAB {0}" -f $n) }
}
Banner "ALL 6 LABS ACTIVE" "Green"

# ---- STEP 5: reset the global model (fresh start) ---------------------------
Step 5 "Resetting the global model for a clean run..."
try { Invoke-RestMethod -Uri "http://localhost:7071/api/fl_server?action=reset" -TimeoutSec 15 | Out-Null }
catch { Die "FAILED TO RESET THE AGGREGATOR" }
Banner "MODEL RESET  (FRESH START)" "Yellow"

# ---- STEP 6: restart the 6 sidecars (so they enter training) ---------------
Step 6 "Restarting the 6 FL agents so they pick up the active labs..."
Info "Each agent now reads ONLY its own pod's data (as the lab's FL agent) and trains a local model -"
Info "raw data never leaves the lab; only the trained weights will."
docker compose restart $SIDE | Out-Null
if ($LASTEXITCODE -ne 0) { Die "FAILED TO RESTART THE SIDECARS" }
Banner "6 SIDECARS STARTED" "Green"

# ---- STEP 7: verify FL is actually training --------------------------------
Step 7 "Waiting for the first weights to arrive (FL is starting)..."
Info "Per round, each lab trains its GCN-GRU locally for 10 epochs, then publishes ONLY its weights;"
Info "the aggregator blends them with FedAvg into a shared model. Waiting for the first round..."
$started = $false
$sw = [Diagnostics.Stopwatch]::StartNew()
while ($sw.Elapsed.TotalSeconds -lt 180) {
    Start-Sleep -Seconds 5
    try {
        $s = Invoke-RestMethod -Uri "http://localhost:7071/api/fl_server?action=status" -TimeoutSec 10
        if ($s.submissions -gt 0) {
            Info ("submissions = {0}   labs_reporting = {1}" -f $s.submissions, $s.labs_reporting)
            $started = $true; break
        } else { Info "waiting... (no submissions yet)" }
    } catch { Info "waiting... (aggregator busy)" }
}
if (-not $started) { Die "FL DID NOT START IN TIME  -  check: docker compose logs --since 2m sidecar-lab4" }
Banner "FL STARTED  -  TRAINING IS LIVE" "Green"

# ---- STEP 8: open the dashboard --------------------------------------------
Step 8 "Opening the control panel..."
if (-not $NoBrowser) { Start-Process "http://localhost:8090" }

$final = Invoke-RestMethod -Uri "http://localhost:7071/api/fl_server?action=status" -TimeoutSec 10
Banner "FL IS LIVE   ->   http://localhost:8090" "Green"
Write-Host ("   Algorithm     : {0}" -f $final.algorithm)        -ForegroundColor Gray
Write-Host ("   Submissions   : {0}" -f $final.submissions)      -ForegroundColor Gray
Write-Host ("   Labs reporting: {0} / 6" -f $final.labs_reporting) -ForegroundColor Gray
Write-Host ("   Best val R2   : {0}" -f $final.best_federated_val_r2) -ForegroundColor Gray
Write-Host ""
Write-Host "   Stop everything :  .\stop-fl.ps1" -ForegroundColor DarkGray
Write-Host ""

# ---- live training logs (great for the demo video; Ctrl+C to stop) ---------
if (-not $NoFollow) {
    Banner "LIVE TRAINING LOGS  -  press Ctrl+C to stop recording" "Cyan"
    Start-Sleep -Seconds 2
    docker compose logs -f --since 15s fl-server sidecar-lab1 sidecar-lab2 sidecar-lab3 sidecar-lab4 sidecar-lab5 sidecar-lab6
}
