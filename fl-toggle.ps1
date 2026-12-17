# fl-toggle.ps1 - activate/deactivate a lab's FL participation
#
# The opt-in signal is an RDF resource inside the pod (fl/config.ttl).
# Activating = PUT with fl:active true; deactivating = PUT with fl:active false.
# The sidecar notices within one poll cycle (60s) - no restarts, no deletes.
#
# Usage:
#   .\fl-toggle.ps1 -Lab 1   -Action off      # lab 1 leaves the federation
#   .\fl-toggle.ps1 -Lab 1   -Action on       # lab 1 rejoins
#   .\fl-toggle.ps1 -Lab all -Action status   # show every lab's state
#   .\fl-toggle.ps1 -Lab all -Action on       # everyone in

param(
    [Parameter(Mandatory = $true)][string]$Lab,                              # 1-6 or 'all'
    [Parameter(Mandatory = $true)][ValidateSet('on', 'off', 'status')][string]$Action
)

# The pods reject anonymous writes (WebID/ACL), so this script
# routes through the dashboard's API - the dashboard holds the lab agent
# identities and performs the authenticated PUT into the pod on our behalf.
$DASHBOARD = "http://localhost:8090"

function Set-FlState([int]$n, [string]$action) {
    if ($action -eq 'status') {
        try {
            $s = Invoke-RestMethod -Uri "$DASHBOARD/api/status" -TimeoutSec 10
            $state = $s.labs.$n
            if ($state -eq 'active') {
                Write-Host ("Lab {0}  ACTIVE     (in the federation)" -f $n) -ForegroundColor Green
            } elseif ($state -eq 'inactive') {
                Write-Host ("Lab {0}  INACTIVE   (pod is storage only)" -f $n) -ForegroundColor Yellow
            } else {
                Write-Host ("Lab {0}  UNREACHABLE" -f $n) -ForegroundColor Red
            }
        } catch {
            Write-Host ("Lab {0}  ERROR: dashboard not reachable at {1} ({2})" -f $n, $DASHBOARD, $_.Exception.Message) -ForegroundColor Red
        }
        return
    }

    try {
        $r = Invoke-RestMethod -Method Post -Uri "$DASHBOARD/api/toggle/$n/$action" -TimeoutSec 10
        if ($action -eq 'on') {
            Write-Host ("Lab {0}  -> ACTIVATED   (HTTP {1}; agent joins within ~60s)" -f $n, $r.http) -ForegroundColor Green
        } else {
            Write-Host ("Lab {0}  -> DEACTIVATED (HTTP {1}; agent leaves within ~60s)" -f $n, $r.http) -ForegroundColor Yellow
        }
    } catch {
        Write-Host ("Lab {0}  -> FAILED: {1}" -f $n, $_.Exception.Message) -ForegroundColor Red
    }
}

$labs = if ($Lab -eq 'all') { 1..6 } else { @([int]$Lab) }
foreach ($n in $labs) { Set-FlState $n $Action }
