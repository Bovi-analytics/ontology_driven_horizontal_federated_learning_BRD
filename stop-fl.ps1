# =============================================================================
# stop-fl.ps1  -  stop the DECIDE FL demo (keeps data + identities).
# Run:  .\stop-fl.ps1            (stop, keep trained state)
#       .\stop-fl.ps1 -Wipe      (stop AND wipe model state for a clean rebuild)
# =============================================================================
param([switch]$Wipe)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Banner([string]$Text, [string]$Color = "Cyan") {
    $w = 70; $bar = ("=" * $w); $inner = $w - 2
    if ($Text.Length -gt $inner) { $Text = $Text.Substring(0, $inner) }
    $padL = [int](($inner - $Text.Length) / 2); $padR = $inner - $Text.Length - $padL
    Write-Host ""; Write-Host $bar -ForegroundColor $Color
    Write-Host ("|" + (" " * $padL) + $Text + (" " * $padR) + "|") -ForegroundColor $Color
    Write-Host $bar -ForegroundColor $Color; Write-Host ""
}

if ($Wipe) {
    Banner "STOPPING FL DEMO  +  WIPING MODEL STATE" "Yellow"
    docker compose down -v | Out-Null
    Banner "STOPPED  -  STATE WIPED (next start is fully fresh)" "Green"
} else {
    Banner "STOPPING FL DEMO  (keeping data)" "Yellow"
    docker compose stop | Out-Null
    Banner "STOPPED  -  data kept. Restart with .\start-fl.ps1" "Green"
}
