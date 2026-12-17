# =============================================================================
# reproduce_paper.ps1 - trains all models and computes the tables of the paper.
#
# Usage:
#   .\reproduce_paper.ps1 -Python "C:\path\to\python.exe"
#
# For seeds 42 to 46, with and without the GCN, the script runs:
#   1. the centralized baseline (about 1 min per run)
#   2. SolidFL with 6 pods, 6 sidecars, and the aggregator (about 9 min per run)
#   3. make_paper_tables.py, which computes the tables (mean +/- SD,
#      differences, and paired t-tests)
#
# Output is written to results\paper\, which is not tracked by Git:
#   results\paper\<gcn|nogcn>_<centralized|solidfl>_seed<N>\   one run
#   results\paper\tables\                                      the tables
#   results\paper\progress.log                                 log of the steps
#
# Runs that are already finished are skipped, so the script can be started
# again after an interruption. Use -Force to repeat all runs.
#
# Options:
#   -Seeds 42,43             run only these seeds
#   -Setups gcn              run only with the GCN (nogcn: only without it)
#   -Models centralized      run only the centralized baseline (or solidfl)
#   -TablesOnly              only compute the tables from finished runs
#   -OutDir <folder>         write the output to another folder
#   -MaxMinutes <n>          stop a SolidFL run that takes longer (default 90)
#
# Requirements: Docker Desktop running, the first-time setup in README.md
# (data and identities), and Python with the packages in requirements.txt.
# =============================================================================
param(
    [string]$Python = "python",
    [int[]]$Seeds = @(42, 43, 44, 45, 46),
    [ValidateSet("gcn", "nogcn")][string[]]$Setups = @("gcn", "nogcn"),
    [ValidateSet("centralized", "solidfl")][string[]]$Models = @("centralized", "solidfl"),
    [string]$OutDir = "",
    [int]$MaxMinutes = 90,
    [switch]$TablesOnly,
    [switch]$Force
)

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
if (-not $OutDir) { $OutDir = Join-Path $PSScriptRoot "results\paper" }
New-Item -ItemType Directory -Force $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path
$progress = Join-Path $OutDir "progress.log"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

function Say([string]$Text) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Text
    Write-Host $line
    Add-Content -Path $progress -Value $line
}
function Fail([string]$Text) {
    Say "FAILED: $Text"
    docker compose down *> $null
    [W.P]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
    exit 1
}

# Prevent Windows from sleeping while the script runs (reset at the end)
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null

$commit = (git rev-parse --short HEAD).Trim()
if (git status --porcelain --untracked-files=no) { $commit += " (with uncommitted changes)" }
Say "START  commit $commit  seeds $($Seeds -join ',')  setups $($Setups -join ',')  models $($Models -join ',')"

function RunDir([string]$Setup, [string]$Model, [int]$Seed) { Join-Path $OutDir ("{0}_{1}_seed{2}" -f $Setup, $Model, $Seed) }

function Done([string]$Dir, [string]$Csv) {
    if ($Force) { return $false }
    return (Test-Path (Join-Path $Dir "RUN_INFO.txt")) -and (Test-Path (Join-Path $Dir $Csv))
}

function New-RunDir([string]$Dir) {
    if (Test-Path $Dir) { Remove-Item -Recurse -Force $Dir }
    New-Item -ItemType Directory -Force $Dir | Out-Null
}

# ---- centralized baseline ---------------------------------------------------
function Run-Centralized {
    $code = Join-Path $PSScriptRoot "centralized"
    Say "centralized: building features and graph"
    Push-Location $code
    foreach ($step in "feature_builder.py", "graph_builder.py") {
        & $Python $step *> (Join-Path $OutDir ("centralized_" + $step + ".log"))
        if ($LASTEXITCODE -ne 0) { Pop-Location; Fail "centralized $step (see its log in $OutDir)" }
    }
    foreach ($setup in $Setups) {
        foreach ($seed in $Seeds) {
            $dir = RunDir $setup "centralized" $seed
            if (Done $dir "test_predictions_gru.csv") { Say "centralized $setup seed $seed : already done"; continue }
            New-RunDir $dir
            $env:SEED = "$seed"
            $env:USE_GRAPH = $(if ($setup -eq "gcn") { "1" } else { "0" })
            $t0 = Get-Date
            Remove-Item (Join-Path $code "outputs\test_predictions_gru.csv") -ErrorAction SilentlyContinue
            & $Python train.py *> (Join-Path $dir "train.log")
            if ($LASTEXITCODE -ne 0) { Pop-Location; Fail "centralized $setup seed $seed (see $dir\train.log)" }
            Copy-Item (Join-Path $code "outputs\test_predictions_gru.csv") $dir
            "commit $commit`nseed $seed`nsetup $setup`nminutes $([int]((Get-Date) - $t0).TotalMinutes)" | Set-Content (Join-Path $dir "RUN_INFO.txt")
            Say "centralized $setup seed $seed : done"
        }
    }
    Pop-Location
    Remove-Item Env:SEED, Env:USE_GRAPH -ErrorAction SilentlyContinue
}

# ---- SolidFL ----------------------------------------------------------------
function Run-SolidFL {
    $labs = 1..6
    foreach ($setup in $Setups) {
        foreach ($seed in $Seeds) {
            $dir = RunDir $setup "solidfl" $seed
            if (Done $dir "test_predictions_fl.csv") { Say "solidfl $setup seed $seed : already done"; continue }
            New-RunDir $dir
            $logs = Join-Path $dir "logs"
            New-Item -ItemType Directory -Force $logs | Out-Null
            $useGraph = $(if ($setup -eq "gcn") { "1" } else { "0" })
            $env:SEED = "$seed"
            $env:USE_GRAPH = $useGraph

            Say "solidfl $setup seed $seed : starting the stack"
            docker compose down *> $null
            $t0 = Get-Date
            & powershell -NoProfile -ExecutionPolicy Bypass -File .\start-fl.ps1 -NoFollow -NoBrowser *> (Join-Path $dir "start.log")
            if ($LASTEXITCODE -ne 0) { Fail "solidfl $setup seed $seed : start (see $dir\start.log)" }

            # Check that the seed and the GCN setting were passed to the containers
            $inSeed = ("" + (docker compose exec -T sidecar-lab1 printenv SEED)).Trim()
            $inGraph = ("" + (docker compose exec -T sidecar-lab1 printenv USE_GRAPH)).Trim()
            if ($inSeed -ne "$seed" -or $inGraph -ne $useGraph) { Fail "solidfl $setup seed $seed : containers have SEED=$inSeed USE_GRAPH=$inGraph" }

            # Wait until all 6 laboratories report CONVERGENCE COMPLETE
            $finished = @{}; $lastLen = -1; $lastChange = Get-Date
            while ($finished.Count -lt 6) {
                Start-Sleep -Seconds 30
                foreach ($n in $labs) {
                    if (-not $finished[$n]) {
                        if (docker compose logs --no-color ("sidecar-lab{0}" -f $n) 2>$null | Select-String "CONVERGENCE COMPLETE" -Quiet) {
                            $finished[$n] = $true
                            Say "solidfl $setup seed $seed : lab $n converged ($($finished.Count)/6)"
                        }
                    }
                }
                $len = (docker compose logs --no-color fl-server 2>$null | Measure-Object -Line).Lines
                if ($len -ne $lastLen) { $lastLen = $len; $lastChange = Get-Date }
                elseif (((Get-Date) - $lastChange).TotalMinutes -gt 15) { Fail "solidfl $setup seed $seed : no server activity for 15 min" }
                if (((Get-Date) - $t0).TotalMinutes -gt $MaxMinutes) { Fail "solidfl $setup seed $seed : longer than $MaxMinutes min" }
            }
            $mins = [int]((Get-Date) - $t0).TotalMinutes

            docker compose logs --no-color fl-server *> (Join-Path $logs "fl-server.log")
            foreach ($n in $labs) { docker compose logs --no-color ("sidecar-lab{0}" -f $n) *> (Join-Path $logs ("sidecar-lab{0}.log" -f $n)) }
            $server = Get-Content (Join-Path $logs "fl-server.log")
            $missing = $labs | Where-Object { -not ($server | Select-String ("Lab {0}: pulled" -f $_) -Quiet) }
            if ($missing) { Fail "solidfl $setup seed $seed : no submissions from labs $($missing -join ',')" }

            Say "solidfl $setup seed $seed : evaluating"
            $pred = ".\results\test_predictions_fl.csv"
            Remove-Item $pred -ErrorAction SilentlyContinue
            docker compose --profile tools run --rm --build fl-evaluator *> (Join-Path $dir "evaluate.log")
            if (($LASTEXITCODE -ne 0) -or -not (Test-Path $pred)) { Fail "solidfl $setup seed $seed : evaluator (see $dir\evaluate.log)" }
            Copy-Item $pred $dir
            "commit $commit`nseed $seed`nsetup $setup`nminutes $mins" | Set-Content (Join-Path $dir "RUN_INFO.txt")
            $r2 = Select-String -Path (Join-Path $dir "evaluate.log") -Pattern "OVERALL TEST.*" | Select-Object -Last 1
            Say "solidfl $setup seed $seed : done in $mins min. $($r2.Matches.Value)"
        }
    }
    docker compose down *> $null
    Remove-Item Env:SEED, Env:USE_GRAPH -ErrorAction SilentlyContinue
}

if (-not $TablesOnly) {
    if ($Models -contains "centralized") { Run-Centralized }
    if ($Models -contains "solidfl") { Run-SolidFL }
}

# ---- tables -----------------------------------------------------------------
Say "making the tables"
& $Python make_paper_tables.py --runs $OutDir --seeds ($Seeds -join ",") *> (Join-Path $OutDir "make_paper_tables.log")
if ($LASTEXITCODE -ne 0) { Fail "tables (see $OutDir\make_paper_tables.log)" }

[W.P]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
Say "ALL FINISHED. Tables: $OutDir\tables"
