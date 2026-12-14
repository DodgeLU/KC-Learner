# Create a public-only isolated copy of the KC-Learner source tree.
#
# The copy contains only public software: source, configs, tests, docs.
# It excludes generated/, runs/, project_c/, .git, and caches. No real
# dataset, no checkpoint, no learner identifier list.
#
# Usage:
#   powershell -File tools/make_public_copy.ps1 -Destination <path>

param(
    [Parameter(Mandatory = $true)]
    [string]$Destination
)

$ErrorActionPreference = "Stop"
$Source = Join-Path $PSScriptRoot ".."
$Source = (Resolve-Path $Source).Path

if (Test-Path $Destination) {
    # Remove the contents rather than the directory itself. The directory
    # may still be the shell's working directory.
    Get-ChildItem -Force -Path $Destination | ForEach-Object {
        Remove-Item -Recurse -Force -LiteralPath $_.FullName
    }
}
New-Item -ItemType Directory -Force -Path $Destination | Out-Null

$excludeDirs = @(
    ".git",
    ".github",
    "__pycache__",
    "generated",
    "runs",
    "project_c",
    ".pytest_cache",
    "build",
    "dist",
    "*.egg-info",
    "synthetic_demo",
    "synthetic_demo_*"
)
$excludeFiles = @("*.pyc", "*.pyo")

$robocopyArgs = @(
    $Source, $Destination, "/E", "/NFL", "/NDL", "/NJH", "/NJS", "/NP"
)
foreach ($dir in $excludeDirs) { $robocopyArgs += "/XD"; $robocopyArgs += $dir }
foreach ($file in $excludeFiles) { $robocopyArgs += "/XF"; $robocopyArgs += $file }

# robocopy exit codes 0-7 are success.
& robocopy @robocopyArgs | Out-Null
if ($LASTEXITCODE -gt 7) {
    throw "robocopy failed with exit code $LASTEXITCODE"
}

# Sanity check: no forbidden directory survived the copy.
foreach ($forbidden in @("generated", "runs", "project_c", ".git", "synthetic_demo")) {
    if (Test-Path (Join-Path $Destination $forbidden)) {
        throw "public copy contains forbidden directory: $forbidden"
    }
}

Write-Output "PUBLIC_COPY_CREATED: $Destination"
