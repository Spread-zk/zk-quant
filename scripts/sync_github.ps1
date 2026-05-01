param(
    [Parameter(Mandatory = $false)]
    [string]$Message = "sync zkquant_v2 updates"
)

$ErrorActionPreference = "Stop"

Set-Location (Split-Path -Parent $PSScriptRoot)

python -m compileall zkquant_v2 tests
pytest -q tests

git status --short
git add .gitignore README.md requirements.txt requirements-optional.txt pytest.ini zkquant_v2 tests scripts/sync_github.ps1
git diff --cached --check

if (-not (git diff --cached --quiet)) {
    git commit -m $Message
}

git push -u origin main
