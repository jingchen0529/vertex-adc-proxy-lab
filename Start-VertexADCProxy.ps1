#Requires -Version 5.1
[CmdletBinding()]
param(
    [ValidateSet('Global', 'Veo')]
    [string]$Profile = 'Global',
    [switch]$ShowKey
)

$ErrorActionPreference = 'Stop'
$project = 'oceanic-abacus-514523-c0'
$location = if ($Profile -eq 'Veo') { 'us-central1' } else { 'global' }
$port = if ($Profile -eq 'Veo') { 10102 } else { 10101 }
$chatModels = @(
    'google/gemini-4-carbon',
    'google/gemini-4-argon',
    'google/gemini-4-hydrogen',
    'google/gemini-3.8-flash',
    'google/gemini-3.5-flash',
    'google/gemini-3.5-flash-lite',
    'google/gemini-3.1-flash-lite'
)

if ($env:OS -ne 'Windows_NT' -or -not $env:LOCALAPPDATA) {
    throw 'Run this script in Windows using the same Windows user that configured Google ADC.'
}

$keyDirectory = Join-Path $env:LOCALAPPDATA 'VertexADCProxy'
$keyPath = Join-Path $keyDirectory "$project.key.xml"
if (-not (Test-Path -LiteralPath $keyPath -PathType Leaf)) {
    New-Item -ItemType Directory -Path $keyDirectory -Force | Out-Null
    $bytes = New-Object byte[] 32
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
    $key = 'sk-' + [Convert]::ToBase64String($bytes).TrimEnd('=').Replace('+', '-').Replace('/', '_')
    $credential = [pscredential]::new('vertex-adc-proxy', (ConvertTo-SecureString $key -AsPlainText -Force))
    $credential | Export-Clixml -LiteralPath $keyPath
}
$saved = Import-Clixml -LiteralPath $keyPath
if ($saved -isnot [pscredential]) { throw "Invalid proxy key file: $keyPath" }
$proxyKey = $saved.GetNetworkCredential().Password
if ($proxyKey -cnotmatch '^sk-[A-Za-z0-9_-]{43}$') { throw "Invalid proxy key format: $keyPath" }
if ($ShowKey) { Write-Output $proxyKey; return }

$repo = $PSScriptRoot
if (-not (Test-Path -LiteralPath (Join-Path $repo 'vertex_proxy/app.py') -PathType Leaf)) {
    throw 'Run this script from the vertex-adc-proxy-lab checkout.'
}
$python = Join-Path $repo '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Create the environment first: py -3.11 -m venv .venv; .\.venv\Scripts\python.exe -m pip install -e .'
}
$adc = if ($env:GOOGLE_APPLICATION_CREDENTIALS) {
    $env:GOOGLE_APPLICATION_CREDENTIALS
} else {
    Join-Path $env:APPDATA 'gcloud/application_default_credentials.json'
}
if (-not (Test-Path -LiteralPath $adc -PathType Leaf)) {
    throw 'Google ADC not found for this Windows user. Run: gcloud auth application-default login'
}

Remove-Item Env:HTTP_PROXY, Env:HTTPS_PROXY, Env:ALL_PROXY -ErrorAction SilentlyContinue
$env:GOOGLE_CLOUD_PROJECT = $project
$env:VERTEX_LOCATION = $location
$env:VERTEX_PROXY_API_KEY = $proxyKey
$env:VERTEX_PROXY_LOG_MODE = 'errors'
$env:VERTEX_ANTHROPIC_BACKEND = 'gemini'
if ($Profile -eq 'Veo') {
    Remove-Item Env:VERTEX_MODELS -ErrorAction SilentlyContinue
} else {
    $env:VERTEX_MODELS = $chatModels -join ','
    $env:VERTEX_ANTHROPIC_GEMINI_MODEL = 'google/gemini-4-carbon'
}

Write-Host "Profile: $Profile | Project: $project | Location: $location"
Write-Host "Base URL: http://127.0.0.1:$port/v1"
Write-Host 'Routes: /v1/models, /v1/images/generations, /v1/videos'
Write-Host 'Proxy API key is stored with Windows DPAPI. To print it, use -ShowKey.'
& $python -m uvicorn vertex_proxy.app:app --host 0.0.0.0 --port $port
if ($LASTEXITCODE -ne 0) { throw "Uvicorn failed with exit code $LASTEXITCODE." }
