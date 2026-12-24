param(
    [int]$Port = 8000,
    [string]$BindHost = '127.0.0.1',
    [string]$Python = 'D:\anaconda3.5\envs\stgcn\python.exe',
    [switch]$OpenBrowser
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Root

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python interpreter not found: $Python"
}

$env:PYTHONUNBUFFERED = '1'
$env:PYTHONUTF8 = '1'
$Url = 'http://{0}:{1}/' -f $BindHost, $Port

Write-Host 'Miner demo starting...'
Write-Host ("  UI:    {0}" -f $Url)
Write-Host ("  API:   {0}docs" -f $Url)
Write-Host '  Press Ctrl+C in this terminal to stop the service.'
Write-Host ''

if ($OpenBrowser) {
    $openJob = Start-Job -ArgumentList $Url -ScriptBlock {
        param($HealthUrl)
        for ($i = 0; $i -lt 180; $i++) {
            try {
                $response = Invoke-WebRequest -Uri ($HealthUrl + 'api/v1/health') -UseBasicParsing -TimeoutSec 2
                if ($response.StatusCode -eq 200) {
                    Start-Process $HealthUrl
                    break
                }
            }
            catch {
                Start-Sleep -Milliseconds 500
            }
        }
    }
}

& $Python -m uvicorn miner_demo.api:app --host $BindHost --port $Port --log-level info
$code = $LASTEXITCODE
if ($code -ne 0) {
    Write-Host ("Server exited with code {0}." -f $code)
}
exit $code
