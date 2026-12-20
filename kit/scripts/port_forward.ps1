# port_forward.ps1 - Windows: forward a pod port to this PC and open the browser. Keeps the forward alive.
#   powershell -ExecutionPolicy Bypass -File port_forward.ps1 -Workspace <name> [-Port 8010] [-Project <p>]
#   primary = 8010, fallback = 6901 (+1 per extra annotator)
param([Parameter(Mandatory=$true)][string]$Workspace, [int]$Port = 8010, [string]$Project = "")
$ErrorActionPreference = "Continue"
$args2 = @("workspace", "port-forward", $Workspace, "--port", "$($Port):$($Port)")
if ($Project) { $args2 += @("-p", $Project) }
$opened = $false
while ($true) {
  Write-Host "runai $($args2 -join ' ')"
  $p = Start-Process -FilePath runai -ArgumentList $args2 -NoNewWindow -PassThru
  Start-Sleep -Seconds 3
  if (-not $opened) { Start-Process "http://127.0.0.1:$Port/"; $opened = $true }
  while (-not $p.HasExited) {
    try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 5 "http://127.0.0.1:$Port/" | Out-Null } catch { }  # keepalive
    Start-Sleep -Seconds 20
  }
  Write-Host "port-forward ended (exit $($p.ExitCode)); restarting in 3 s - Ctrl+C to quit"
  Start-Sleep -Seconds 3
}
