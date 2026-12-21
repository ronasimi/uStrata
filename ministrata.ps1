# ministrata.ps1 - launch one of the ministrata-1034 models as an OpenAI-compatible server (RX 6400 / 6500M
# class, gfx1034 tuned).  The Windows port of the bash `ministrata` launcher; ministrata.cmd wraps this.
#
#   ministrata.ps1                     pick a model from a menu
#   ministrata.ps1 mellum-think        launch it directly (names: ministrata.ps1 --list)
#   ministrata.ps1 mellum-think -Port 8081   other port; -Host 127.0.0.1 to keep it local
#   ministrata.ps1 -n minicpm5         dry run: show the command
#
# Everything model-specific - context, KV format, kernel switches, rocBLAS table, drafter, VRAM reserve -
# comes from the model's run config, terminal\strata-<name>.json (install.ps1 rewrites those for this
# checkout).  Extra server options go after `--`:  ministrata.ps1 mellum-think -- --api-key secret
param()

# Continue, not Stop: the server writes its log to stderr continuously; with Stop (and any output
# capture) PS 5.1 would turn its first stderr line into a terminating error and kill the launcher.
$ErrorActionPreference = 'Continue'
$Root = $PSScriptRoot
$T = Join-Path $Root 'terminal'
$PY = Join-Path $T '.venv\Scripts\python.exe'

# name|config|one-line use - the same names and order as the bash launcher
$Models = @(
  'qwen4|strata-qwen4.json|Qwen4 35B-A3B, thinking, 32k, MTP drafter - best coder, ~40 tok/s',
  'qwen4-nothink|strata-qwen4-nothink.json|Qwen4 35B-A3B, no thinking, 32k, MTP drafter - fast edit loops',
  'qwen4-64k|strata-qwen4-64k.json|Qwen4 35B-A3B, thinking, 64k, no drafter - big contexts, ~24 tok/s',
  'mellum-instruct|strata-mellum-instruct.json|Mellum 2.1 Instruct, 64k - quick answers, ~53 tok/s',
  'mellum-think|strata-mellum-think.json|Mellum 2.1 Thinking, 64k - ~55-69 tok/s',
  'minicpm5|strata-minicpm5.json|MiniCPM5 15B-A2.5B, thinking, 64k - ~39 tok/s',
  'minicpm5-nothink|strata-minicpm5-nothink.json|MiniCPM5 15B-A2.5B, no thinking, 64k'
)

function Alias-Of([string]$n) {
  switch ($n) {
    'qwen'              { 'qwen4' }
    'q4'                { 'qwen4' }
    'qwen4-think'       { 'qwen4' }
    'qwen-nothink'      { 'qwen4-nothink' }
    'q4-nothink'        { 'qwen4-nothink' }
    'qwen4-instruct'    { 'qwen4-nothink' }
    'qwen-64k'          { 'qwen4-64k' }
    'mellum'            { 'mellum-think' }
    'mellum-thinking'   { 'mellum-think' }
    'instruct'          { 'mellum-instruct' }
    'mellum-inst'       { 'mellum-instruct' }
    'minicpm'           { 'minicpm5' }
    'mc5'               { 'minicpm5' }
    'minicpm5-think'    { 'minicpm5' }
    'minicpm-nothink'   { 'minicpm5-nothink' }
    default             { $n }
  }
}
function Show-List {
  $i = 1
  foreach ($m in $Models) {
    $p = $m -split '\|'
    Write-Host ("  {0,2}) {1,-17} {2}" -f $i, $p[0], $p[2])
    $i++
  }
}
function Usage {
  Write-Host @'
ministrata - launch one of the ministrata-1034 models as an OpenAI-compatible server (RX 6400 / gfx1034 tuned).

  ministrata.ps1                     pick a model from a menu
  ministrata.ps1 mellum-think        launch it directly (names: ministrata.ps1 --list)
  ministrata.ps1 mellum-think -Port 8081   other port; -Host 127.0.0.1 to keep it local
  ministrata.ps1 -n minicpm5         dry run: show the command

Everything model-specific lives in terminal\strata-<name>.json.  Extra server options go after `--`.
'@
}

$Port = 8080; $BindHost = '0.0.0.0'; $Dry = $false; $Name = ''; $Extra = @()
$i = 0
while ($i -lt $args.Count) {
  $a = $args[$i]
  if ($a -in @('-h', '--help')) { Usage; exit 0 }
  elseif ($a -in @('-l', '--list')) { Show-List; exit 0 }
  elseif ($a -in @('-p', '--port')) { $Port = $args[$i + 1]; $i++ }
  elseif ($a -eq '--host') { $BindHost = $args[$i + 1]; $i++ }
  elseif ($a -in @('-n', '--dry-run')) { $Dry = $true }
  elseif ($a -in @('-m', '--model')) { $Name = $args[$i + 1]; $i++ }
  elseif ($a -eq '--') {
    if ($i + 1 -lt $args.Count) { $Extra = @($args[($i + 1)..($args.Count - 1)]) }
    break
  }
  elseif ($a -like '-*') { Write-Host "ministrata: unknown option $a (see --help)" -ForegroundColor Red; exit 2 }
  else {
    if (-not $Name) { $Name = $a } else { Write-Host 'ministrata: one model at a time' -ForegroundColor Red; exit 2 }
  }
  $i++
}

if (-not $Name) {
  if ([Console]::IsInputRedirected) { Write-Host 'ministrata: no model given and no terminal to ask on (see --list)' -ForegroundColor Red; exit 2 }
  Write-Host 'Which model?'; Show-List
  $pick = Read-Host 'number or name [1]'
  if (-not $pick) { $pick = '1' }
  if ($pick -match '^\d+$') {
    $n = [int]$pick
    if ($n -lt 1 -or $n -gt $Models.Count) { Write-Host "ministrata: no model $pick" -ForegroundColor Red; exit 2 }
    $Name = ($Models[$n - 1] -split '\|')[0]
  } else { $Name = $pick }
}
$Name = Alias-Of $Name
$CFG = ''
foreach ($m in $Models) { $p = $m -split '\|'; if ($p[0] -eq $Name) { $CFG = $p[1] } }
if (-not $CFG) { Write-Host "ministrata: unknown model '$Name'" -ForegroundColor Red; Show-List; exit 2 }

# ---- checks before minutes of loading
if (-not (Test-Path $PY)) { Write-Host "ministrata: $PY is missing (run install.ps1)" -ForegroundColor Red; exit 1 }
$cfgPath = Join-Path $T $CFG
if (-not (Test-Path $cfgPath)) { Write-Host "ministrata: config $cfgPath is missing" -ForegroundColor Red; exit 1 }
$summary = & $PY (Join-Path $T 'tools\win_launcher_check.py') $cfgPath
$summary | ForEach-Object { Write-Host $_ }
if ($LASTEXITCODE -ne 0) { Write-Host 'ministrata: missing files above (run install.ps1, or check -ModelsDir)' -ForegroundColor Red; exit 1 }

# one GPU: a model still loading has not bound its port yet, so look for a running engine as well
$running = @(Get-CimInstance Win32_Process -Filter "Name='strata-poly.exe' OR Name='strata.exe' OR Name='python.exe'" -ErrorAction SilentlyContinue |
  Where-Object { $_.CommandLine -and $_.CommandLine -match 'strata(-poly)?\.exe.*--serve|server\.py.*--engine[ =]strata' })
if ($running.Count -gt 0) {
  Write-Host 'ministrata: a model is already running or loading on the GPU (one at a time on 4 GB):' -ForegroundColor Red
  $running | ForEach-Object { Write-Host ("  {0}  {1}" -f $_.ProcessId, $_.CommandLine.Substring(0, [Math]::Min(150, $_.CommandLine.Length))) }
  exit 1
}
function Test-PortOpen([int]$p) {
  $c = $null
  try {
    $c = New-Object System.Net.Sockets.TcpClient
    $iar = $c.BeginConnect('127.0.0.1', $p, $null, $null)
    if ($iar.AsyncWaitHandle.WaitOne(500)) { $c.EndConnect($iar); return $true }
    return $false
  } catch { return $false } finally { if ($c) { $c.Close() } }
}
if (Test-PortOpen $Port) {
  Write-Host "ministrata: port $Port is already in use (another model running?). Stop it, or use -Port." -ForegroundColor Red
  exit 1
}

Write-Host "ministrata: $Name on http://${BindHost}:$Port  (OpenAI API at /v1, Ctrl-C stops)"
$cmd = @($PY, 'serve/server.py', '--engine', 'strata', '--config', $CFG, '--port', $Port, '--host', $BindHost) + $Extra
if ($Dry) { Write-Host ("cd $T ; " + ($cmd -join ' ')); exit 0 }
Set-Location $T
& $cmd[0] @($cmd[1..($cmd.Count - 1)])
exit $LASTEXITCODE