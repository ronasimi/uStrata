# build.ps1 - build the ministrata engines for Windows (RX 6400 / 6500M class, gfx1034), against ROCm from
# AMD's TheRock wheels: the .rocm-win venv install.ps1 makes (or ROCM_PATH).  Windows port of build.sh with
# the toolchain of terminal/tools/hip/build_windows.bat: ROCm's clang compiles host + device code (CMake
# refuses to mix cl.exe with Clang for HIP), MSVC's linker, CRT and Windows SDK come from vcvars64.
#
#   .\build.ps1                both engines
#   .\build.ps1 poly           strata-poly (Mellum 2.1, MiniCPM5)   -> terminal\build-tune\strata-poly.exe
#   .\build.ps1 q4lite         strata    (Qwen4 35B-A3B)            -> terminal\build-q4lite\strata.exe
#
# 10-30 min the first time.  Env: ROCM_PATH (else the .rocm-win venv).  -Jobs defaults to half the cores.
param(
  [ValidateSet('all','poly','q4lite')][string]$What = 'all',
  [string]$Arch = 'gfx1034',
  [int]$Jobs = 0
)
# Continue, not Stop: ninja/cmake write progress and warnings to stderr; with Stop (and any output
# capture by the caller) PS 5.1 turns the first such line into a terminating error - the build would
# die on ninja's first line.  Failures are caught by the $LASTEXITCODE checks and Die (exit 1) below.
$ErrorActionPreference = 'Continue'
function Die([string]$s) { Write-Host "xx $s" -ForegroundColor Red; exit 1 }
$Root = $PSScriptRoot
if ($Jobs -le 0) {
  $cores = (Get-CimInstance Win32_ComputerSystem).NumberOfLogicalProcessors
  $Jobs = [math]::Max(1, [math]::Floor($cores / 2))
}

# ---- ROCm (TheRock venv or ROCM_PATH)
$Rocm = $env:ROCM_PATH
if (-not $Rocm) {
  $RocmPy = Join-Path $Root '.rocm-win\Scripts\python.exe'
  if (-not (Test-Path $RocmPy)) { Die "build.ps1: no .rocm-win venv at $Root (run install.ps1 first), and ROCM_PATH is unset" }
  $Rocm = (& $RocmPy -m rocm_sdk path --root).Trim()
}
if (-not $Rocm -or -not (Test-Path $Rocm)) { Die "build.ps1: ROCm path '$Rocm' does not exist" }
$RocmF = $Rocm -replace '\\', '/'
if (-not (Test-Path ($RocmF + '/lib/llvm/bin/clang++.exe'))) { Die "build.ps1: ROCm has no compiler at $RocmF/lib/llvm/bin/clang++.exe" }
$Bitcode = "$RocmF/lib/llvm/amdgcn/bitcode"
if (-not (Test-Path ($Bitcode -replace '/', '\'))) { Write-Warning "build.ps1: no device bitcode at $Bitcode (continuing; HIP may fail)" }

# ---- MSVC: the linker, the C runtime and the Windows SDK (ROCm's clang uses them)
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { Die "build.ps1: vswhere missing - install VS 2022 Build Tools with the C++ workload (install.ps1 does)" }
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { Die "build.ps1: no VC++ toolset found - install the C++ workload (install.ps1 does)" }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
cmd /c "call `"$vcvars`" >nul 2>&1 && set" | ForEach-Object {
  if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2]) }
}
$env:HIP_PLATFORM = 'amd'
$env:HIP_PATH = $Rocm
$env:ROCM_PATH = $Rocm
$env:PATH = "$Rocm\bin;$Rocm\lib\llvm\bin;$env:PATH"

# ---- cmake + ninja (the terminal venv's pip copies first, as build.sh does with its venv)
$TS = Join-Path $Root 'terminal\.venv\Scripts'
$CMake = if (Test-Path "$TS\cmake.exe") { "$TS\cmake.exe" } else { (Get-Command cmake -ErrorAction SilentlyContinue).Source }
$Ninja = if (Test-Path "$TS\ninja.exe") { "$TS\ninja.exe" } else { (Get-Command ninja -ErrorAction SilentlyContinue).Source }
if (-not $CMake -or -not $Ninja) { Die "build.ps1: need cmake + ninja (install.ps1 puts them in terminal\.venv)" }

Write-Host "ROCm $Rocm | arch $Arch | jobs $Jobs"

function Build-Engine([string]$Dir, [string]$Target, [string[]]$Extra) {
  $cfgArgs = @(
    '-S', (Join-Path $Root 'engine'), '-B', $Dir, '-G', 'Ninja',
    # The venv's Scripts dir is not on PATH; without this cmake cannot find ninja.exe (-G Ninja
    # searches PATH for it) and configure dies with "CMAKE_MAKE_PROGRAM is not set".
    # Interpolated form on purpose: '-D...' + $Ninja inside an array literal does NOT concatenate
    # (the comma binds first) and cmake then sees the path as a stray positional argument.
    "-DCMAKE_MAKE_PROGRAM=$Ninja",
    '-DCMAKE_BUILD_TYPE=Release',
    "-DCMAKE_C_COMPILER=$RocmF/lib/llvm/bin/clang.exe",
    "-DCMAKE_CXX_COMPILER=$RocmF/lib/llvm/bin/clang++.exe",
    "-DCMAKE_HIP_COMPILER=$RocmF/lib/llvm/bin/clang++.exe",
    "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$RocmF",
    "-DCMAKE_HIP_ARCHITECTURES=$Arch",
    "-DCMAKE_HIP_FLAGS=--rocm-path=$RocmF --rocm-device-lib-path=$Bitcode",
    "-DCMAKE_PREFIX_PATH=$RocmF",
    "-Dhip_DIR=$RocmF/lib/cmake/hip",
    '-DSTRATA_ENABLE_HIP=ON', '-DSTRATA_ENABLE_CUDA=OFF', '-DSTRATA_ENABLE_SYCL=OFF',
    '-DSTRATA_BUILD_TESTS=OFF', '-DSTRATA_BUILD_SPLIT=OFF', '-DSTRATA_BUILD_CONVERSATION_TESTS=OFF',
    '-DSTRATA_NATIVE_EXPERTS=ON', '-DSTRATA_OWN_CPU_QUANT=ON', '-DSTRATA_AMD_COMMUNITY_TUNING=ON',
    '-DSTRATA_PORTABLE=ON', '-DSTRATA_WERROR=OFF', '-DSTRATA_WINDOW_MAX_T=auto', '-DSTRATA_POLY_MMQ=OFF'
  ) + $Extra
  & $CMake @cfgArgs
  if ($LASTEXITCODE -ne 0) { Die "cmake configure failed for $Dir" }
  & $CMake --build $Dir --target $Target -j $Jobs
  if ($LASTEXITCODE -ne 0) { Die "build failed: $Target" }
}

# The ROCm clang keeps the MSVC runtime dynamic (STRATA_PORTABLE's static runtime is the MSVC compiler's):
# make the build folder self-contained with the CRT DLLs beside the exes, as the release zip does.
function Copy-Crt([string]$Dir) {
  if (Test-Path "$env:SystemRoot\System32\msvcp140.dll") { return }   # the redistributable is installed system-wide
  $exe = Get-ChildItem $Dir -Filter '*.exe' -File -ErrorAction SilentlyContinue | Select-Object -First 1
  if (-not $exe) { return }
  $objdump = Join-Path $Rocm 'lib\llvm\bin\llvm-objdump.exe'
  # no 2>$null here: PS 5.1 + ErrorActionPreference=Stop turns a redirected native stderr into a terminating error
  if ((Test-Path $objdump) -and ((& $objdump -p $exe.FullName | Select-String 'msvcp140|vcruntime140'))) {
    $crt = Get-ChildItem (Join-Path $vs 'VC\Redist\MSVC') -Directory -ErrorAction SilentlyContinue |
           ForEach-Object { Join-Path $_.FullName 'x64\Microsoft.VC143.CRT' } |
           Where-Object { Test-Path $_ } | Sort-Object -Descending | Select-Object -First 1
    if ($crt) {
      Copy-Item (Join-Path $crt '*.dll') $Dir -Force
      Write-Host "copied the CRT DLLs beside $($exe.Name) (no system-wide redistributable)"
    }
  }
}

if ($What -in @('all','poly')) {
  Write-Host '== strata-poly (Mellum 2.1, MiniCPM5)'
  $bd = Join-Path $Root 'terminal\build-tune'
  Build-Engine $bd 'strata-poly' @('-DSTRATA_BUILD_POLY=ON', '-DSTRATA_GEOMETRY=flash_next')
  Copy-Crt $bd
  Get-Item (Join-Path $bd 'strata-poly.exe') | Select-Object Name, Length
}
if ($What -in @('all','q4lite')) {
  Write-Host '== strata q4_lite (Qwen4 35B-A3B)'
  $bd = Join-Path $Root 'terminal\build-q4lite'
  Build-Engine $bd 'strata' @('-DSTRATA_BUILD_POLY=OFF', '-DSTRATA_GEOMETRY=q4_lite')
  Copy-Crt $bd
  Get-Item (Join-Path $bd 'strata.exe') | Select-Object Name, Length
}