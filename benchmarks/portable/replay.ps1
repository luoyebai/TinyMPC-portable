# Requires a Windows x64 Visual Studio C++ installation with Clang and CMake.
# Build only in a unique temp directory. Do not overwrite the recorded results.
param(
    [switch]$Scalar,
    [switch]$Fused=$true,
    [switch]$Memory=$true,
    [int]$Repetitions=15,
    [int]$RandomModels=2000
)
$ErrorActionPreference='Stop'
if ($Repetitions -lt 1 -or $RandomModels -lt 1) {throw 'Repetitions and RandomModels must be positive'}
$src=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$vswhere=Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs=& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) {throw 'Visual Studio C++ x64 tools are required'}
$out=Join-Path ([IO.Path]::GetTempPath()) ('tinympc-replay-'+[guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Path $out | Out-Null
Write-Host "Build and results directory: $out"
$env:TINY_ROOT=$src
$env:TINY_OUT=$out
$env:TINY_VS=$vs
$env:TINY_SCALAR=if($Scalar){'ON'}else{'OFF'}
$env:TINY_MEMORY=if($Memory){'ON'}else{'OFF'}
$env:TINY_PROBE=if($Memory){'portable_memory'}else{''}
$env:TINY_FUSED=if($Fused){'ON'}else{'OFF'}
@"
@echo off
setlocal
call "%TINY_VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "PATH=%TINY_VS%\VC\Tools\Llvm\x64\bin;%TINY_VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%TINY_VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
cmake -S "%TINY_ROOT%" -B "%TINY_OUT%" -G Ninja -DCMAKE_CXX_COMPILER=clang-cl -DCMAKE_BUILD_TYPE=Release -DTINYMPC_BUILD_PORTABLE_BENCH=ON -DTINYMPC_SCALAR_CHECK=%TINY_SCALAR% -DTINYMPC_FUSED_SWEEP=%TINY_FUSED% -DTINYMPC_MEMORY_PROBE=%TINY_MEMORY% || exit /b 1
cmake --build "%TINY_OUT%" -j 4 --target portable_bench portable_checks test_adaptive_rho test_codegen %TINY_PROBE% || exit /b 1
ctest --test-dir "%TINY_OUT%" --output-on-failure || exit /b 1
"@ | Set-Content -Encoding ascii -LiteralPath (Join-Path $out 'build.cmd')
& (Join-Path $out 'build.cmd')
if ($LASTEXITCODE) {throw 'Build or tests failed'}
$checks=Join-Path $out 'benchmarks\portable\portable_checks.exe'
& $checks $RandomModels | Set-Content -LiteralPath (Join-Path $out 'checks.txt') -Encoding ascii
if ($LASTEXITCODE) {throw 'Differential checks failed'}
if ($Memory) {
    $probe=Join-Path $out 'benchmarks\portable\portable_memory.exe'
    & $probe | Set-Content -LiteralPath (Join-Path $out 'memory.csv') -Encoding ascii
    if ($LASTEXITCODE) {throw 'Heap probe failed'}
}
$exe=Join-Path $out 'benchmarks\portable\portable_bench.exe'
foreach ($i in 1..3) {
    Write-Host "Measuring sequence $i of 3"
    & $exe $Repetitions ref | Set-Content -LiteralPath (Join-Path $out "clang$i.csv") -Encoding ascii
    if ($LASTEXITCODE) {throw 'Benchmark failed'}
}
if (Get-Command python -ErrorAction SilentlyContinue) {
    python (Join-Path $PSScriptRoot 'report.py') $out
    if ($LASTEXITCODE) {throw 'Summary validation failed'}
}
Write-Host "Results: $out"
