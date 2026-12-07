$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot  = Split-Path -Parent $ScriptDir
$BuildDir  = Join-Path $ScriptDir "build"
$OutDir    = Join-Path $RepoRoot "gemma4\bin"
$OutDll    = Join-Path $OutDir "gemma4_native.dll"

New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
New-Item -ItemType Directory -Force -Path $OutDir   | Out-Null

# Locate MSVC installation via vswhere.exe (supports VS 2022 / VS 2026 / BuildTools)
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$vsPath = $null
if (Test-Path $vswhere) {
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
}
if (-not $vsPath) {
    $candidates = @(
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools",
        "C:\Program Files\Microsoft Visual Studio\2022\BuildTools",
        "C:\Program Files\Microsoft Visual Studio\2022\Community",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional",
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise"
    )
    foreach ($c in $candidates) {
        if (Test-Path (Join-Path $c "VC\Auxiliary\Build\vcvars64.bat")) {
            $vsPath = $c
            break
        }
    }
}
if (-not $vsPath) {
    throw "No Visual Studio C++ x64 toolset found via vswhere or standard paths."
}

$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) {
    throw "vcvars64.bat not found at $vcvars"
}

Write-Host "[gemma4-native] Using MSVC at: $vsPath"

# Build a temporary cmd script to invoke vcvars64 + cl + link cleanly.
# /Brepro ensures deterministic PE headers (zero random timestamps) for reproducible builds.
$CommonFlags = "/nologo /c /O2 /Oi /Ot /fp:fast /MT /Brepro /W3 /wd4996 /DGEMMA4_BUILDING_DLL /I`"$ScriptDir`""

$CmdLines = @(
    "@echo off",
    "call `"$vcvars`" >nul",
    "if errorlevel 1 exit /b 1",
    "echo [TOOLCHAIN] Compiler version:",
    "cl 2>&1 | findstr /R `"19\.`" || rem",
    "echo [1/5] Compiling gemma4_engine.c (baseline x64)...",
    "cl $CommonFlags /Fo`"$BuildDir\gemma4_engine.obj`" `"$ScriptDir\gemma4_engine.c`"",
    "if errorlevel 1 exit /b 1",
    "echo [2/5] Compiling gemma4_pool.c (baseline x64)...",
    "cl $CommonFlags /Fo`"$BuildDir\gemma4_pool.obj`" `"$ScriptDir\gemma4_pool.c`"",
    "if errorlevel 1 exit /b 1",
    "echo [3/5] Compiling kernels_scalar.c (baseline x64)...",
    "cl $CommonFlags /Fo`"$BuildDir\kernels_scalar.obj`" `"$ScriptDir\kernels_scalar.c`"",
    "if errorlevel 1 exit /b 1",
    "echo [4/5] Compiling kernels_avx2.c (/arch:AVX2)...",
    "cl $CommonFlags /arch:AVX2 /Fo`"$BuildDir\kernels_avx2.obj`" `"$ScriptDir\kernels_avx2.c`"",
    "if errorlevel 1 exit /b 1",
    "echo [5/5] Compiling kernels_avx512.c (/arch:AVX512)...",
    "cl $CommonFlags /arch:AVX512 /Fo`"$BuildDir\kernels_avx512.obj`" `"$ScriptDir\kernels_avx512.c`"",
    "if errorlevel 1 exit /b 1",
    "echo [LINK] Linking $OutDll (static CRT /MT, deterministic /Brepro)...",
    "link /nologo /DLL /Brepro /NOCOFFGRPINFO /OPT:REF /OPT:ICF /OUT:`"$OutDll`" /IMPLIB:`"$BuildDir\gemma4_native.lib`" `"$BuildDir\gemma4_engine.obj`" `"$BuildDir\gemma4_pool.obj`" `"$BuildDir\kernels_scalar.obj`" `"$BuildDir\kernels_avx2.obj`" `"$BuildDir\kernels_avx512.obj`" kernel32.lib",
    "if errorlevel 1 exit /b 1",
    "echo [VERIFY] DLL dependencies:",
    "dumpbin /nologo /dependents `"$OutDll`""
)

$TmpBat = Join-Path $BuildDir "do_build.bat"
Set-Content -Path $TmpBat -Value $CmdLines -Encoding ASCII

& cmd.exe /c "`"$TmpBat`""
if ($LASTEXITCODE -ne 0) {
    throw "Build failed with exit code $LASTEXITCODE"
}

$hash = (Get-FileHash -Path $OutDll -Algorithm SHA256).Hash.ToLower()
$size = (Get-Item $OutDll).Length
Write-Host "[VERIFY] Size:   $size bytes"
Write-Host "[VERIFY] SHA256: $hash"
Write-Host "[gemma4-native] SUCCESS: Built $OutDll"
