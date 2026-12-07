$ErrorActionPreference = "Stop"

Set-Location (Join-Path $PSScriptRoot "engine")

$BuildDir = "build"
Write-Host "==> Configuring..."

$CmakeArgs = @("-S", ".", "-B", $BuildDir, "-DCMAKE_BUILD_TYPE=Release")

if (Get-Command g++ -ErrorAction SilentlyContinue) {
    Write-Host "--> Detected GCC/MinGW, using MinGW Makefiles generator..."
    $CmakeArgs += @("-G", "MinGW Makefiles")
} elseif (Get-Command cl -ErrorAction SilentlyContinue) {
    Write-Host "--> Detected Visual Studio compiler..."
} else {
    Write-Host "--> No direct CLI compiler found. Defaulting to Visual Studio generator..."
    $CmakeArgs += @("-G", "Visual Studio 17 2022")
}

cmake @CmakeArgs
if ($LASTEXITCODE) { exit $LASTEXITCODE }

Write-Host "==> Building..."
cmake --build $BuildDir --config Release
if ($LASTEXITCODE) { exit $LASTEXITCODE }

$Bin = Get-ChildItem -Path $BuildDir -Recurse -Filter "engine.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $Bin) {
    throw "Could not find built engine.exe under $BuildDir"
}

Copy-Item -Force model.bin $Bin.DirectoryName

Write-Host "==> Build complete."
Write-Host "    Engine binary: $($Bin.FullName)"
Write-Host "    (point Cute Chess to this file, with working directory set to the same folder)"
