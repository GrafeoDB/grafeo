# Build WASM package with size-optimized profile.
#
# Usage:
#   .\scripts\build-wasm.ps1                           # default: GQL only, web target
#   .\scripts\build-wasm.ps1 -Features ai              # GQL + AI search
#   .\scripts\build-wasm.ps1 -Features full            # all languages + AI
#   .\scripts\build-wasm.ps1 -OutDir path\to\output    # custom output directory
#   .\scripts\build-wasm.ps1 -Target bundler -Scope grafeo-db
#
# Requirements: rustup target wasm32-unknown-unknown, wasm-bindgen-cli, and
# wasm-opt (Binaryen) on PATH at the version in scripts/binaryen.version.

param(
    [string]$Target = "web",
    [string]$Scope = "",
    [string]$Features = "",
    [string]$OutDir = "",
    [string]$Name = "@grafeo-db/wasm",
    [switch]$Release
)

$ErrorActionPreference = "Stop"

$CrateDir = "crates\bindings\wasm"
if (-not $OutDir) { $OutDir = "$CrateDir\pkg" }
$Profile = if ($Release) { "release" } else { "wasm" }

Write-Host "Building WASM (profile: $Profile, target: $Target)"

# wasm-opt (Binaryen) preflight: fail fast BEFORE the long cargo build if the
# tool is missing or the wrong version, so a bad host does not compile
# everything and leave an unoptimized package behind. On Windows wasm-opt must
# be on PATH at the pinned major version; CI and release run the bash script,
# which downloads a checksum-verified Linux build.
$binaryenVersion = (Select-String -Path "$PSScriptRoot\binaryen.version" -Pattern '^BINARYEN_VERSION=(.+)$').Matches[0].Groups[1].Value
$binaryenMajor = ($binaryenVersion -replace '^version_', '') -replace '\..*$', ''
if (-not (Get-Command wasm-opt -ErrorAction SilentlyContinue)) {
    throw "wasm-opt (Binaryen $binaryenVersion) is required but not on PATH. Install it from https://github.com/WebAssembly/binaryen/releases"
}
$wasmOptVersion = (& wasm-opt --version | Select-Object -First 1)
if ($wasmOptVersion -notmatch "version $binaryenMajor\b") {
    throw "wasm-opt on PATH is not Binaryen $binaryenVersion (need 'version $binaryenMajor'). Found: $wasmOptVersion"
}

# Step 1: Cargo build
$cargoArgs = @("build", "--target", "wasm32-unknown-unknown", "--profile", $Profile, "-p", "grafeo-wasm")
if ($Features) {
    $cargoArgs += "--features"
    $cargoArgs += $Features
}
Write-Host "  cargo build..."
& cargo @cargoArgs
if ($LASTEXITCODE -ne 0) { throw "Cargo build failed" }

# Determine output path
$TargetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { "target" }
$WasmFile = "$TargetDir\wasm32-unknown-unknown\$Profile\grafeo_wasm.wasm"
if (-not (Test-Path $WasmFile)) {
    throw "Error: $WasmFile not found"
}

# Step 2: wasm-bindgen
Write-Host "  wasm-bindgen..."
if (Test-Path $OutDir) { Remove-Item -Recurse -Force $OutDir }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
& wasm-bindgen --target $Target --out-dir $OutDir $WasmFile
if ($LASTEXITCODE -ne 0) { throw "wasm-bindgen failed" }

# Step 2b: wasm-bindgen does not emit a package.json. Write a minimal one
# so the output is installable via npm `file:` links and symlinked node_modules.
# Version mirrors [workspace.package] in Cargo.toml.
$cargoToml = Get-Content "Cargo.toml"
$pkgVersion = "0.0.0"
$inWorkspacePackage = $false
foreach ($line in $cargoToml) {
    if ($line -match '^\[workspace\.package\]') { $inWorkspacePackage = $true; continue }
    if ($line -match '^\[') { $inWorkspacePackage = $false }
    if ($inWorkspacePackage -and $line -match '^version\s*=\s*"([^"]+)"') {
        $pkgVersion = $Matches[1]; break
    }
}
# wasm-bindgen emits CommonJS for --target nodejs and ESM for web/bundler/deno/esm.
# The package.json "type" field must match the module format of the generated .js shim.
if ($Target -eq "nodejs") {
    $pkgType = "commonjs"
    $moduleField = ""
} else {
    $pkgType = "module"
    $moduleField = "  `"module`": `"grafeo_wasm.js`",`n"
}

$packageJson = @"
{
  "name": "$Name",
  "version": "$pkgVersion",
  "type": "$pkgType",
  "main": "grafeo_wasm.js",
$($moduleField)  "types": "grafeo_wasm.d.ts",
  "files": [
    "grafeo_wasm.js",
    "grafeo_wasm.d.ts",
    "grafeo_wasm_bg.wasm",
    "grafeo_wasm_bg.wasm.d.ts"
  ],
  "sideEffects": [
    "./grafeo_wasm.js",
    "./snippets/*"
  ]
}
"@
$packageJson | Out-File -FilePath (Join-Path $OutDir "package.json") -Encoding utf8 -NoNewline

# Step 2c: optimize with the pinned wasm-opt verified in the preflight above.
# The three passes left out make the gzipped module larger.
$wasmPath = Join-Path $OutDir "grafeo_wasm_bg.wasm"
Write-Host "  wasm-opt (-O3)..."
& wasm-opt -O3 --converge --skip-pass=reorder-functions `
    --skip-pass=local-cse --skip-pass=inlining-optimizing `
    --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int $wasmPath -o "$wasmPath.opt"
if ($LASTEXITCODE -ne 0) { throw "wasm-opt failed" }
Move-Item -Force "$wasmPath.opt" $wasmPath

# Step 3: Report sizes
$rawSize = (Get-Item $wasmPath).Length
$gzBytes = [System.IO.File]::ReadAllBytes($wasmPath)
$ms = New-Object System.IO.MemoryStream
$gz = New-Object System.IO.Compression.GZipStream($ms, [System.IO.Compression.CompressionMode]::Compress)
$gz.Write($gzBytes, 0, $gzBytes.Length)
$gz.Close()
$gzSize = $ms.Length

Write-Host ""
Write-Host "Output: $OutDir\"
Write-Host "  Raw:    $([math]::Round($rawSize / 1024)) KB"
Write-Host "  Gzip:   $([math]::Round($gzSize / 1024)) KB"

# Size thresholds (gzipped bytes), measured after the wasm-opt pass above and
# matching scripts/build-wasm.sh. Warn on any growth over the 0.6.4 published
# gzip sizes; fail at the 3% line over 0.6.4.
if ($Features -match 'full') {
    $warnThreshold = 2504693  # 0.6.4 published gzip (full)
    $failThreshold = 2579833  # 0.6.4 + 3%
    $label = "full profile"
} else {
    $warnThreshold = 1730773  # 0.6.4 published gzip (browser)
    $failThreshold = 1782696  # 0.6.4 + 3%
    $label = "browser profile"
}

if ($gzSize -gt $failThreshold) {
    Write-Host "  ERROR: $gzSize bytes gzipped exceeds $([math]::Round($failThreshold / 1024)) KB limit ($label)" -ForegroundColor Red
    exit 1
} elseif ($gzSize -gt $warnThreshold) {
    Write-Host "  WARNING: $gzSize bytes gzipped exceeds $([math]::Round($warnThreshold / 1024)) KB threshold ($label)" -ForegroundColor Yellow
} else {
    Write-Host "  OK: $gzSize bytes gzipped (under $([math]::Round($warnThreshold / 1024)) KB threshold, $label)" -ForegroundColor Green
}
