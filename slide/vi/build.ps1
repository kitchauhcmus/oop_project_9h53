param([string]$CompilerPath = '', [string]$BiberPath = '', [string]$PythonPath = 'python')
$ErrorActionPreference = 'Stop'
$slideRoot = Split-Path -Parent $PSScriptRoot
$projectRoot = Split-Path -Parent $slideRoot
$buildDirectory = Join-Path $projectRoot 'tmp/latex-slide-vi'
$outputDirectory = Join-Path $projectRoot 'output/pdf'
New-Item -ItemType Directory -Force -Path $buildDirectory, $outputDirectory | Out-Null
& $PythonPath (Join-Path $projectRoot 'benchmark/update_report.py')
if ($LASTEXITCODE -ne 0) { throw 'Cannot generate the selected final benchmark data.' }
if (-not $CompilerPath) {
    $compilerCommand = Get-Command pdflatex -ErrorAction SilentlyContinue
    if ($compilerCommand) { $CompilerPath = $compilerCommand.Source }
    else { $CompilerPath = Join-Path $env:LOCALAPPDATA 'Programs/MiKTeX/miktex/bin/x64/pdflatex.exe' }
}
if (-not $BiberPath) {
    $biberCommand = Get-Command biber -ErrorAction SilentlyContinue
    if ($biberCommand) { $BiberPath = $biberCommand.Source }
    else { $BiberPath = Join-Path (Split-Path -Parent $CompilerPath) 'biber.exe' }
}
Push-Location $slideRoot
try {
    foreach ($pass in 1..3) {
        $logPath = Join-Path $buildDirectory "pdflatex-pass$pass.txt"
        $latexArguments = @('-interaction=nonstopmode', '-halt-on-error', '-file-line-error', '-jobname=slide-vi', "-output-directory=$buildDirectory", 'main-vi.tex')
        & $CompilerPath @latexArguments > $logPath
        if ($LASTEXITCODE -ne 0) {
            Get-Content -LiteralPath $logPath -Tail 45
            throw "pdfLaTeX failed on pass $pass."
        }
        if ($pass -eq 1) {
            & $BiberPath "--input-directory=$buildDirectory" "--output-directory=$buildDirectory" slide-vi
            if ($LASTEXITCODE -ne 0) { throw 'Biber failed.' }
        }
    }
    $pdfPath = Join-Path $outputDirectory 'slide-vi.pdf'
    Copy-Item -LiteralPath (Join-Path $buildDirectory 'slide-vi.pdf') -Destination $pdfPath -Force
    Write-Output "PDF: $pdfPath"
}
finally { Pop-Location }
