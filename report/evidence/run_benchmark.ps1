param([string]$DataPath = 'data/movielens/100K/u.data')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$runTime = [TimeZoneInfo]::ConvertTimeBySystemTimeZoneId([DateTimeOffset]::UtcNow, 'SE Asia Standard Time')
$runDirectory = Join-Path $projectRoot ('output/benchmarks/' + $runTime.ToString('yyyy-MM-dd_HH-mm-ss'))
New-Item -ItemType Directory -Force -Path $runDirectory | Out-Null
$previousDirectory = Join-Path $runDirectory 'previous-report'
New-Item -ItemType Directory -Force -Path $previousDirectory | Out-Null
foreach ($previousName in @('benchmark.json', 'benchmark.log', 'results.tex', 'benchmark-info.tex', 'manifest.json')) {
    $previousPath = Join-Path $PSScriptRoot $previousName
    if (Test-Path -LiteralPath $previousPath) {
        Copy-Item -LiteralPath $previousPath -Destination (Join-Path $previousDirectory $previousName) -Force
    }
}
$logPath = Join-Path $runDirectory 'benchmark.log'
$resultPath = Join-Path $runDirectory 'benchmark.json'
Write-Output "Benchmark artifacts: $runDirectory"
Push-Location $projectRoot
try {
    $ErrorActionPreference = 'Continue'
    & (Join-Path $projectRoot '.venv/Scripts/python.exe') -u -m report.evidence.benchmark `
        --data $DataPath --output $resultPath --artifact-dir $runDirectory 2>&1 |
        Tee-Object -FilePath $logPath
    $benchmarkExit = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($benchmarkExit -ne 0) { throw "Benchmark failed with exit code $benchmarkExit. Log: $logPath" }
    Copy-Item -LiteralPath $resultPath -Destination (Join-Path $PSScriptRoot 'benchmark.json') -Force
    Copy-Item -LiteralPath $logPath -Destination (Join-Path $PSScriptRoot 'benchmark.log') -Force
    Write-Output "Saved benchmark: $resultPath"
    Write-Output 'Updated report/evidence/benchmark.json and benchmark.log'
}
finally { Pop-Location }
