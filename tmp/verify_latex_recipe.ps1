$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$reportRoot = Join-Path $projectRoot 'report'
$outputDirectory = Join-Path $reportRoot 'build'
$settings = Get-Content -LiteralPath (Join-Path $projectRoot '.vscode/settings.json') -Raw | ConvertFrom-Json
New-Item -ItemType Directory -Force -Path $outputDirectory | Out-Null
$document = Join-Path $reportRoot 'main-vi'
$recipe = $settings.'latex-workshop.latex.recipes'[0]
Push-Location $reportRoot
try {
    $step = 0
    foreach ($name in $recipe.tools) {
        $step++
        $tool = $settings.'latex-workshop.latex.tools' | Where-Object { $_.name -eq $name }
        $arguments = @($tool.args | ForEach-Object {
            $_.Replace('%OUTDIR%', $outputDirectory).Replace('%DOCFILE%', 'main-vi').Replace('%DOC%', $document)
        })
        $log = Join-Path $outputDirectory "verify-step-$step.txt"
        & $tool.command @arguments > $log
        if ($LASTEXITCODE -ne 0) {
            Get-Content -LiteralPath $log -Tail 40
            throw "Recipe failed: $name"
        }
        Write-Output "OK $name"
    }
    Get-Item -LiteralPath (Join-Path $outputDirectory 'main-vi.pdf') | Select-Object FullName,Length
}
finally { Pop-Location }
