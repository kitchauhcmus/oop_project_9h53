# Compile all TikZ UML diagrams in diagram/ to PDF using pdflatex.
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    Get-ChildItem -Filter "*.tex" | Sort-Object Name | ForEach-Object {
        Write-Host "Building $($_.Name)..."
        pdflatex -interaction=nonstopmode -halt-on-error $_.Name | Out-Null
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to compile $($_.Name)"
        }
    }
    Remove-Item -Path *.aux, *.log -ErrorAction SilentlyContinue
    Write-Host "Done! Generated PDFs:"
    Get-ChildItem -Filter "*.pdf" | Select-Object Name, Length
} finally {
    Pop-Location
}
