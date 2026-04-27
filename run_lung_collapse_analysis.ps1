$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$GrantDocxPath = $env:DE_COLLAPSENET_GRANT_DOCX
if (-not $GrantDocxPath) {
    $GrantDocxPath = "path\to\grant_document.docx"
}

python -X utf8 .\lung_collapse_pipeline.py --root . --output-dir .\outputs\lung_collapse_analysis --grant-docx-path $GrantDocxPath
