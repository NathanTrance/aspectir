# One-command start for the Solr demo (Windows PowerShell).
#   powershell -ExecutionPolicy Bypass -File demo\solr\start_demo.ps1 -SolrDir C:\path\to\solr-10.1.0
# Starts Solr (standalone) if needed, creates and fills the "reviews" core on first run,
# then serves the demo page at http://127.0.0.1:8000 (Ctrl+C to stop the page), or at the
# address it prints if Windows has reserved port 8000.
# Stop Solr afterwards with:  <SolrDir>\bin\solr.cmd stop -p 8983
#   (from cmd.exe or PowerShell; in a shell where Git's "find" shadows Windows' find,
#    solr.cmd stop reports "No Solr found" - then end the java process on port 8983.)
param(
    [Parameter(Mandatory = $true)][string]$SolrDir,
    [int]$Port = 8983
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$solrCmd = Join-Path $SolrDir "bin\solr.cmd"
$base = "http://127.0.0.1:$Port/solr"

function Test-Url($url) {
    try { Invoke-WebRequest -UseBasicParsing $url -TimeoutSec 5 | Out-Null; return $true } catch { return $false }
}

if (-not (Test-Url "$base/admin/info/system?wt=json")) {
    Write-Host "Starting Solr on port $Port ..."
    Start-Process -FilePath $solrCmd -ArgumentList "start", "--user-managed", "-p", "$Port" -WindowStyle Hidden
    for ($i = 0; $i -lt 60 -and -not (Test-Url "$base/admin/info/system?wt=json"); $i++) { Start-Sleep -Seconds 2 }
    if (-not (Test-Url "$base/admin/info/system?wt=json")) { throw "Solr did not start; see $SolrDir\server\logs" }
}

Set-Location $repo
if (-not (Test-Url "$base/reviews/admin/ping?wt=json")) {
    Write-Host "Creating core 'reviews' and indexing (first run only) ..."
    & $solrCmd create -c reviews --solr-url "http://127.0.0.1:$Port" | Out-Null
    Invoke-RestMethod -Method Post -ContentType "application/json" -Uri "$base/reviews/config" `
        -Body '{"set-user-property": {"update.autoCreateFields":"false"}}' | Out-Null
    python demo/solr/solr_demo.py --solr "$base/reviews" setup
    python demo/solr/solr_demo.py --solr "$base/reviews" index
}
# Cores built before the fine-tuned scorer (D-029) lack the nlift_* fields: add and re-index once.
if (-not (Test-Url "$base/reviews/schema/fields/nlift_food_positive?wt=json")) {
    Write-Host "Adding the fine-tuned NLI fields and re-indexing (once) ..."
    python demo/solr/solr_demo.py --solr "$base/reviews" setup
    python demo/solr/solr_demo.py --solr "$base/reviews" index
}
python demo/solr/solr_demo.py --solr "$base/reviews" serve
