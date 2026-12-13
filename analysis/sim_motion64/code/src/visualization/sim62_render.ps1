param([Parameter(Mandatory=$true)][string]$Run)
$ErrorActionPreference='Stop'
$folder=(Resolve-Path -LiteralPath $Run).Path
$word=New-Object -ComObject Word.Application
try {
    $word.Visible=$false
    $word.DisplayAlerts=0
    $word.AutomationSecurity=3
    foreach ($name in 'report','brief') {
        $inputDoc=Join-Path $folder "$name.docx"
        $export=Join-Path $folder "$name.pdf"
        $doc=$word.Documents.Open($inputDoc,$false,$true,$false)
        try {
            $doc.Repaginate()
            $doc.ExportAsFixedFormat($export,17)
            Write-Output "$name pages=$($doc.ComputeStatistics(2)) notes=$($doc.Footnotes.Count)"
        } finally {
            $doc.Close(0)
            [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($doc)
        }
    }
} finally {
    $word.Quit()
    [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($word)
}
