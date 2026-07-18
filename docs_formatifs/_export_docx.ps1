# Export d'un document formatif .md -> .docx (sans ecraser le .md)
# - modele aere (_gabarit_aere.docx) : Calibri 11, titres bleus, interligne 1,2
# - TOC STATIQUE cliquable (pas de champ Word) -> aucun message a l'ouverture
# Usage : .\_export_docx.ps1 -Name "02_lois_de_probabilite"

param([Parameter(Mandatory=$true)][string]$Name)

$ErrorActionPreference = "Stop"
$here   = Split-Path -Parent $MyInvocation.MyCommand.Path

# Pandoc : chemin d'installation winget, sinon PATH (apres redemarrage du terminal)
$pandoc = "$env:LOCALAPPDATA\Pandoc\pandoc.exe"
if (-not (Test-Path $pandoc)) {
    $cmd = Get-Command pandoc -ErrorAction SilentlyContinue
    if ($cmd) { $pandoc = $cmd.Source }
    else { throw "Pandoc introuvable. Installer : winget install --id JohnMacFarlane.Pandoc" }
}

$tpl    = Join-Path $here "_gabarit_aere.docx"
$src    = Join-Path $here "$Name.md"
$dst    = Join-Path $here "$Name.docx"

# 1) Pandoc SANS --toc (on fabrique notre propre table statique)
& $pandoc $src -o $dst --reference-doc=$tpl
if (-not $?) { throw "Echec pandoc" }

# 2) Post-traitement : injecter une TOC statique a partir des titres H2
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zr = [System.IO.Compression.ZipFile]::OpenRead($dst)
$e  = $zr.Entries | Where-Object { $_.FullName -eq "word/document.xml" }
$rd = New-Object System.IO.StreamReader($e.Open()); $xml = $rd.ReadToEnd(); $rd.Close(); $zr.Dispose()

# Recuperer chaque titre H2 : le signet PRECEDE le paragraphe (frere), balises avec espace " />"
$entries = @()
$rx = [regex]'<w:bookmarkStart w:id="\d+" w:name="([^"]+)"\s*/>\s*<w:p\b[^>]*>((?:(?!</w:p>).)*?)</w:p>'
foreach ($m in $rx.Matches($xml)) {
    $bm = $m.Groups[1].Value
    $body = $m.Groups[2].Value
    if ($body -match 'w:val="Heading2"') {
        $txt = -join ([regex]::Matches($body, '<w:t[^>]*>([^<]*)</w:t>') | ForEach-Object { $_.Groups[1].Value })
        if ($bm -and $txt) { $entries += [pscustomobject]@{ bm = $bm; txt = $txt } }
    }
}

# Note : le texte extrait des <w:t> est DEJA echappe en XML (&amp;, &lt;...), on le reutilise tel quel.

# Construire le XML de la table : titre + liens
$toc = '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Table des matieres</w:t></w:r></w:p>'
foreach ($it in $entries) {
    $t = $it.txt
    $toc += '<w:p><w:pPr><w:spacing w:after="60" w:line="288" w:lineRule="auto"/><w:ind w:left="284"/></w:pPr>' +
            '<w:hyperlink w:anchor="' + $it.bm + '">' +
            '<w:r><w:rPr><w:color w:val="0563C1"/><w:u w:val="single"/></w:rPr>' +
            '<w:t xml:space="preserve">' + $t + '</w:t></w:r></w:hyperlink></w:p>'
}

# Inserer juste apres le 1er titre H1 (le titre du document)
$firstH1 = [regex]::Match($xml, '<w:p\b[^>]*>(?:(?!</w:p>).)*?w:val="Heading1"\s*/>.*?</w:p>', 'Singleline')
if ($firstH1.Success) {
    $idx = $firstH1.Index + $firstH1.Length
    $xml = $xml.Substring(0, $idx) + $toc + $xml.Substring($idx)
} else {
    $xml = $xml -replace '(<w:body>)', ('$1' + $toc)
}

# Reecrire document.xml
$zu = [System.IO.Compression.ZipFile]::Open($dst, 'Update')
$entry = $zu.Entries | Where-Object { $_.FullName -eq "word/document.xml" }
$st = $entry.Open(); $st.SetLength(0)
$sw = New-Object System.IO.StreamWriter($st, [System.Text.UTF8Encoding]::new($false))
$sw.Write($xml); $sw.Flush(); $sw.Close(); $st.Close()
$zu.Dispose()

Write-Host ("OK -> {0}  ({1} entrees dans la table)" -f (Split-Path $dst -Leaf), $entries.Count)
$entries | ForEach-Object { "  - " + $_.txt }
