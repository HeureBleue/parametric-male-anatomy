@echo off
REM Cree le raccourci "Modeleur 3D" (icone de l'application, aucune console) dans ce dossier.
REM "CREER_RACCOURCI.bat bureau" : le cree aussi sur le Bureau.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$d = (Get-Location).Path;" ^
  "$cibles = @($d); if ('%~1' -ieq 'bureau') { $cibles += [Environment]::GetFolderPath('Desktop') };" ^
  "$sh = New-Object -ComObject WScript.Shell;" ^
  "foreach ($c in $cibles) {" ^
  "  $l = $sh.CreateShortcut((Join-Path $c 'Modeleur 3D.lnk'));" ^
  "  $l.TargetPath = (Join-Path $d '.venv\Scripts\pythonw.exe');" ^
  "  $l.Arguments = '-m modeleur';" ^
  "  $l.WorkingDirectory = $d;" ^
  "  $l.IconLocation = (Join-Path $d 'modeleur\ressources\icone.ico');" ^
  "  $l.Description = 'Modeleur anatomique 3D';" ^
  "  $l.Save(); Write-Host ('Raccourci cree : ' + (Join-Path $c 'Modeleur 3D.lnk')) }"
