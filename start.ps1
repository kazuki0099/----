# 手相占いアプリ: Ollama / Python CVサーバー / Viteフロント を一括起動する。
# 使い方: start.bat をダブルクリック、または PowerShell で  ./start.ps1
$root = $PSScriptRoot
$py = Join-Path $root 'poc\onnx-export\.venv\Scripts\python.exe'

# 1. Ollama（未起動なら起動）
if (-not (Get-Process -Name 'ollama' -ErrorAction SilentlyContinue)) {
  $ollama = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama app.exe'
  if (Test-Path $ollama) {
    Write-Host '[1/3] Ollama を起動...'
    Start-Process $ollama
    Start-Sleep -Seconds 3
  } else {
    Write-Host '[1/3] Ollama が見つかりません。winget install Ollama.Ollama を実行してください。'
  }
} else {
  Write-Host '[1/3] Ollama は起動済み'
}

# 2. Python 手相CVサーバー (:8000)
Write-Host '[2/3] 手相CVサーバー (:8000) を起動...'
Start-Process -FilePath $py `
  -ArgumentList '-m', 'uvicorn', 'main:app', '--host', '0.0.0.0', '--port', '8000' `
  -WorkingDirectory (Join-Path $root 'server')

# 3. フロント (Vite :5173, 自己署名HTTPS, LAN公開)
Write-Host '[3/3] フロント (Vite :5173) を起動...'
Start-Process -FilePath 'cmd.exe' `
  -ArgumentList '/k', 'npm run dev -- --host' `
  -WorkingDirectory (Join-Path $root 'app')

Write-Host ''
Write-Host '起動しました。各サーバーは別ウィンドウで動きます。'
Write-Host 'スマホから  https://<このPCのIP>:5173  を開いてください（IPは ipconfig で確認）。'
Write-Host 'Ollama初回ロードのため、最初の解析だけ時間がかかります。'
