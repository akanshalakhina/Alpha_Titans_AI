# Saves the Claude API key (the agents' fallback when Groq or Gemini fail)
# into E:\alpha_titans\.env as ANTHROPIC_API_KEY. The key is typed or pasted
# at a hidden prompt and never shown. The daily laptop task copies it to the
# VM's vm.env (mode 600) the next time it starts the VM.
$ErrorActionPreference = "Stop"
$envFile = "E:\alpha_titans\.env"

$secure = Read-Host "Paste the Claude API key (it will not be shown)" -AsSecureString
$bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
try {
    $key = ([Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)).Trim()
} finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
}
if (-not $key.StartsWith("sk-ant-")) {
    Write-Host "That does not look like a Claude key (it should start with sk-ant-). Nothing saved."
    exit 1
}

$lines = @()
if (Test-Path $envFile) {
    $lines = @(Get-Content $envFile | Where-Object { $_ -notmatch '^ANTHROPIC_API_KEY=' })
}
$lines += "ANTHROPIC_API_KEY=$key"
[IO.File]::WriteAllLines($envFile, [string[]]$lines, (New-Object Text.UTF8Encoding $false))
$key = $null
Write-Host "Saved ANTHROPIC_API_KEY to $envFile (the key is not shown)."
