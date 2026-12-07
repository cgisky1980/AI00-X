param(
    [string]$OutDir = (Join-Path $PSScriptRoot '..\..\.ai00-x-dev\jev\launch\audio'),
    [string]$Scenarios = (Join-Path $PSScriptRoot 'launch_scenarios.json')
)

Add-Type -AssemblyName System.Speech

$voices = @(
    @{ Name = 'Microsoft Huihui Desktop'; Short = 'huihui' },
    @{ Name = 'Microsoft Kangkang'; Short = 'kangkang' },
    @{ Name = 'Microsoft Yaoyao'; Short = 'yaoyao' }
)

$items = Get-Content -Raw -Path $Scenarios | ConvertFrom-Json
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$manifest = @()
foreach ($item in $items) {
    foreach ($voice in $voices) {
        $id = "$($item.id)-$($voice.Short)"
        $path = Join-Path $OutDir "$id.wav"
        $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
        $synth.SelectVoice($voice.Name)
        $format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(
            16000,
            [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
            [System.Speech.AudioFormat.AudioChannel]::Mono
        )
        $synth.SetOutputToWaveFile($path, $format)
        $synth.Speak($item.text)
        $synth.Dispose()
        $manifest += [pscustomobject]@{
            id      = $id
            label   = $item.expect
            text    = $item.text
            voice   = $voice.Short
            tags    = @($item.tags)
            path    = (Resolve-Path $path).Path
            variant = 'clean'
        }
    }
}

$manifestPath = Join-Path (Split-Path $OutDir -Parent) 'manifest-launch.json'
$manifest | ConvertTo-Json -Depth 5 | Set-Content -Path $manifestPath -Encoding UTF8
Write-Host "wrote $($manifest.Count) clips to $OutDir"
Write-Host "manifest: $manifestPath"
