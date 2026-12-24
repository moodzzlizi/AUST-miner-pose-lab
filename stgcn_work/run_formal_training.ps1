$ErrorActionPreference = 'Stop'
$py = 'D:\anaconda3.5\envs\stgcn\python.exe'
$script = 'D:\kuangshan\stgcn_work\train_eval.py'
$root = 'D:\kuangshan\stgcn_work\runs\formal_v2'
New-Item -ItemType Directory -Force -Path $root | Out-Null
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
foreach ($variant in @('B0','C1','C2')) {
  foreach ($seed in @(42,43,44)) {
    $tag = "${variant}_seed${seed}"
    $out = Join-Path $root $tag
    $log = Join-Path $root "${tag}.log"
    Write-Output "START $tag $(Get-Date -Format o)"
    & $py $script --mode train --data-dir 'D:\kuangshan\data\stgcn_dslmf_v2' --variant $variant --seed $seed --epochs 30 --batch-size 32 --lr 0.001 --weight-decay 0.0001 --class-weighting none --optimizer adamw --deterministic --device cuda --out-dir $out *> $log
    $code = $LASTEXITCODE
    Write-Output "END $tag exit=$code $(Get-Date -Format o)"
    if ($code -ne 0) { Write-Output "FAILED $tag; see $log"; exit $code }
  }
}
Write-Output 'ALL_NINE_TRAIN_RUNS_DONE'