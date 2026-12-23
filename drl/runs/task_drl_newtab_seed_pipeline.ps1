param([Parameter(Mandatory=$true)][int]$Seed)
$ErrorActionPreference = 'Stop'
Set-Location 'E:\Graduation_project\project-main\drl'
$py = '..\envs\rsma_sem\python.exe'
$cfg = 'configs\drl_task_train_newtable.yaml'
$base = "task_drl_newtab_L8_s$Seed"

function Get-BestIter([string]$tag) {
    $out = & $py -c "import json; print(json.load(open(r'runs/$tag/train_summary.json', encoding='utf-8'))['best_iter'])"
    return [int](($out | Select-Object -Last 1).ToString().Trim())
}
function Copy-Stage([string]$srcTag, [string]$dstTag) {
    New-Item -ItemType Directory -Force "runs\$dstTag" | Out-Null
    Copy-Item "runs\$srcTag\ckpt_best.pt" "runs\$dstTag\ckpt_latest.pt" -Force
    Copy-Item "runs\$srcTag\ckpt_best.pt" "runs\$dstTag\ckpt_best.pt" -Force
}

# ---- stage main: 600 iters, fresh prior-lower + zero-init categorical upper ----
$tag = $base
& $py scripts\train_task.py --cfg $cfg --out $tag --seed $Seed --iters 600 --set dynamics.arrival_mean_mbps=40.0 *> "runs\${tag}_stdout.log"
if ($LASTEXITCODE -ne 0) { throw "stage $tag failed exit=$LASTEXITCODE" }
$bi1 = Get-BestIter $tag

# ---- stage p2: +300, LR restart 1.2e-4 -> 1.2e-5 ----
$src = $base; $tag = "${base}_p2"
Copy-Stage $src $tag
& $py scripts\train_task.py --cfg $cfg --out $tag --resume --iters 300 --seed $Seed --set dynamics.arrival_mean_mbps=40.0 --set ppo.lr_schedule_start_iter=$bi1 --set ppo.lr_decay_iters=300 --set ppo.lr_policy=1.2e-4 --set ppo.lr_policy_final=1.2e-5 --set ppo.lr_critic=4.0e-4 --set ppo.lr_critic_final=4.0e-5 --set ppo.iters=300 *> "runs\${tag}_stdout.log"
if ($LASTEXITCODE -ne 0) { throw "stage $tag failed exit=$LASTEXITCODE" }
$bi2 = Get-BestIter $tag

# ---- stage p3: +300, LR restart 8e-5 -> 8e-6 ----
$src = "${base}_p2"; $tag = "${base}_p3"
Copy-Stage $src $tag
& $py scripts\train_task.py --cfg $cfg --out $tag --resume --iters 300 --seed $Seed --set dynamics.arrival_mean_mbps=40.0 --set ppo.lr_schedule_start_iter=$bi2 --set ppo.lr_decay_iters=300 --set ppo.lr_policy=8.0e-5 --set ppo.lr_policy_final=8.0e-6 --set ppo.lr_critic=2.8e-4 --set ppo.lr_critic_final=2.8e-5 --set ppo.iters=300 *> "runs\${tag}_stdout.log"
if ($LASTEXITCODE -ne 0) { throw "stage $tag failed exit=$LASTEXITCODE" }
$bi3 = Get-BestIter $tag

# ---- stage p4: +240, LR restart 5e-5 -> 5e-6, pure reward (no shaping) ----
$src = "${base}_p3"; $tag = "${base}_p4"
Copy-Stage $src $tag
& $py scripts\train_task.py --cfg $cfg --out $tag --resume --iters 240 --seed $Seed --set dynamics.arrival_mean_mbps=40.0 --set ppo.lr_schedule_start_iter=$bi3 --set ppo.lr_decay_iters=240 --set ppo.lr_policy=5.0e-5 --set ppo.lr_policy_final=5.0e-6 --set ppo.lr_critic=1.8e-4 --set ppo.lr_critic_final=1.8e-5 --set ppo.iters=240 *> "runs\${tag}_stdout.log"
if ($LASTEXITCODE -ne 0) { throw "stage $tag failed exit=$LASTEXITCODE" }
$bi4 = Get-BestIter $tag
Write-Output "PIPELINE seed $Seed done: best_iters main=$bi1 p2=$bi2 p3=$bi3 p4=$bi4"
