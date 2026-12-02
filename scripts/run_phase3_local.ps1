<#
.SYNOPSIS
    本机 Windows PowerShell Phase 3 全量/单档仿真启动脚本（终端单行原地刷新进度条）。
.EXAMPLE
    # 默认跑中负载单种子摸底（5 种子全量只需传 -Seeds @(7,17,42,73,101)）
    pwsh -File scripts/run_phase3_local.ps1 -Tiers @("medium") -Seeds @(7) -Workers 8
    # 三档负载 × 5 种子完整运行
    pwsh -File scripts/run_phase3_local.ps1 -Tiers @("light","medium","heavy") -Seeds @(7,17,42,73,101) -Workers 8
#>
param(
    [string[]]$Tiers = @("light", "medium", "heavy"),
    [int[]]$Seeds = @(7, 17, 42, 73, 101),
    [int]$Workers = 8,
    [string]$Device = "cuda",
    [int]$Updates = 0,
    [switch]$RunComputeDelay = $true,
    [switch]$RunProtoOrder = $true
)

$ErrorActionPreference = "Stop"

# 限制多进程工作线程数，避免 BLAS 与 PyTorch spawn 子进程争抢 CPU 核心
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"

$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"

foreach ($Tier in $Tiers) {
    $Config = "configs/v12_phase3_mega_${Tier}.json"
    $OutRoot = "outputs/phase3_${Tier}_${Stamp}"
    New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null

    Write-Host "=== Phase 3 本机运行配置: Tier=$Tier | Workers=$Workers | Device=$Device | OutRoot=$OutRoot ==="

    # 0) 吞吐与显存基准校验（只把 stdout 报告写入文件，stderr 进度条在终端原地刷新）
    python -m leo_routing.experiment.phase3 benchmark `
        --config $Config --workers $Workers --device $Device > "$OutRoot/benchmark.json"

    foreach ($Seed in $Seeds) {
        # 1) Main-Perf 训练（五方主力方法 + wo_port 消融）
        foreach ($Method in @("hetero_mappo", "attn_mappo", "wo_port", "grouting", "dga_ies")) {
            $OutDir = "$OutRoot/train/$Method/seed_$Seed"
            Write-Host "--- Training $Method (seed=$Seed) -> $OutDir ---"
            $TrainArgs = @(
                "-m", "leo_routing.experiment.phase3", "train",
                "--config", $Config,
                "--method", $Method,
                "--seed", "$Seed",
                "--workers", "$Workers",
                "--device", $Device,
                "--output", $OutDir
            )
            if ($Updates -gt 0) {
                $TrainArgs += @("--updates", "$Updates")
            }
            python @TrainArgs
        }

        # 2) Main-Perf 600s 配对评估（默认含 BTRDR-Rand）
        python -m leo_routing.experiment.phase3 eval `
            --config $Config --output "$OutRoot/eval/train_seed_$Seed" `
            --workers $Workers --until 600.0 `
            --seeds 201 202 203 204 205 --order-seeds 17 29 43 `
            --checkpoint "hetero_mappo=$OutRoot/train/hetero_mappo/seed_$Seed/checkpoint.pt" `
            --checkpoint "attn_mappo=$OutRoot/train/attn_mappo/seed_$Seed/checkpoint.pt" `
            --checkpoint "wo_port=$OutRoot/train/wo_port/seed_$Seed/checkpoint.pt" `
            --checkpoint "grouting=$OutRoot/train/grouting/seed_$Seed/checkpoint.pt" `
            --checkpoint "dga_ies=$OutRoot/train/dga_ies/seed_$Seed/checkpoint.pt"

        # 3) Main-Perf 计入计算延迟对照评估
        if ($RunComputeDelay) {
            python -m leo_routing.experiment.phase3 eval `
                --config $Config --output "$OutRoot/eval_compute_delay/train_seed_$Seed" `
                --workers $Workers --until 600.0 `
                --seeds 201 202 203 204 205 --order-seeds 17 29 43 `
                --compute-delay-mode measured `
                --checkpoint "hetero_mappo=$OutRoot/train/hetero_mappo/seed_$Seed/checkpoint.pt" `
                --checkpoint "attn_mappo=$OutRoot/train/attn_mappo/seed_$Seed/checkpoint.pt" `
                --checkpoint "grouting=$OutRoot/train/grouting/seed_$Seed/checkpoint.pt" `
                --checkpoint "dga_ies=$OutRoot/train/dga_ies/seed_$Seed/checkpoint.pt"
        }

        # 4) Proto-Order 执行协议与顺位敏感性对照
        if ($RunProtoOrder) {
            foreach ($PMethod in @("seq_arrival", "joint_clip", "parallel_arb", "cent_joint")) {
                $POutDir = "$OutRoot/train_proto/$PMethod/seed_$Seed"
                Write-Host "--- Training Proto-Order $PMethod (seed=$Seed) -> $POutDir ---"
                $ProtoArgs = @(
                    "-m", "leo_routing.experiment.phase3", "train",
                    "--config", $Config,
                    "--method", $PMethod,
                    "--seed", "$Seed",
                    "--workers", "$Workers",
                    "--device", $Device,
                    "--output", $POutDir
                )
                if ($Updates -gt 0) {
                    $ProtoArgs += @("--updates", "$Updates")
                }
                python @ProtoArgs
            }

            python -m leo_routing.experiment.phase3 eval `
                --config $Config --output "$OutRoot/eval_proto/train_seed_$Seed" `
                --workers $Workers --until 600.0 `
                --seeds 201 202 203 204 205 --order-seeds 17 29 43 `
                --no-btrdr-rand `
                --checkpoint "hetero_mappo=$OutRoot/train/hetero_mappo/seed_$Seed/checkpoint.pt" `
                --checkpoint "seq_arrival=$OutRoot/train_proto/seq_arrival/seed_$Seed/checkpoint.pt" `
                --checkpoint "joint_clip=$OutRoot/train_proto/joint_clip/seed_$Seed/checkpoint.pt" `
                --checkpoint "parallel_arb=$OutRoot/train_proto/parallel_arb/seed_$Seed/checkpoint.pt" `
                --checkpoint "cent_joint=$OutRoot/train_proto/cent_joint/seed_$Seed/checkpoint.pt"
        }
    }
}

Write-Host "=== Phase 3 本机运行全部完成 ==="
