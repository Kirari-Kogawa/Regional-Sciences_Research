# =========================================================
# replicator_execution.ps1
#
# Parallel execution controller for epsilon sweep
# =========================================================


# =========================================================
# environmental setting
# =========================================================

$env:OMP_NUM_THREADS = 1
$env:MKL_NUM_THREADS = 1


# =========================================================
# python executable
#
# Check by:
# > Get-Command python
# =========================================================

$pythonExe = "python"


# =========================================================
# python programme
# =========================================================

$pythonFile = "batch_projection_ver20260528.py"


# =========================================================
# working directory
#
# directory containing this ps1 file
# =========================================================

$workDir = Split-Path -Parent $MyInvocation.MyCommand.Path


# =========================================================
# epsilon list
# =========================================================

$epsilon_list = @(
    7.5e-2,
    5.0e-2,
    2.5e-2,
    1.0e-2,

    7.5e-3,
    5.0e-3,
    2.5e-3,
    1.0e-3,

    7.5e-4,
    5.0e-4,
    2.5e-4,
    1.0e-4
)


# =========================================================
# maximum parallel execution
# =========================================================

$maxParallel = 8


# =========================================================
# initialize job list
# =========================================================

$jobs = @()


# =========================================================
# main loop
# =========================================================

foreach ($eps in $epsilon_list) {

    # -----------------------------------------------------
    # wait if too many jobs are running
    # -----------------------------------------------------

    while ( ($jobs | Where-Object { $_.State -eq "Running" }).Count -ge $maxParallel ) {

        Start-Sleep -Seconds 3

        # finished jobs
        $finished = $jobs | Where-Object {
            $_.State -ne "Running"
        }

        foreach ($job in $finished) {

            Write-Host "$(Get-Date) Finish Job ID = $($job.Id)"

            Receive-Job $job

            Remove-Job $job
        }

        # keep only running jobs
        $jobs = @(
            $jobs | Where-Object {
                $_.State -eq "Running"
            }
        )
    }


    # -----------------------------------------------------
    # start new job
    # -----------------------------------------------------

    Write-Host "$(Get-Date) Start epsilon = $eps"

    $job = Start-Job -ScriptBlock {

        param(
            $pythonExe,
            $pythonFile,
            $eps,
            $workDir
        )

        # move to working directory
        Set-Location $workDir

        # logfile names
        $stdoutFile = "stdout_eps_${eps}.log"
        $stderrFile = "stderr_eps_${eps}.log"

        Write-Host "========================================"
        Write-Host "epsilon = $eps"
        Write-Host "working directory:"
        Get-Location
        Write-Host "stdout -> $stdoutFile"
        Write-Host "stderr -> $stderrFile"
        Write-Host "========================================"

        # execute python
        & $pythonExe $pythonFile $eps `
            1> $stdoutFile `
            2> $stderrFile

    } -ArgumentList $pythonExe, $pythonFile, $eps, $workDir

    # append job
    $jobs += $job
}


# =========================================================
# wait all jobs
# =========================================================

while ( ($jobs | Where-Object { $_.State -eq "Running" }).Count -gt 0 ) {

    Start-Sleep -Seconds 3

    $finished = $jobs | Where-Object {
        $_.State -ne "Running"
    }

    foreach ($job in $finished) {

        Write-Host "$(Get-Date) Finish Job ID = $($job.Id)"

        Receive-Job $job

        Remove-Job $job
    }

    # keep only running jobs
    $jobs = @(
        $jobs | Where-Object {
            $_.State -eq "Running"
        }
    )
}


# =========================================================
# finish
# =========================================================

Write-Host ""
Write-Host "========================================"
Write-Host "$(Get-Date) All jobs finished"
Write-Host "========================================"