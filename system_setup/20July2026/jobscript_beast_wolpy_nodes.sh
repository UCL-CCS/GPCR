#!/bin/bash
#SBATCH --job-name=global_RKS
#SBATCH -p wolpy
#SBATCH --ntasks=1                 
#SBATCH --cpus-per-task=144
#SBATCH --time=48:00:00
#SBATCH --array=0-1
#SBATCH --output=MyJob.%j.%N.%a.out #saving standard output to file, %j=JOBID, %N=NodeName
#SBATCH --error=MyJob.%j.%N.%a.err #saving standard error to file, %j=JOBID, %N=NodeName

## This needs to be adapted on your work-env
source ~/export_conda_env.sh
conda activate gpcr

## It is redundant to have both 'export CUDAQ_TARGET=nvidia' here and 'cudaq.set_target("nvidia")'
## in qdrift_qsci_example.py, since either will set the target backend for CUDA-Q when the script runs.
## The environment variable is picked up automatically if not set in code.
## export CUDAQ_TARGET=nvidia


JOBSTARTDATE=$(date)
echo "Job began at $JOBSTARTDATE"
echo "running job number ${SLURM_JOB_ID} with array ID ${SLURM_ARRAY_TASK_ID} on node ${SLURMD_NODENAME}"
python3 1-RP_Hgen.py -i ${SLURM_ARRAY_TASK_ID}
JOBENDDATE=$(date)
echo "Job ended at $JOBENDDATE"
