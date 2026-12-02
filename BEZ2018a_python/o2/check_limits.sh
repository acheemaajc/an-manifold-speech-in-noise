#!/bin/bash
# Print the Slurm limits that cap how many neurogram tasks can run at once.
# Run on an O2 login node:  bash o2/check_limits.sh

echo "== Your associations (per-user / per-lab limits; empty = no limit at this level) =="
sacctmgr -nP show assoc user="$USER" format=Account,Partition,QOS,GrpTRES,GrpTRESRunMins,MaxTRESPerJob,MaxJobs,MaxSubmit 2>/dev/null \
  | column -t -s '|'

echo
echo "== QOS limits (MaxTRESPU = per-user cores, MaxJobsPU / MaxSubmitPU = per-user job counts) =="
sacctmgr -nP show qos format=Name,MaxTRESPU,MaxJobsPU,MaxSubmitPU,GrpTRESRunMins,MaxWall 2>/dev/null | column -t -s '|'

echo
echo "== Cluster-wide job settings =="
scontrol show config 2>/dev/null | grep -Ei '^(MaxArraySize|MaxJobCount)'

echo
echo "== Your jobs right now =="
echo "running cores: $(squeue -u "$USER" -h -t R -o '%C' | awk '{s+=$1} END {print s+0}')"
echo "pending tasks: $(squeue -u "$USER" -h -t PD -r | wc -l)"
echo "pending reasons:"
squeue -u "$USER" -h -t PD -o '%r' | sort | uniq -c
