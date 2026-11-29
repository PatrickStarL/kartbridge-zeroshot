#!/bin/bash
# Copy what the cloud machine needs, from this Windows machine (Git Bash):
#     bash cloud/push.sh <host>          e.g. bash cloud/push.sh kart   (a Host entry in ~/.ssh/config)
# Sends: qilin's branch as of origin/qilin/algo-generalization (git archive, about 75 MB with his checkpoints) to
# ~/kb/qilin, and our scripts/ and cloud/ to ~/kb. Nothing else (no data, no Mario Kart files).
set -euo pipefail
HOST=${1:?usage: bash cloud/push.sh <ssh host>}
cd "$(dirname "$0")/.."
git fetch -q origin qilin/algo-generalization
ssh "$HOST" 'mkdir -p ~/kb/qilin ~/kb/scripts ~/kb/cloud ~/kb/results'
git archive --format=tar origin/qilin/algo-generalization | ssh "$HOST" 'tar -x -C ~/kb/qilin'
tar -c scripts/*.py cloud | ssh "$HOST" 'tar -x -C ~/kb'
ssh "$HOST" 'ls ~/kb ~/kb/qilin | head -30'
echo "next, on the machine:  bash ~/kb/cloud/setup_instance.sh 2>&1 | tee ~/setup.log"
