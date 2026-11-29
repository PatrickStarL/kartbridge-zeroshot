#!/bin/bash
# Waits for the collection (tmux session "collect") to end, then runs cloud/stages_stk15.sh. Start once:
#     tmux new-session -d -s after "bash ~/kb/cloud/after_collect.sh > ~/after.log 2>&1"
# The stages file is read only when the collection is over, so it can still be edited until then.
while tmux has-session -t collect 2>/dev/null; do sleep 60; done
echo "$(date +%H:%M) collection over, starting the stages"
exec bash ~/kb/cloud/stages_stk15.sh
