#!/usr/bin/env bash
# What the README GIF shows. Everything replays from cassettes/, so it is free.
set -u
G="${GAUNTLET:-gauntlet}"
$G run --prompt v2 --out /tmp/gauntlet-v2.json
sleep 2.5
printf '\n\033[1;32m$\033[0m gauntlet gate results/v2.json results/v1.json   \033[2m# roll back to v1?\033[0m\n'
sleep 1
$G run --prompt v1 --out /tmp/gauntlet-v1.json > /dev/null
$G gate /tmp/gauntlet-v2.json /tmp/gauntlet-v1.json
sleep 3
