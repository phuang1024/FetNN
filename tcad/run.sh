#!/bin/bash
# Run all sims sequentially.

set -x
set -e

sprocess -n process.cmd
sprocess -n meshing.cmd

sdevice -q IdVg.cmd
#svisual -b Plot_IdVg.tcl

sdevice -q IdVd.cmd
#svisual -b Plot_IdVd.tcl

sdevice -q BV.cmd
#svisual -b Plot_BV.tcl
