#!/bin/bash
# Run all sims sequentially.

set -x

sprocess -n process.cmd
sprocess -n meshing.cmd

sdevice -q IdVg.cmd
svisual -bx Plot_IdVg.tcl

sdevice -q BV.cmd
svisual -bx Plot_BV.tcl
