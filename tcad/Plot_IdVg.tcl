# Uses IdVg results to compute Rsp and Vth.

load_library extract
lib::SetInfoDef 1

# Load IdVg plot.
load_file IdVg.plt -name IdVg

set Vgs [get_variable_data "gate InnerVoltage" -dataset IdVg]
set Ids [get_variable_data "drain TotalCurrent" -dataset IdVg]


# Extract Rsp.
# Get Id at Vg=5.
ext::ExtractValue -out Ion -x $Vgs -y $Ids -xo 5
echo "Current at Vg=5 is [format %.3e $Ion]"

# Compute Rsp.
set Ron [expr 0.05 / $Ion]

# Write to file.
set fp [open "Ron.txt" "w"]
puts $fp $Ron
close $fp


# Extract Vth.
# Get Vg where Id=1e-6.
ext::ExtractVti -out Vth -v $Vgs -i $Ids -io 1e-6
echo "Vth is [format %.3f $Vth]"

# Write to file.
set fp [open "Vth.txt" "w"]
puts $fp $Vth
close $fp
