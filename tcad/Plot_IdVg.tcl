load_library extract
lib::SetInfoDef 1

load_file IdVg.plt -name IdVg

set Vgs [get_variable_data "gate InnerVoltage" -dataset IdVg]
set Ids [get_variable_data "drain TotalCurrent" -dataset IdVg]

# Extract Rsp.
ext::ExtractValue -out Ion -x $Vgs -y $Ids -xo 5
echo "Current at Vg=5 is [format %.3e $Ion]"

set Ron [expr 0.05 / $Ion]

set fp [open "Ron.txt" "w"]
puts $fp $Rsp
close $fp

# Extract Vth.
ext::ExtractVti -out Vth -v $Vgs -i $Ids -io 1e-6
echo "Vth is [format %.3f $Vth]"

set fp [open "Vth.txt" "w"]
puts $fp $Vth
close $fp
