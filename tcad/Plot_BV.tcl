load_library extract
lib::SetInfoDef 1

load_file BV.plt -name BV

set Vds [get_variable_data "drain InnerVoltage" -dataset BV]
set Ids [get_variable_data "drain TotalCurrent" -dataset BV]

# Extract BV.
ext::ExtractBVi -out BV -v $Vds -i $Ids -io 1e-9
echo "BV is [format %.3f $BV]"

set fp [open "BV.txt" "w"]
puts $fp $BV
close $fp
