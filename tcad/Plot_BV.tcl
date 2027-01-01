# Uses IdVd data to compute BV.

load_library extract
lib::SetInfoDef 1

# Load IdVd.
load_file BV.plt -name BV

set Vds [get_variable_data "drain InnerVoltage" -dataset BV]
set Ids [get_variable_data "drain TotalCurrent" -dataset BV]

# Extract BV.
# Find Vd where Id=1e-9.
ext::ExtractBVi -out BV -v $Vds -i $Ids -io 1e-9
echo "BV is [format %.3f $BV]"

# Write to file.
set fp [open "BV.txt" "w"]
puts $fp $BV
close $fp
