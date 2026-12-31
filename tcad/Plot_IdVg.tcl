load_library extract
lib::SetInfoDef 1

load_file IdVg.plt -name IdVg

set Vgs [get_variable_data "gate OuterVoltage" -dataset IdVg]
set Ids [get_variable_data "drain TotalCurrent" -dataset IdVg]

# Extract Rsp.
ext::ExtractValue -out Ion -x $Vgs -y $Vgs -xo 5
echo "Current at Vg=5 is [format %.3f $Ion]"

# Extract Vth.
ext::ExtractVti -out Vth -v $Vgs -i $Ids -io 1e-6
echo "Vth is [format %.3f $Vth]"
