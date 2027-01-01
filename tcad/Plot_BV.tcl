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
if {$BV == 0} {
    echo "ExtractBVi failed, using max voltage."
    ext::ExtractBVv -out BV -v $Vds -i $Ids -sign +1
}
echo "BV is [format %.3f $BV]"

# Write to file.
set fp [open "BV.txt" "w"]
puts $fp $BV
close $fp


# Save some images of TDR.
set tdr_file [load_file "BV.tdr"]
set plt [create_plot -dataset $tdr_file]

# Doping.
set_field_prop -plot $plt -geom $tdr_file DopingConcentration -show_bands
export_view "Doping.jpg" -plots $plt -resolution 1200x800 -format JPEG -overwrite

# Voltage.
set_field_prop -plot $plt -geom $tdr_file DopingConcentration -hide_bands
set_field_prop -plot $plt -geom $tdr_file ElectrostaticPotential -show_bands
export_view "BVVoltage.jpg" -plots $plt -resolution 1200x800 -format JPEG -overwrite

# Breakdown.
set_field_prop -plot $plt -geom $tdr_file ElectrostaticPotential -hide_bands
set_field_prop -plot $plt -geom $tdr_file ImpactIonization -show_bands
export_view "BVImpact.jpg" -plots $plt -resolution 1200x800 -format JPEG -overwrite
