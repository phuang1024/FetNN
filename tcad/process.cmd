## ------------------------------------------------------------------------
## Sentaurus TCAD SolvNet Application Note Project
## LDMOS 2-D Process Simulation
## --------------------------------------------------------------------
## UCS Coordinate system
math coord.ucs
## --------------------------------------------------------------------
## Global mesh settings and mesh in newly generated layers
## --------------------------------------------------------------------
grid set.min.normal.size= @<pmesh *0.01>@ set.normal.growth.ratio.2d= 1.8
## Silicon interface refinement
refinebox interface.materials= { Silicon } 
mgoals accuracy= 1.0e-5 resolution= 0.2
pdbSet Grid Adaptive 1
## Switch OFF default adaptive field settings
pdbSet Grid AdaptiveField Refine.Abs.Error 1e30
pdbSet Grid AdaptiveField Refine.Rel.Error 1e30
pdbSet Grid AdaptiveField Refine.Target.Length 1e30
##--adaptive mesh box
## For Boron ; Bulk refinements for Adaptive meshing
## max.dose.error < Min_Dose/100
## rel.error can range from 0.5 (fine) to 1.0 (coarse)
## refine.min.edge= stdev.min * rel.error/4.0
## To get stdev.min use [lindex [implant species energy= val dose= val get.moments] 5]
 
refinebox name= Global_Boron adaptive Silicon \
	refine.min.edge= "@<pmesh * 0.02>@ @<pmesh * 0.03>@ @<pmesh * 0.03>@" \
	refine.max.edge= "@<pmesh * 1.0>@ @< pmesh * 0.3>@ @< pmesh *  0.3>@" \
	abs.error=       "Boron= 1e13" \
	rel.error=       "Boron= 0.5" \
	max.dose.error=  "Boron= 4.0e11"

refinebox name= Global_Phosphorus adaptive Silicon \
	refine.min.edge= "@<pmesh * 0.02>@ @<pmesh * 0.03>@ @<pmesh * 0.03>@" \
	refine.max.edge= "@<pmesh * 1.0>@ @< pmesh * 0.3>@ @< pmesh *  0.3>@" \
	abs.error=       "Phosphorus= 1e13" \
	rel.error=       "Phosphorus= 0.5" \
	max.dose.error=  "Phosphorus= 1e11"

refinebox name= Global_Arsenic adaptive Silicon \
	refine.min.edge= "@<pmesh * 0.02>@ @<pmesh * 0.03>@ @<pmesh * 0.03>@" \
	refine.max.edge= "@<pmesh * 1.0>@ @< pmesh * 0.3>@ @< pmesh *  0.3>@" \
	abs.error=       "Arsenic= 1e13" \
	rel.error=       "Arsenic= 0.5" \
	max.dose.error=  "Arsenic= 1e10"
	
## Refinement based on NetActive profile 
refinebox name= Global_NetActive \
	  refine.max.edge= "1.0 0.5 0.5" refine.min.edge= "@<pmesh * 0.02>@ @<pmesh * 0.03>@ @<pmesh * 0.03>@" \
	  refine.fields= { NetActive } def.max.asinhdiff= 0.25 adaptive Silicon 	   
	
## ------------------------------------------------------------------
## To save intermediate TDR files when debug is set to 1
fset debug 1
pdbSet InfoDefault $debug
fset plotNo 0
## ------------------------------------------------------------------
## Using Advanced Calibration models
## AdvancedPowerDeviceMode to speedup simulation (should not be used for dopants with high concentration)
sde off
AdvancedCalibration
AdvancedPowerDeviceMode
## -------------------------------------------------------------------------
## Geometric Parameter Definitions..
fset angle 87.0

fset Ymax 8.00
fset Lb 0.50
fset Lch @Lch@
fset Ls [expr ($Ymax/2.00) - $Lb - $Lch]
fset Lacc @Lacc@
fset Lhsti @< Lsti/2.0 >@
fset Ld [expr ($Ymax/2.00) - $Lacc - (2.00 * $Lhsti)]

fset Xmax 5.00
fset tox @tox@
fset tsti @tsti@
## -------------------------------------------------------------
## Mask definitions
## -------------------------------------------------------------
mask name= NWELL left= [expr ($Ymax/2.00)] right= $Ymax
mask name= POLY left= [expr $Ls + $Lb] right= [expr ($Ymax/2.0) + $Lacc + $Lhsti ] negative
mask name= PBODY left= 0.0 right= $Lb
mask name= STI left= [expr $Ymax/2.00 + $Lacc] right= [expr $Ymax - $Ld] negative
mask name= NPLUS segments= "$Lb [expr $Ls + $Lb] [expr $Ymax - $Ld] $Ymax"
mask name= CONTACTS segments= "0.0 [expr $Lb/2.0] [expr $Lb/2.0 + $Ls] [expr $Lb + $Ls - 0.5] [expr $Ymax - $Ld] $Ymax" 
## -------------------------------------------------------------
## Line definitions
## -------------------------------------------------------------
## x-lines (vertical direction)
line x location= 0.0 tag= top
line x location= $tsti tag= xsti
line x location= $Xmax/2.0 tag= xmiddle  
line x location= $Xmax tag= bottom

## y-lines
line y location= 0.0<um>    tag= left
line y location= $Lb   tag= pbodyedge
line y location= [expr $Lb + $Ls]     tag= sourceedge
line y location= $Ymax/2.0     tag= middle
line y location= [expr $Ymax/2.0 + $Lacc]     tag= stie1
line y location= [expr $Ymax - $Ld]     tag= stie1
line y location= $Ymax    tag= right

## Substrate definition and initialization
region Silicon xlo= top xhi= bottom ylo= left yhi= right substrate
init Silicon field= Boron concentration= @psubD@ wafer.orient=100

## NWell Implantation and Annealing
photo mask= NWELL thickness= 5.0<um>
implant Phosphorus energy= 300<keV> dose= @nwellD@ tilt= 7 rotation= 25
strip resist
## Annealing step
temp_ramp name= ramp_nwell time= 40.0<min> temp= 700.0<C> t.final= 1100.0<C>
temp_ramp name= ramp_nwell time= 40.0<min> temp= 1100.0<C> t.final= 1100.0<C>
temp_ramp name= ramp_nwell time= 60.0<min> temp= 1100.0<C> t.final= 1100.0<C>
temp_ramp name= ramp_nwell time= 40.0<min> temp= 1100.0<C> t.final= 700.0<C>
diffuse temp_ramp= ramp_nwell init= 0.1<min>
  
## Save TDR file in debug mode
if {$debug} {incr plotNo; struct tdr= n@node@_${plotNo}}

## STI 
deposit oxide thickness= 0.05<um> isotropic
deposit nitride thickness= 0.2<um> isotropic
etch nitride mask= STI thickness= 0.21<um> anisotropic
etch oxide thickness= 0.075<um> anisotropic
etch Silicon thickness= $tsti<um> trapezoidal angle= 80
strip nitride
strip oxide
deposit oxide coord= 0.0 fill

## Save TDR file in debug mode
if {$debug} {incr plotNo; struct tdr= n@node@_${plotNo}}

## Trap dependent Oxidation
pdbSet Oxide_Silicon N2O TrapDependent 1
pdbSet Oxide_Silicon O2 TrapDependent 1

pdbSet Oxide_Silicon O2 TrapList {Nitrogen Fluorine}
pdbSet Oxide_Silicon Nitrogen BoundaryCondition Trap

gas_flow name= GasFlowGox flows = {H2O=0.5 O2=0.5 H2=0.2 N2O= 1.0 N2= 1.0}
temp_ramp name= TempRampGox temperature=1000<C> time=10<min> gas_flow= GasFlowGox
diffuse temp_ramp= TempRampGox


select z= "N2O" name= "eTrappedCharge" store

## Save N20 and add back into simulation structure for degradation simulations
struct tdr= n@node@_N2O

## Save TDR file in debug mode
if {$debug} {incr plotNo; struct tdr= n@node@_${plotNo}}

## PolySilicon Deposition
deposit PolySilicon mask= POLY thickness= 0.5 anisotropic

## Low dose N implant
photo mask= NPLUS thickness= 0.5 
implant Phosphorus dose= 1e13 energy= 80<keV> tilt= 0 rotation= 0 
strip resist
## Annealing step
temp_ramp name= ramp_lownwell time= 20.0<min> temp= 700.0<C> t.final= 950.0<C>
temp_ramp name= ramp_lownwell time= 10.0<min> temp= 950.0<C> t.final= 950.0<C>
temp_ramp name= ramp_lownwell time= 20.0<min> temp= 950.0<C> t.final= 700.0<C>
diffuse temp_ramp= ramp_lownwell init= 0.1<min>

deposit Oxide thickness= 0.2 isotropic
if {$debug} {incr plotNo; struct tdr= n@node@_${plotNo}}
etch Oxide thickness= 0.2*1.4 anisotropic 

## Save TDR file in debug mode
if {$debug} {incr plotNo; struct tdr= n@node@_${plotNo}}

## Reset APDM for high dose implantation steps
AdvancedPowerDeviceModeReset
## N+ Source/Drain Implant
photo mask= NPLUS thickness= 0.5
implant Arsenic    dose= @nsD@ energy= 80<keV>  tilt= 0 rotation= 0  
strip resist
## Body contact implant
photo mask= PBODY thickness= 0.5
implant Boron dose= @pbD@ energy= 80
strip resist

## Annealing step
temp_ramp name= nplusdrv temp= 700<C> t.final= 1050<C> \
  time= 0.25<min> 
temp_ramp name= nplusdrv temp= 1050<C> t.final= 1050<C> \
  time= 1.0<min>  
temp_ramp name= nplusdrv temp= 1050<C> t.final= 700<C> \
 time= 0.42<min> 
diffuse temp_ramp= nplusdrv delT= 50.0 init= 0.1

## Load N20 for degradation simulations
load tdr= n@node@_N2O species= { eTrappedCharge } actions= { replace }


## LDMOS device after process simulation
struct tdr= n@node@_before_mesh

## End of Process Simulation of LDMOS device
