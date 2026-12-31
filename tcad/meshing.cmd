#setdep @node|LDMOSprocess@
## ------------------------------------------------------------------------------
## Meshing for Device Simulation
## ------------------------------------------------------------------------------
## Initialize with the TDR file from the process simulation 
init tdr= n@node|LDMOSprocess@_before_mesh
pdbSet InfoDefault 1

## Clear all the lines and refineboxes defined earlier for the process simulation
## ------------------------------------------------------------------------------
refinebox clear
line clear

## Device Simulation Mesh Settings
pdbSet Grid SnMesh DelaunayType boxmethod
pdbSet Grid AdaptiveField Refine.Abs.Error     1e37
pdbSet Grid AdaptiveField Refine.Rel.Error     1e10
pdbSet Grid AdaptiveField Refine.Target.Length 100.0
## ----------------------------------------------------
## Contacts definition 
contact name= "gate" region= PolySilicon_1 replace
contact name= "drain" box Silicon \
        xlo= -0.05 xhi= 0.05 ylo= [expr $Ymax - 2.0] yhi= $Ymax 
contact name= "source" box Silicon \
	xlo= -0.05 xhi= 0.05 ylo= 0.8 yhi= 1.4
	
contact name= "substrate" box Silicon \
	xlo= -0.05 xhi= 0.05 ylo= 0.1 yhi= 0.3	
##---------------------------------------------------
	
refinebox name= Global \
	  refine.max.edge= "1.0 0.5 0.5" refine.min.edge= "@<dmesh * 0.1>@ @<dmesh * 0.3>@ @<dmesh * 0.3>@" \
	  refine.fields= { NetActive } def.max.asinhdiff= 0.38 adaptive Silicon 	   

refinebox name= topref \
	  refine.max.edge= "0.3 0.2 0.2" refine.min.edge= "@<dmesh * 0.01>@ @<dmesh * 0.02>@ @<dmesh * 0.02>@" \
	  refine.fields= { NetActive } def.max.asinhdiff= 0.2 adaptive Silicon min= "0.0 0.0" max= "2.9 $Ymax"

## Very fine meshing is required at Si/SiO2 interface to model degradation kinetics accurately	  
refinebox name= Ref_channel min.normal.size= @<dmesh * 0.0005>@ normal.growth.ratio= 1.5 \
          interface.materials= { Silicon } \
	  min= "0.0 [expr $Lb+$Ls]" max= "0.1 [expr $Ymax/2.0]"
	  
refinebox name= Ref_sti min.normal.size= @<dmesh * 0.001>@ normal.growth.ratio= 1.5 \
          interface.materials= { Silicon }
	  	  
    
## ----------------------------------------------------
grid remesh


## Save TDR for device simulation
struct tdr= n@node@_final !Gas

## End of re-meshing for Sentaurus Device Simulation  
