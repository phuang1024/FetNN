## Tool: Sentaurus Device 
## Characteristics: IdVd
## Dependency: Should be run after the process simulation of NMOS device
#setdep @node|DevMesh@


## Input and Output Files
File {
	grid      = "n@node|DevMesh@_final_fps.tdr"
	current   = "@plot@"
	output    = "@log@"
	plot      = "@tdrdat@"
	parameter = "@parameter@"
}

## Electrical contacts
Electrode {
	{ Name="drain"     Voltage= 0.0 }	
	{ Name="source"    Voltage= 0.0 }		
	{ Name="gate"      Voltage= 0.0 }
	{ Name="substrate" Voltage= 0.0 }
}


Thermode{
	{ Name="source"    Temperature= 300.0 SurfaceResistance= @ThermalR@ } 
	{ Name="drain"     Temperature= 300.0 SurfaceResistance= @ThermalR@ } 
	{ Name="gate"      Temperature= 300.0 SurfaceResistance= @ThermalR@ }
	{ Name="substrate" Temperature= 300.0 SurfaceResistance= @ThermalR@ }
}

## Physics models
Physics {
	AreaFactor= 15.0
	Fermi
	Thermodynamic
}
Physics (Material= "Silicon") {		
	Mobility (
	Enormal (IALMob(AutoOrientation))	
	HighFieldSaturation	
	)
	Recombination(
	SRH( DopingDependence TempDependence)	
	Auger	
	Avalanche
	)
	EffectiveIntrinsicDensity(OldSlotboom)	  
}


Physics (MaterialInterface="Oxide/Silicon") {
	Traps(  Conc= 5e8
	EnergyMid= 0 
	Acceptor		
	BondConc= 5e12				
	ActEnergy= 0.2
	)
}

Plot{
	eDensity hDensity
	TotalCurrent/Vector eCurrent/Vector hCurrent/Vector
	eMobility hMobility
	eVelocity hVelocity
	eQuasiFermi hQuasiFermi 
	Temperature
	eTemperature  hTemperature
	ElectricField/Vector Potential SpaceCharge
	Doping DonorConcentration AcceptorConcentration
	SRH Auger Band2Band  
	AvalancheGeneration eAvalancheGeneration hAvalancheGeneration
	eGradQuasiFermi/Vector hGradQuasiFermi/Vector
	eEparallel hEparallel eENormal hENormal
	BandGapNarrowing
}

Math {
	Extrapolate
	Notdamped= 50
	Iterations= 12		
	Digits= 6    
	ErrRef(electron)= 1.0e10
	ErrRef(hole)= 1.0e10
	RHSmin=1e-20
	## For Multi-threading
	Number_of_threads= 4
	ExitOnFailure
	RefDens_eGradQuasiFermi_EParallelToInterface= 1.0e8
	RefDens_hGradQuasiFermi_EParallelToInterface= 1.0e8 					
}

Solve {
	*- Initial Solution
	Poisson
	Coupled(Iterations=100 LineSearchDamping=1e-4){ Poisson Electron } 
	Coupled { Poisson Electron Hole }  
	
	*- Vg sweep
	Quasistationary( 
	InitialStep= 1e-4 MinStep= 1e-5 MaxStep= 1.0
	Increment= 1.5 Decrement= 2.0
	Goal { Name="gate" Voltage= @Vg@ } 	      	      
	){ Coupled { Poisson Electron Hole Temperature }    } 
	
	NewCurrentPrefix="IdVd_" 	
	*- Vd sweep
	Quasistationary( 
	InitialStep= 1e-6 MinStep= 1e-12 MaxStep= 0.1
	Increment= 1.5 Decrement= 2.0
	Goal { Name="drain" Voltage= 30.0 } 	      
	){ Coupled { Poisson Electron Hole Temperature } 
		CurrentPlot( Time=(Range=(0 1) Intervals= 80 )  )
	}
	
}



