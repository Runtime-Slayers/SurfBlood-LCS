# OUT-59 BOM, Clearance & Validation Audit

| ID     | Assembly                                  | Valid   | PrimaryMetric                    | Models                                |
|:-------|:------------------------------------------|:--------|:---------------------------------|:--------------------------------------|
| CAD-01 | Helical ABF Microrobot (native µm)        | True    | Vol=107.28 µm³ | CR@12µm=0.417   | cad01_abf_default.{stl,glb}           |
| CAD-02 | Murray's-Law Bifurcation Chip & PDMS Mold | True    | Fluid=72.86 µL | MoldErr=0.0e+00 | cad02_bifurcation_*_{fluid}.{stl,glb} |
| CAD-03 | Extruded DRIVE Retinal Capillary Phantom  | True    | Vol=46.67 µL | Comp=1            | cad03_drive_phantom_*.{stl,glb}       |
| CAD-04 | 8-Coil OctoMag-Style Rig + Helmholtz Mode | True    | Overlaps=0 | MinROI=40.0 mm      | cad04_coil_rig_full.{stl,glb}         |
| CAD-05 | Coil-Frame Structural/Thermal FEM         | False   | SF=146.2× | T_30%=52.4°C         | cad05_freecad_fem_macro.py            |
