# Software and hardware of the study

| Component | Version or setting | Used for |
|---|---|---|
| Workstation | AMD Ryzen 9 5950X, 32 GB RAM, NVIDIA RTX 3080 Ti 12 GB, Windows 11 Pro | training of the sub-models; tests on the two buildings |
| Computing cluster | SLURM scheduler, containers, 125 processor cores per job; EnergyPlus 23.2.0 | simulation of the dataset |
| Python | 3.12.5 | scripts |
| PyTorch | 2.6.0 | training of the sub-models |
| DEAP | 1.4.1 | hyperparameter search |
| Ladybug Tools for Grasshopper | 1.8.45, with honeybee-energy 1.108.7, OpenStudio 3.7.0 and EnergyPlus 23.2.0 | building models and simulations of the tests in Grasshopper |
| Ladybug Tools Python libraries on the workstation | honeybee-energy 1.116.102, ladybug-core 0.44.29, OpenStudio 3.9.0, EnergyPlus 23.2.0 | zone and room simulations outside Rhino |
| ladybug-comfort | 0.18.95, adaptive comfort model with the defaults of ASHRAE Standard 55 | thermal autonomy |
| Rhinoceros and Grasshopper | Rhino 7.37 | tests on the two buildings |
| Wallacei X | 2.6.5 | optimizer (NSGA-II) |
| Predicta | 1.0.14 | conversion, sub-model selection, prediction |
| pythonnet | 3.0.3 | connection of the components to the prediction engine |
| Weather file | `ISR_Tel.Aviv-Bet.Dagan.401790_MSI.epw` | all simulations |

No random seed was set in the training scripts.

The installer files of the plugin create a Python 3.9 environment with PyTorch 2.0.0
(`installer/predicta_environment_cpu.yml`, `…_gpu.yml`). The plugin accepts other Python versions through its
configuration file (`plugin.md`).
