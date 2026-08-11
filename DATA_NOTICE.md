# Notice on redistributed data

The two CSV files in `data/` are **third-party datasets**, redistributed here
unmodified so that the results in the accompanying paper can be reproduced with
a single command. They are not our data, they are not covered by this
repository's MIT licence, and they should be cited to their original
depositors — not to this repository or to our paper.

## `data/predictive-maintenance-dataset.csv`

Elevator door IoT sensor data (door ball-bearing revolutions, ambient humidity,
vibration) sampled at 4 Hz.

> Axenie, C. and Bortoli, S. *Predictive maintenance dataset.* Zenodo, 7 February 2020.
> https://doi.org/10.5281/zenodo.3653909

Deposited as **Open Access**. The Zenodo licence field reads "Other (Open)" with
the note "No further description", so no standard redistribution licence is
attached. The depositors additionally mirror the file publicly at
[omlstreaming/grc-datasets-pred-maintenance](https://github.com/omlstreaming/grc-datasets-pred-maintenance).
We redistribute it here in good faith for research reproducibility, with
attribution. **If the depositors would prefer it removed, open an issue and we
will replace it with a download script immediately.**

## `data/measures.csv`

Real-world IIoT time series for predictive maintenance of metalworking fluids
(pH, conductivity, concentration, temperature) at 5-minute intervals, from the
SmarTaladrine project.

> Cambra, C., Movilla, F., de Miguel, F., Urda, D., Velasco, N. and Herrero, Á.
> *A real-world IIoT dataset for predictive maintenance of metalworking fluids.*
> Data in Brief, 2025. https://doi.org/10.71486/w044-c137
>
> Deposited at the Institutional Repository of the University of Burgos:
> https://hdl.handle.net/10259/10492

Licensed **CC BY-NC 4.0** — attribution required, non-commercial use only.
Redistribution here is attributed and non-commercial. **Anyone reusing this file
is bound by the NC term**, which the MIT licence on our code does not override.

## Labels are ours, and are synthetic

Neither dataset ships run-to-failure labels. The RUL targets used in our
experiments are generated synthetically from an exponential decay curve (see the
README and the paper's methods section). They are not part of either original
dataset and carry no claim about real degradation in the recorded equipment.
