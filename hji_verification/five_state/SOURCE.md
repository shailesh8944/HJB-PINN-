# Published 35-degree KCS Nomoto case

## Selected source

E. Lotovskyi, B. M. Guerreiro Ramos, M. A. Ferreira Reis, and A. P. Teixeira,
"Evaluation of the first-order Nomoto model application for collision risk
assessment in head-on encounter," *Innovations in Maritime Technology and
Engineering*, 2026, DOI: 10.1201/9781003795490-16.

The paper applies first-order Nomoto dynamics to KCS, samples rudder angles
from -35 to +35 degrees, and compares the KCS response at a constant 35-degree
port rudder and 24 kn with SIMMAN 2020 turning-circle results.

The Nomoto-I coefficients come from the paper's published container-ship
regressions rather than a direct least-squares fit to the KCS C35 time series.
The 35-degree use and its validation are published; the model remains a
first-order approximation whose measured discrepancies are listed below.

## Reproducible derivation

The paper's Figures 2(a) and 3(a) give the container-ship regressions

```
Ar/(K' Lpp d) = 0.7634 Ar/(Lpp d)
T' = 1.405 K'.
```

Thus `K'=1/0.7634` and `T'=1.405 K'`. Its Equation (5) gives

```
T' = T U/Lpp
K' = K Lpp/U.
```

Using `Lpp=230 m` and `U=24 kn=12.3466667 m/s` produces

```
K' = 1.3099292638
T' = 1.8404506157
K  = 0.0703185216 1/s
T  = 34.2848521817 s
Tbar = T K radians(35) = 1.4727106415.
```

## Accuracy reported at 35 degrees

Against SIMMAN KCS turning-circle values, the paper reports Nomoto-I relative
errors of 12.801% for advance, 0.941% for transfer, 15.153% for tactical
diameter, and 32.043% for turning diameter. This is a published, reproducible
simple-dynamics benchmark with quantified differences from full KCS behavior.

SIMMAN 2014 and SIMMAN 2020 independently define KCS 35-degree turning-circle
benchmark cases. SIMMAN 2014 requires port and starboard tests, while SIMMAN
2020 specifies the real geometric 35-degree rudder angle.

## Independent check against published +/-35-degree traces

The identification workflow in `identification/fit_nomoto_35.py` digitizes six
full-scale-equivalent yaw-rate and speed traces from Figures 8 and 9 of Yun,
Choi & Kim (2021), DOI `10.3744/SNAK.2021.58.6.415`. The data comprise three
KCS model scales in both +35-degree starboard and -35-degree port turns.

Fitting

```
T r_dot + r = K (U/24 kn) delta
```

to all six curves gives

```
K = 0.07001767 1/s
T = 33.91559 s
RMSE = 0.16167 deg/s.
```

Leave-one-curve-out ranges are `K=0.0697416...0.0702808 1/s` and
`T=33.0671...34.8786 s`. The identified values differ from the selected
published Nomoto-I pair by -0.43% in K and -1.08% in T. This independent
agreement is the reason the code retains the exact published Nomoto-I values.

If speed is incorrectly held at 24 kn while fitting the complete turning
circle, the effective fit becomes `K=0.0368513 1/s`, `T=8.72593 s`. Those
numbers absorb the measured speed loss from about 24 kn to about 10 kn and are
not physical 24-kn steering indices.
