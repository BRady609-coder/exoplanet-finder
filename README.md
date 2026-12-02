\# Kepler: planet or false alarm



Tell a confirmed planet from a false positive using measurements of the brightness dip, not the Kepler pipeline's own verdict.



The public cumulative table has 9,564 dips. Candidates are dropped, because a candidate may still be a planet. That leaves 7,144 labelled rows: 2,303 confirmed and 4,841 false positives.



\## Result



Judged on 1,429 rows the model did not see during training. Confirmed planets are 32% of the labelled rows, so always saying "false positive" is right 68% of the time and finds nothing.



| Model | Right | Planets caught | False alarms called planets |

|---|---:|---:|---:|

| Always say false positive | 68% | 0 of 461 | 0 |

| Logistic regression | 83% | 330 of 461 | 113 |

| Random forest | 92% | 400 of 461 | 49 |



Of the 449 rows the forest called a planet, 400 were confirmed. It missed 61.



\## What was left out



Four false-positive flags, the pipeline's own call, and `koi\_score` are not used. A centroid-offset flag and a contamination flag were false positives in every labelled row. A model using only those flags is copying the answer.



The features are orbital period, transit duration, dip depth, planet radius, equilibrium temperature, insolation, signal-to-noise, impact parameter, and the star's temperature, gravity, radius, and brightness. About 4% of those cells are blank. Blanks are filled with the training median, not zero.



The forest relied most on signal-to-noise (17%), planet radius (17%), orbital period (11%), and impact parameter (11%).



\## Data



NASA Kepler Objects of Interest, cumulative table. The raw file is not in this repo. This copy is the public table mirrored at `JamesMcGuigan/dataset-kepler`.



```bat

mkdir data\\raw

curl -L -o data\\raw\\koi.csv "https://raw.githubusercontent.com/JamesMcGuigan/dataset-kepler/master/data/kepler\_koi.csv"

