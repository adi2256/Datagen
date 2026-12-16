| arm                                           |   leave-L1-out |   leave-L2-out |   leave-L3-out |   leave-L4-out |   leave-L5-out |   leave-L6-out |   LOLO mean |   time-block |
|:----------------------------------------------|---------------:|---------------:|---------------:|---------------:|---------------:|---------------:|------------:|-------------:|
| real only [baseline features]                 |           44.9 |           95.6 |           94.3 |           87.6 |           67.7 |           70.2 |        76.7 |         70.7 |
| real only [response features]                 |           76.6 |           96.2 |           99.9 |           97.9 |           99.2 |           94   |        94   |         95.7 |
| real only                                     |           75.6 |           98.3 |          100   |           99.5 |           98.9 |           90.7 |        93.9 |         97.3 |
| real + conventional aug                       |           77   |           97.7 |          100   |           99.7 |           99.2 |           86.4 |        93.3 |         95.5 |
| real + C3A counterfactual (drift+ventilation) |           78.7 |           99.1 |           99.9 |           98.8 |           99.3 |           94.4 |        95   |         92.3 |
| real + C3A counterfactual (drift only)        |           79.3 |           99.3 |          100   |           98.8 |           99.2 |           93.9 |        95.1 |         93.8 |
| real + C3A counterfactual (ventilation only)  |           75.7 |           97.6 |          100   |           99.7 |           98.3 |           72.6 |        90.6 |         88.5 |
