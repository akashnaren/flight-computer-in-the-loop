# Models

`models/global_std.py` is the Global STD baseline (tolerances 3 and 5). `models/iqr.py` is the causal IQR fence. `models/forecaster.py` is the small causal TCN. `models/telemanom.py` runs the published Telemanom-ESA LSTM. Training and inference are separate functions. Isolation forest is a published lightweight baseline and is not fitted here.
