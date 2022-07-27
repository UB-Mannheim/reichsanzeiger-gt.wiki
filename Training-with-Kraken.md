## Training Kraken

Trained models are available from https://ub-backup.bib.uni-mannheim.de/~stweil/tesstrain/kraken/reichsanzeiger-gt/.

The training is based on an existing model, see https://github.com/UB-Mannheim/digi-gt/wiki/Training.

```
(venv3.9) ~/src/github/UB-Mannheim/reichsanzeiger-gt$ time nice ketos train -f page -i ../digi-gt/luther_17.mlmodel -o reichsanzeiger -d cuda:0 --lag 20 -r 0.0001 -B 1 -w 0 --resize add */*.xml
WARNING:root:Torch version 1.12.0+cu113 has not been tested with coremltools. You may run into unexpected errors. Torch 1.10.2 is the most recent version that has been tested.
[07/26/22 16:25:46] WARNING  Text line "" is empty after transformations                                                                                                                                  train.py:351
                    WARNING  Text line "" is empty after transformations                                                                                                                                  train.py:351
                    WARNING  Text line "" is empty after transformations                                                                                                                                  train.py:351
[07/26/22 16:25:47] WARNING  Text line "" is empty after transformations                                                                                                                                  train.py:351
[07/26/22 16:25:48] WARNING  Text line "" is empty after transformations                                                                                                                                  train.py:351
[07/26/22 16:25:49] WARNING  Text line "" is empty after transformations                                                                                                                                  train.py:351
[07/26/22 16:25:50] WARNING  Text line " " is empty after transformations                                                                                                                                 train.py:351
Trainer already configured with model summary callbacks: [<class 'pytorch_lightning.callbacks.rich_model_summary.RichModelSummary'>]. Skipping setting a default `ModelSummary` callback.
GPU available: True, used: True
TPU available: False, using: 0 TPU cores
IPU available: False, using: 0 IPUs
HPU available: False, using: 0 HPUs
`Trainer(val_check_interval=1.0)` was configured so validation will run at the end of the training epoch..
LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
┏━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━┓
┃    ┃ Name      ┃ Type                     ┃ Params ┃
┡━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━┩
│ 0  │ net       │ MultiParamSequential     │  4.1 M │
│ 1  │ net.C_0   │ ActConv2D                │  1.3 K │
│ 2  │ net.Do_1  │ Dropout                  │      0 │
│ 3  │ net.Mp_2  │ MaxPool                  │      0 │
│ 4  │ net.C_3   │ ActConv2D                │ 40.0 K │
│ 5  │ net.Do_4  │ Dropout                  │      0 │
│ 6  │ net.Mp_5  │ MaxPool                  │      0 │
│ 7  │ net.C_6   │ ActConv2D                │ 55.4 K │
│ 8  │ net.Do_7  │ Dropout                  │      0 │
│ 9  │ net.Mp_8  │ MaxPool                  │      0 │
│ 10 │ net.C_9   │ ActConv2D                │  110 K │
│ 11 │ net.Do_10 │ Dropout                  │      0 │
│ 12 │ net.S_11  │ Reshape                  │      0 │
│ 13 │ net.L_12  │ TransposedSummarizingRNN │  1.9 M │
│ 14 │ net.Do_13 │ Dropout                  │      0 │
│ 15 │ net.L_14  │ TransposedSummarizingRNN │  963 K │
│ 16 │ net.Do_15 │ Dropout                  │      0 │
│ 17 │ net.L_16  │ TransposedSummarizingRNN │  963 K │
│ 18 │ net.Do_17 │ Dropout                  │      0 │
│ 19 │ net.O_18  │ LinSoftmax               │ 99.0 K │
└────┴───────────┴──────────────────────────┴────────┘
Trainable params: 4.1 M                                                                                                                                                                                               
Non-trainable params: 0                                                                                                                                                                                               
Total params: 4.1 M                                                                                                                                                                                                   
Total estimated model params size (MB): 16                                                                                                                                                                            
stage 0/∞  ╸━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 897/68252 4:27:41 0:03:33  early_stopping: 0/20 -inf
stage 0/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 4:27:07 val_accuracy: 0.99034  early_stopping: 0/20 0.99034
stage 1/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:47:47 val_accuracy: 0.99192  early_stopping: 0/20 0.99192
stage 2/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:45:30 val_accuracy: 0.99279  early_stopping: 0/20 0.99279
stage 3/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:46:36 val_accuracy: 0.99312  early_stopping: 0/20 0.99312
stage 4/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:47:43 val_accuracy: 0.99337  early_stopping: 0/20 0.99337
stage 5/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:44:17 val_accuracy: 0.99345  early_stopping: 0/20 0.99345
stage 6/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:50:53 val_accuracy: 0.99381  early_stopping: 0/20 0.99381
stage 7/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 378/68252 3:41:06 0:01:13 val_accuracy: 0.99381  early_stopping: 0/20 0.99381
```

Stage 0 took much more time. During that stage the training for `digi-gt` was still running on the same server.
The server was also busy with other OCR tasks during some of the other stages which can explain the variations of their durations.