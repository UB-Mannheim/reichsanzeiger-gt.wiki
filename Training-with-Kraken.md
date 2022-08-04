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
stage 7/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:43:56 val_accuracy: 0.99384  early_stopping: 0/20 0.99384
stage 8/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:45:51 val_accuracy: 0.99350  early_stopping: 1/20 0.99384
stage 9/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:48:58 val_accuracy: 0.99401  early_stopping: 0/20 0.99401
stage 10/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:45:43 val_accuracy: 0.99418  early_stopping: 0/20 0.99418
stage 11/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:47:38 val_accuracy: 0.99412  early_stopping: 1/20 0.99418
stage 12/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:48:13 val_accuracy: 0.99428  early_stopping: 0/20 0.99428
stage 13/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:47:36 val_accuracy: 0.99447  early_stopping: 0/20 0.99447
stage 14/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:46:19 val_accuracy: 0.99438  early_stopping: 1/20 0.99447
stage 15/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:46:26 val_accuracy: 0.99412  early_stopping: 2/20 0.99447
stage 16/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:46:33 val_accuracy: 0.99418  early_stopping: 3/20 0.99447
stage 17/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:46:43 val_accuracy: 0.99435  early_stopping: 4/20 0.99447
stage 18/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:47:18 val_accuracy: 0.99449  early_stopping: 0/20 0.99449
stage 19/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:48:08 val_accuracy: 0.99440  early_stopping: 1/20 0.99449
stage 20/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:49:39 val_accuracy: 0.99439  early_stopping: 2/20 0.99449
stage 21/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:49:16 val_accuracy: 0.99391  early_stopping: 3/20 0.99449
stage 22/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:51:00 val_accuracy: 0.99452  early_stopping: 0/20 0.99452
stage 23/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:46:42 val_accuracy: 0.99457  early_stopping: 0/20 0.99457
stage 24/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:49:48 val_accuracy: 0.99454  early_stopping: 1/20 0.99457
stage 25/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:47:01 val_accuracy: 0.99456  early_stopping: 2/20 0.99457
stage 26/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:49:00 val_accuracy: 0.99457  early_stopping: 3/20 0.99457
stage 27/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:49:07 val_accuracy: 0.99455  early_stopping: 4/20 0.99457
stage 28/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:45:25 val_accuracy: 0.99454  early_stopping: 5/20 0.99457
stage 29/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:46:10 val_accuracy: 0.99452  early_stopping: 6/20 0.99457
stage 30/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:43:23 val_accuracy: 0.99451  early_stopping: 7/20 0.99457
stage 31/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:46:14 val_accuracy: 0.99451  early_stopping: 8/20 0.99457
stage 32/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:43:55 val_accuracy: 0.99414  early_stopping: 9/20 0.99457
stage 33/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:44:00 val_accuracy: 0.99421  early_stopping: 10/20 0.99457
stage 34/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:46:18 val_accuracy: 0.99445  early_stopping: 11/20 0.99457
stage 35/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:46:23 val_accuracy: 0.99462  early_stopping: 0/20 0.99462
stage 36/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:45:03 val_accuracy: 0.99451  early_stopping: 1/20 0.99462
stage 37/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:45:47 val_accuracy: 0.99465  early_stopping: 0/20 0.99465
stage 38/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:46:04 val_accuracy: 0.99434  early_stopping: 1/20 0.99465
stage 39/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 4:09:08 val_accuracy: 0.99475  early_stopping: 0/20 0.99475
stage 40/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 4:27:32 val_accuracy: 0.99452  early_stopping: 1/20 0.99475
stage 41/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 4:29:14 val_accuracy: 0.99467  early_stopping: 2/20 0.99475
stage 42/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 4:34:33 val_accuracy: 0.99443  early_stopping: 3/20 0.99475
stage 43/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 4:32:01 val_accuracy: 0.99440  early_stopping: 4/20 0.99475
stage 44/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 4:32:18 val_accuracy: 0.99456  early_stopping: 5/20 0.99475
stage 45/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 4:28:03 val_accuracy: 0.99451  early_stopping: 6/20 0.99475
stage 46/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 4:31:40 val_accuracy: 0.99458  early_stopping: 7/20 0.99475
stage 47/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 4:30:43 val_accuracy: 0.99451  early_stopping: 8/20 0.99475
stage 48/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 4:29:44 val_accuracy: 0.99449  early_stopping: 9/20 0.99475
stage 49/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 4:25:38 val_accuracy: 0.99438  early_stopping: 10/20 0.99475
stage 50/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:53:59 val_accuracy: 0.99444  early_stopping: 11/20 0.99475
stage 51/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:41:55 val_accuracy: 0.99451  early_stopping: 12/20 0.99475
stage 52/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 68252/68252 0:00:00 3:43:19 val_accuracy: 0.99443  early_stopping: 13/20 0.99475
stage 53/∞ ━━━━━━━━━━━━━╺━━━━━━━━━━━━━━━━━━━━━━━━━━ 22301/68252 2:33:28 1:14:13 val_accuracy: 0.99443  early_stopping: 13/20 0.99475
Moving best model reichsanzeiger_39.mlmodel (0.994745135307312) to reichsanzeiger_best.mlmodel

real    12594m58.080s
user    18209m25.680s
sys     21337m20.030s
```

Stage 0 took much more time. During that stage the training for `digi-gt` was still running on the same server.
The server was also busy with other OCR tasks during some of the other stages which can explain the variations of their durations.