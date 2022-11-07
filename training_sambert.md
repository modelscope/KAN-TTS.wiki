# Sambert training tutorial

[TOC]

## Environment setup
we recommend using [Anaconda](https://www.anaconda.com/) to set up your own python virtual environment.

```bash
# in case of pip install error, change the pip source may help
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# build virtual environment
conda env create -f environment.yaml

# activate virtual environment
conda activate maas
```


## Data processing

We support `mit-style data` and `general data` two data structures. Make sure your data be organized by these structures below.

### mit-style data

```bash
.
├── interval
│   ├── 500001.interval
│   ├── 500002.interval
│   ├── 500003.interval
│   ├── ...
│   └── 600010.interval
├── prosody
│   └── prosody.txt
└── wav
    ├── 500001.wav
    ├── 500002.wav
    ├── ...
    └── 600010.wav
```


### general data

```bash
.
├── txt
│   └── prosody.txt
└── wav
    ├── 1.wav
    ├── 2.wav
    ├── ...
    └── 9000.wav
```

**For quick start**: A demo dataset is available on [DAMO.NLS.KAN-TTS.OpenDataset](https://www.modelscope.cn/datasets/modelscope/DAMO.NLS.KAN-TTS.OpenDataset/summary).

Modify audio config to fit your data, the demo config file: `kantts/configs/audio_config_24k.yaml` 

Run `data_process`, you need to pass a speaker name through  `--speaker`, since our demo dataset is unnamed, you can name it as you like (Paige, Lily... whatever).
```bash
python kantts/preprocess/data_process.py --voice_input_dir YOUR_DATA_PATH --voice_output_dir OUTPUT_DATA_FEATURE_PATH --audio_config AUDIO_CONFIG_PATH --speaker YOUR_SPEKER_NAME
```

Then you get the features for training.

```bash
# mit-style data, training stage
.
├── Script.xml
├── am_train.lst
├── am_valid.lst
├── badlist.txt
├── duration/
├── energy/
├── f0/
├── mel/
├── raw_duration/
├── raw_metafile.txt
├── trim_mel/
├── trim_wav/
└── wav/

```

```bash
# general data, training stage
.
├── Script.xml
├── am_train.lst
├── am_valid.lst
├── badlist.txt
├── energy/
├── f0/
├── mel/
├── raw_metafile.txt
├── trim_mel/
├── trim_wav/
└── wav/

```


## Training

Our training recipe is config driven, a default Sambert model config can be found `kantts/configs/sambert_24k.yaml`,  you can do some modifications on that config and create your own Sambert model :)

For general data, you can use `kantts/configs/sambert_16k_MAS.yaml` as a reference. The difference between the two configs is that in `kantts/configs/sambert_16k_MAS.yaml` the `MAS` parameter is True.

```bash
    ...
    postnet_ffn_inner_dim: 512
    postnet_dropout: 0.1
    postnet_shift: 17
    postnet_lstm_units: 128

    MAS: True   <------ Here is the difference
    
    ...

```


One more thing you must notice is that in `kantts/configs/sambert_24k.yaml` or  `kantts/configs/sambert_16k_MAS.yaml` ,`speaker_list`  field should be modified to the speaker name of your dataset, as below

```yaml
linguistic_unit: 
  cleaners: english_cleaners
  lfeat_type_list: sy,tone,syllable_flag,word_segment,emo_category,speaker_category
  speaker_list: YOUR_SPEAKER_NAME

```



Now you have got the sword and shield(data and model :-|), go have a try.

```bash
# The --root_dir can be multiple args for universal vococer training
CUDA_VISIBLE_DEVICES=0 python kantts/bin/train_sambert.py --model_config YOUR_MODEL_CONFIG  --root_dir OUTPUT_DATA_FEATURE_PATH --stage_dir TRAINING_STAGE_PATH
```

#### Distributed training

If your GPU devices are enough, you can use distributed training, which is a lot faster than single GPU training. For example, assign GPU device indexes with `CUDA_VISIBLE_DEVICES` system variable, `--nproc_per_node` denotes the count of GPU devices.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,4 python -m pytorch.distributed.launch --nproc_per_node=4 kantts/bin/train_sambert.py --model_config YOUR_MODEL_CONFIG  --root_dir OUTPUT_DATA_FEATURE_PATH --stage_dir TRAINING_STAGE_PATH
```

#### Resume training

`--resume_path` can be used to resume training with a pre-trained model, or continue training from a previous checkpoint.

`--resume_bert_path` can be used to resume training with a pre-trained bert model. (For bert models' training, see [Bert turorial](https://github.com/AlibabaResearch/KAN-TTS/wiki/training_bert))

```bash
# The --root_dir can be multiple args for universal vococer training
CUDA_VISIBLE_DEVICES=0 python kantts/bin/train_sambert.py --model_config YOUR_MODEL_CONFIG  --root_dir OUTPUT_DATA_FEATURE_PATH --stage_dir TRAINING_STAGE_PATH --resume_path CHECKPOINT_PATH --resume_bert_path BERT_CHECKPOINT_PATH
```

After training is done, your `TRAIING_STAGE_PATH` looks like below

```bash
.
├── ckpt/
├── config.yaml
├── log/
└── stdout.log
```

Model checkpoints are stored in `ckpt` directory, 

```bash
./ckpt
├── checkpoint_10000.pth
├── checkpoint_12000.pth
├── checkpoint_14000.pth
├── checkpoint_16000.pth
├── checkpoint_18000.pth
├── checkpoint_2000.pth
├── checkpoint_4000.pth
├── checkpoint_6000.pth
└── checkpoint_8000.pth

```


## Inference

Time to test your powerful model, prepare a validation sequence file.

Here we randomly pick 10 sequences from the validation dataset and use them to generate melspec.

```bash
cat OUTPUT_DATA_FEATURE_PATH/am_valid.lst | shuf -n 10 > OUTPUT_DATA_FEATURE_PATH/test_sequence.lst
```

Then run the command below to infer sambert.

```bash
CUDA_VISIBLE_DEVICES=0 python kantts/bin/infer_sambert.py --sentence OUTPUT_DATA_FEATURE_PATH/test_sequence.lst --ckpt YOUR_MODEL_CKPT --output_dir OUTPUT_PATH_TO_STORE_MEL
```

Then you'll get the predicted melspec files under `OUTPUT_PATH_TO_STORE_MEL` .



## Pretrained Model (TODO)

XXXXXX
XXXXXX

## Plugins (TODO)

XXXXXX 
XXXXXX


## References

Our implementation refers to the following repositories and papers.

[ming024's FastSpeech2 Implementation](https://github.com/ming024/FastSpeech2)

[FastPitch](https://arxiv.org/abs/2006.06873)

[FastSpeech2](https://arxiv.org/abs/2006.04558)

[Robutrans](https://aaai.org/ojs/index.php/AAAI/article/view/6337/6193)

[Bert](https://arxiv.org/abs/1810.04805)
