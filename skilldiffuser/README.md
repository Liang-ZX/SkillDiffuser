# SkillDiffuser

Zhixuan Liang, Yao Mu, Hengbo Ma, Masayoshi Tomizuka, Mingyu Ding, Ping Luo

## Usage
### Setup Python Environment
1. Install MuJoCo 200
```shell
unzip mujoco200_linux.zip
mv mujoco200_linux mujoco200
cp mjkey.txt ~/.mujoco
cp mjkey.txt ~/.mujoco/mujoco200/bin

# test the install
cd ~/.mujoco/mujoco200/bin
./simulate ../model/humanoid.xml

# add environment variables
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:~/.mujoco/mujoco200/bin
export MUJOCO_KEY_PATH=~/.mujoco/${MUJOCO_KEY_PATH}
```
2. Install Pypi Packages
```shell
pip install -r requirements.txt
```
3. Install LOReL Environment
```shell
git clone https://github.com/suraj-nair-1/lorel.git

cd lorel/env
pip install -e .
```

### Setup LOReL Dataset
1. Download the dataset from [LOReL](https://drive.google.com/file/d/1pLnctqkOzyWZa1F1zTFqkNgUzSkUCtEv/view?usp=sharing)
2. Process the dataset from h5py to pickle
```shell
python h5py2pkl.py --root_path <path to dir of may_08_sawyer_50k> --output_name <output_file_name.pkl>
```
3. Change the path in `hrl/conf/env/lorel_sawyer_obs.yaml` to the processed dataset.

## Instructions

The SkillDiffuser experiment code is in the `hrl` folder. Run the following script from the `skilldiffuser/` directory for an example of the training flags:

```bash
./train_lorel_compose.sh
```

### Fine-tuning checkpoints

The original [fine-tuning initialization checkpoints](https://huggingface.co/Liang-ZX/skilldiffuser-finetune-init) can be used to initialize further training. They are **not intended for direct evaluation**.

For **continued fine-tuning on LOReL Sawyer**, we recommend the newer checkpoint pair in [skilldiffuser-lorel-sawyer-finetune-resume](https://huggingface.co/Liang-ZX/skilldiffuser-lorel-sawyer-finetune-resume):

| Checkpoint | Argument |
| --- | --- |
| `model_300.ckpt` | `checkpoint_path` |
| `state_480000.pt` | `diffuser.loadpath` |

Use the two files together with the configuration shared for this pair:

```bash
python hrl/main_hot.py \
  env=lorel_sawyer_obs method=traj_option \
  dt.n_layer=1 dt.n_head=4 \
  option_selector.option_transformer.n_layer=1 \
  option_selector.option_transformer.n_head=4 \
  option_selector.commitment_weight=0.1 \
  option_selector.option_transformer.hidden_size=128 \
  batch_size=256 seed=1 warmup_steps=5000 resume=True \
  checkpoint_path=model_300.ckpt \
  diffuser.loadpath=state_480000.pt
```

Place the downloaded files where your checkout's checkpoint loaders expect them. The command above uses the original checkpoint filenames; adjust the two paths if your local layout requires it.

### Direct evaluation

For direct evaluation, use the **separate** checkpoint pair in [skilldiffuser-lorel-sawyer-eval](https://huggingface.co/Liang-ZX/skilldiffuser-lorel-sawyer-eval):

| Checkpoint | Argument |
| --- | --- |
| `model_250.ckpt` | `checkpoint_path` |
| `state_400000.pt` | `diffuser.loadpath` |

```bash
python hrl/main_hot.py \
  env=lorel_sawyer_obs method=traj_option \
  dt.n_layer=1 dt.n_head=4 \
  option_selector.option_transformer.n_layer=1 \
  option_selector.option_transformer.n_head=4 \
  option_selector.commitment_weight=0.1 \
  option_selector.option_transformer.hidden_size=128 \
  batch_size=256 seed=1 warmup_steps=5000 resume=True \
  checkpoint_path=model_250.ckpt \
  diffuser.loadpath=state_400000.pt
```

### Checkpoint loading compatibility

You may encounter a dimension mismatch when loading the evaluation checkpoint. If so, modify `self.embed_ln` in `dec_encoder.py` as shown below, and set its input dimension during initialization to `hidden_size + self.act_dim`. See also [this issue](https://github.com/Liang-ZX/SkillDiffuser/issues/2#issuecomment-2377606631).

![Checkpoint loading adjustment](https://github.com/user-attachments/assets/35707bb4-30c2-4028-8282-47078e59492b)

## License

The code is made available for academic, non-commercial usage.

For any inquiry, contact: Zhixuan Liang (liangzx@connect.hku.hk)
