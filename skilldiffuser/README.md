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

Our code for running SkillDiffuser experiments is present in `hrl` folder.

To run the code, please use the following command:

`./train_lorel_compose.sh`

This is a sample command intended to show the usage of different flags available. The checkpoints can be downloaded from [Liang-ZX/skilldiffuser-finetune-init](https://huggingface.co/Liang-ZX/skilldiffuser-finetune-init).
(The checkpoint is used for fine-tuning, not for evaluation directly.)

If you would like to evaluate the model directly, please see [this issue](https://github.com/Liang-ZX/SkillDiffuser/issues/2#issuecomment-2377606631).

If you would like to evaluate the model directly, you can try this [checkpoint](https://huggingface.co/Liang-ZX/skilldiffuser-lorel-sawyer-eval) by using

```bash
python hrl/main_hot.py env=lorel_sawyer_obs method=traj_option dt.n_layer=1 dt.n_head=4 option_selector.option_transformer.n_layer=1 option_selector.option_transformer.n_head=4 option_selector.commitment_weight=0.1 option_selector.option_transformer.hidden_size=128 batch_size=256 seed=1 warmup_steps=5000 resume=True checkpoint_path=model_250.ckpt diffuser.loadpath=[state_400000.pt](http://state_400000.pt/)
```

And you may meet a misalignment when loading the checkpoint. You had better modify the self.embed_ln in dec_encoder.py to the following version. And please also modify the dimension of self.embed_ln in class initialization to `hidden_size + self.act_dim`.
![image](https://github.com/user-attachments/assets/35707bb4-30c2-4028-8282-47078e59492b)


## License

The code is made available for academic, non-commercial usage.

For any inquiry, contact: Zhixuan Liang (liangzx@connect.hku.hk)
