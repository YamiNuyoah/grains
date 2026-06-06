
# E_store Web Bridge Scripts

这套脚本解决两个连接问题：

1. 第一部分分割结束后，只有：
   - `labels.npy`
   - `pixel_size.json`

   使用 `prepare_estore_package_from_labels.py` 可以自动生成第二部分 all-overfit 推理所需的标准 zip。

2. 第二部分原来的 `infer_srxnet.py` 是旧 StudentSRXNet 接口。
   使用 `infer_estore_overfit.py` 可以直接读取 all-overfit / fullres-hotrank checkpoint，输出 `pred_log10.npy`。

---

## A. all-overfit 第二部分推理实际需要哪些文件？

### 1. 必须有 checkpoint

不放在 zip 里，由后端固定读取：

```text
D:\code\CA\runs\fullres_hotrank\frh_clean110r_alltrain_full400_allfast_overfit\best_model.pth
```

checkpoint 里面必须包含：

```text
model
channels
input_mean
input_std
y_mean
y_std
args.base_ch
```

### 2. zip 内每个 sample 必须有 features/step_0 通道

标准位置：

```text
sample_xxx/features/step_0/
```

最重要的是 checkpoint 中 `channels` 列出的所有 `.npy` 文件。当前 allfast 是 41 个：

```text
GS_map.npy
LGB_map.npy
LGC_map.npy
GB_mask.npy
quat_0.npy
quat_1.npy
quat_2.npy
quat_3.npy
valid_mask.npy
boundary_invalid_mask.npy
TJ_mask.npy
distance_to_GB.npy
distance_to_TJ.npy
gb_misori_mean.npy
gb_misori_max.npy
schmid_max_y.npy
schmid_top3_mean_y.npy
schmid_anisotropy_y.npy
schmid_trace_cos2_y.npy
schmid_trace_sin2_y.npy
schmid_max_z.npy
schmid_top3_mean_z.npy
schmid_anisotropy_z.npy
schmid_trace_cos2_z.npy
schmid_trace_sin2_z.npy
schmid_max_y_RT.npy
schmid_top3_mean_y_RT.npy
schmid_anisotropy_y_RT.npy
schmid_trace_cos2_y_RT.npy
schmid_trace_sin2_y_RT.npy
schmid_max_z_RT.npy
schmid_top3_mean_z_RT.npy
schmid_anisotropy_z_RT.npy
schmid_trace_cos2_z_RT.npy
schmid_trace_sin2_z_RT.npy
load_n_steps.npy
load_total_t.npy
load_total_N.npy
load_dotF_yy_0.npy
load_dotF_yy_1.npy
load_dotF_absmax.npy
```

### 3. 推荐保留 input 文件

这些不是 all-overfit 网络直接必需，但建议作为标准包保留，方便后续 DAMASK / CA / 数据库追溯：

```text
sample_xxx/input/labels.npy
sample_xxx/input/pixel_size.json
sample_xxx/input/material.yaml
sample_xxx/input/load.yaml
sample_xxx/input/numerics.yaml
sample_xxx/input/grain_stats.csv
sample_xxx/input/metadata.json
```

---

## B. 从第一部分结果生成标准 zip

```powershell
conda activate grains
cd D:\code\grain_web

python .\CNN\prepare_estore_package_from_labels.py `
  --labels "inference\data\output\0001_inference\result_xxx\labels.npy" `
  --pixel-size-json "inference\data\output\0001_inference\result_xxx\pixel_size.json" `
  --out-root "inference\data\srx_packages" `
  --sample-name "sample_0001" `
  --zip-out "inference\data\srx_packages\sample_0001_estore_input.zip" `
  --overwrite
```

生成的 `sample_0001_estore_input.zip` 可以直接上传到原来的 `/inference_srxnet` 接口。

---

## C. 第二部分推理

先把 `infer_estore_overfit.py` 放到：

```text
D:\code\grain_web\CNN\infer_estore_overfit.py
```

然后把 `server.py` 的导入改成：

```python
from RVE.infer_estore_overfit import single_inference_srxnet
```

或者直接把 `infer_estore_overfit.py` 改名覆盖成：

```text
D:\code\grain_web\CNN\infer_srxnet.py
```

然后设置权重路径。可以在脚本里改：

```python
CKPT_PATH = r"D:\code\CA\runs\fullres_hotrank\frh_clean110r_alltrain_full400_allfast_overfit\best_model.pth"
```

也可以用环境变量：

```powershell
$env:ESTORE_OVERFIT_CKPT="D:\code\CA\runs\fullres_hotrank\frh_clean110r_alltrain_full400_allfast_overfit\best_model.pth"
```

命令行测试：

```powershell
python .\CNN\infer_estore_overfit.py `
  --sample-dir "inference\data\srx_input\<task_id>\sample_0001" `
  --out-dir "inference\data\srx_output\test_estore" `
  --ckpt "D:\code\CA\runs\fullres_hotrank\frh_clean110r_alltrain_full400_allfast_overfit\best_model.pth"
```

输出：

```text
pred_log10.npy          # 给 CA 的主要 E_store
pred_log10_raw.npy
pred_rank01.npy
pred_hotspot_prob.npy
pred_vis.png
infer_estore_summary.json
```

---

## D. 关于准确性的提醒

如果 zip 是从“历史数据库中的训练过 case”生成，最理想方式是直接使用训练时保存的原始 `features/step_0`，尤其是 `quat_0~3`。

如果只从 `labels.npy` 自动生成 zip，脚本会用 deterministic random orientation 补取向场。这样可以保证第二部分语法上能跑通，但对 all-overfit 模型来说，它不一定等同于训练时原样本的真实输入。
