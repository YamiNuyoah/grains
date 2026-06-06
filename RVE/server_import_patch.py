# server_import_patch_bridge.py
# -*- coding: utf-8 -*-
"""
server.py 需要改的地方仍然很少。

1）新增 / 替换 RVE 推理文件：
   把 infer_estore_overfit_bridge.py 放到：
     D:\code\grain_web\RVE\infer_estore_overfit.py

2）server.py 中保持或修改为：
   from RVE.infer_estore_overfit import single_inference_srxnet

3）新的 single_inference_srxnet(...) 返回值会额外包含：
   - damask_input_dir
   - labels_path
   - pixel_size_json_path

4）第二部分结果目录会自动得到：
   <RVE_result_dir>\pred_log10.npy
   <RVE_result_dir>\damask_input\labels.npy
   <RVE_result_dir>\damask_input\pixel_size.json
   <RVE_result_dir>\labels.npy
   <RVE_result_dir>\pixel_size.json

这样第三部分 CA surrogate 可以直接使用第二部分结果目录：
   --estore-log10 <RVE_result_dir>\pred_log10.npy
   --labels       <RVE_result_dir>\damask_input\labels.npy
"""

from RVE.infer_estore_overfit import single_inference_srxnet
