## train1 10k lần 1:
```text
(venv) trankimlong@Longs-MacBook ai-text-detection % /Users/trankimlong/Documents/CODE/Projects/ai-text-detection/venv/bin/python /Users/trankimlong/Documents/CODE/Projects/ai-text-detection/TRAIN/PHO+
XLM/train1_phanloai_1.py
Số bài gốc dùng được: 9709
Số mẫu theo loại: {'người': 9709, 'AI sạch': 9709}
Train: 13592 mẫu (AI 6796)
Val: 2912 mẫu (AI 1456)
Test: 2914 mẫu (AI 1457)
Bộ test độ bền: 2766 mẫu AI
Map: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 13592/13592 [00:01<00:00, 8599.13 examples/s]
Map: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2912/2912 [00:00<00:00, 10834.10 examples/s]
Map: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2914/2914 [00:00<00:00, 11159.20 examples/s]
Map: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2766/2766 [00:00<00:00, 13911.81 examples/s]
Độ dài token: TB 79, max 160 | bị cắt: 1/13592
Thiết bị: mps
Loading weights: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 197/197 [00:00<00:00, 87353.62it/s]
[transformers] RobertaForSequenceClassification LOAD REPORT from: vinai/phobert-base-v2
Key                        | Status     | Details
---------------------------+------------+--------
lm_head.layer_norm.bias    | UNEXPECTED |        
lm_head.dense.bias         | UNEXPECTED |        
lm_head.dense.weight       | UNEXPECTED |        
lm_head.bias               | UNEXPECTED |        
lm_head.layer_norm.weight  | UNEXPECTED |        
classifier.dense.bias      | MISSING    |        
classifier.dense.weight    | MISSING    |        
classifier.out_proj.bias   | MISSING    |        
classifier.out_proj.weight | MISSING    |        

Notes:
- UNEXPECTED:   can be ignored when loading from different task/architecture; not ok if you expect identical arch.
- MISSING:      those params were newly initialized because missing from the checkpoint. Consider training on your downstream task.
{'loss': '1.39', 'grad_norm': '1.992', 'learning_rate': '1.49e-06', 'epoch': '0.04706'}                                                                                                                 
{'loss': '1.371', 'grad_norm': '2.469', 'learning_rate': '3.059e-06', 'epoch': '0.09412'}                                                                                                               
{'loss': '1.318', 'grad_norm': '2.628', 'learning_rate': '4.627e-06', 'epoch': '0.1412'}                                                                                                                
{'loss': '1.239', 'grad_norm': '4.969', 'learning_rate': '6.196e-06', 'epoch': '0.1882'}                                                                                                                
{'loss': '0.9865', 'grad_norm': '4.299', 'learning_rate': '7.765e-06', 'epoch': '0.2353'}                                                                                                               
{'loss': '0.6808', 'grad_norm': '11.25', 'learning_rate': '9.333e-06', 'epoch': '0.2824'}                                                                                                               
{'loss': '0.48', 'grad_norm': '5.464', 'learning_rate': '1.09e-05', 'epoch': '0.3294'}                                                                                                                  
{'loss': '0.3315', 'grad_norm': '1.887', 'learning_rate': '1.247e-05', 'epoch': '0.3765'}                                                                                                               
{'loss': '0.2936', 'grad_norm': '4.42', 'learning_rate': '1.404e-05', 'epoch': '0.4235'}                                                                                                                
{'loss': '0.2108', 'grad_norm': '5.346', 'learning_rate': '1.561e-05', 'epoch': '0.4706'}                                                                                                               
{'loss': '0.212', 'grad_norm': '2.384', 'learning_rate': '1.718e-05', 'epoch': '0.5176'}                                                                                                                
{'loss': '0.2565', 'grad_norm': '0.3908', 'learning_rate': '1.875e-05', 'epoch': '0.5647'}                                                                                                              
{'loss': '0.193', 'grad_norm': '6.959', 'learning_rate': '1.997e-05', 'epoch': '0.6118'}                                                                                                                
{'loss': '0.1444', 'grad_norm': '6.66', 'learning_rate': '1.979e-05', 'epoch': '0.6588'}                                                                                                                
{'loss': '0.1785', 'grad_norm': '18.79', 'learning_rate': '1.962e-05', 'epoch': '0.7059'}                                                                                                               
{'loss': '0.1538', 'grad_norm': '57.22', 'learning_rate': '1.944e-05', 'epoch': '0.7529'}                                                                                                               
{'loss': '0.2168', 'grad_norm': '0.426', 'learning_rate': '1.927e-05', 'epoch': '0.8'}                                                                                                                  
{'loss': '0.1765', 'grad_norm': '2.36', 'learning_rate': '1.909e-05', 'epoch': '0.8471'}                                                                                                                
{'loss': '0.2858', 'grad_norm': '16.79', 'learning_rate': '1.892e-05', 'epoch': '0.8941'}                                                                                                               
{'loss': '0.2126', 'grad_norm': '5.553', 'learning_rate': '1.875e-05', 'epoch': '0.9412'}                                                                                                               
{'loss': '0.1512', 'grad_norm': '25.73', 'learning_rate': '1.857e-05', 'epoch': '0.9882'}                                                                                                               
{'eval_loss': '0.06975', 'eval_accuracy': '0.9818', 'eval_precision': '0.9705', 'eval_recall': '0.9938', 'eval_f1': '0.982', 'eval_auroc': '0.998', 'eval_tpr@1%fpr': '0.9828', 'eval_fpr_nghi_oan': '0.03022', 'eval_ece': '0.01083', 'eval_runtime': '32.39', 'eval_samples_per_second': '89.91', 'eval_steps_per_second': '2.81', 'epoch': '1'}                                                               
Writing model shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 1/1 [00:00<00:00,  4.18it/s]
{'loss': '0.09739', 'grad_norm': '18.43', 'learning_rate': '1.84e-05', 'epoch': '1.035'}                                                                                                                
{'loss': '0.1164', 'grad_norm': '0.1176', 'learning_rate': '1.822e-05', 'epoch': '1.082'}                                                                                                               
{'loss': '0.06503', 'grad_norm': '0.1594', 'learning_rate': '1.805e-05', 'epoch': '1.129'}                                                                                                              
{'loss': '0.119', 'grad_norm': '0.1908', 'learning_rate': '1.787e-05', 'epoch': '1.176'}                                                                                                                
{'loss': '0.08966', 'grad_norm': '0.182', 'learning_rate': '1.77e-05', 'epoch': '1.224'}                                                                                                                
{'loss': '0.1866', 'grad_norm': '2.23', 'learning_rate': '1.753e-05', 'epoch': '1.271'}                                                                                                                 
{'loss': '0.1652', 'grad_norm': '11.49', 'learning_rate': '1.735e-05', 'epoch': '1.318'}                                                                                                                
{'loss': '0.1653', 'grad_norm': '21.74', 'learning_rate': '1.718e-05', 'epoch': '1.365'}                                                                                                                
{'loss': '0.1273', 'grad_norm': '0.09712', 'learning_rate': '1.7e-05', 'epoch': '1.412'}                                                                                                                
{'loss': '0.1077', 'grad_norm': '0.3414', 'learning_rate': '1.683e-05', 'epoch': '1.459'}                                                                                                               
{'loss': '0.1034', 'grad_norm': '34.38', 'learning_rate': '1.665e-05', 'epoch': '1.506'}                                                                                                                
{'loss': '0.122', 'grad_norm': '35.19', 'learning_rate': '1.648e-05', 'epoch': '1.553'}                                                                                                                 
{'loss': '0.09238', 'grad_norm': '24.94', 'learning_rate': '1.631e-05', 'epoch': '1.6'}                                                                                                                 
{'loss': '0.03765', 'grad_norm': '0.06928', 'learning_rate': '1.613e-05', 'epoch': '1.647'}                                                                                                             
{'loss': '0.1457', 'grad_norm': '0.05837', 'learning_rate': '1.596e-05', 'epoch': '1.694'}                                                                                                              
{'loss': '0.06959', 'grad_norm': '0.05357', 'learning_rate': '1.578e-05', 'epoch': '1.741'}                                                                                                             
{'loss': '0.1821', 'grad_norm': '44.93', 'learning_rate': '1.561e-05', 'epoch': '1.788'}                                                                                                                
{'loss': '0.05152', 'grad_norm': '0.0649', 'learning_rate': '1.543e-05', 'epoch': '1.835'}                                                                                                              
{'loss': '0.09783', 'grad_norm': '0.07852', 'learning_rate': '1.526e-05', 'epoch': '1.882'}                                                                                                             
{'loss': '0.07844', 'grad_norm': '4.969', 'learning_rate': '1.508e-05', 'epoch': '1.929'}                                                                                                               
{'loss': '0.0863', 'grad_norm': '0.1616', 'learning_rate': '1.491e-05', 'epoch': '1.976'}                                                                                                               
{'eval_loss': '0.08341', 'eval_accuracy': '0.9811', 'eval_precision': '0.9686', 'eval_recall': '0.9945', 'eval_f1': '0.9814', 'eval_auroc': '0.9987', 'eval_tpr@1%fpr': '0.989', 'eval_fpr_nghi_oan': '0.03228', 'eval_ece': '0.01524', 'eval_runtime': '36.78', 'eval_samples_per_second': '79.18', 'eval_steps_per_second': '2.474', 'epoch': '2'}                                                             
Writing model shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 1/1 [00:00<00:00,  5.15it/s]
{'loss': '0.04703', 'grad_norm': '0.08614', 'learning_rate': '1.474e-05', 'epoch': '2.024'}                                                                                                             
{'loss': '0.00612', 'grad_norm': '2.288', 'learning_rate': '1.456e-05', 'epoch': '2.071'}                                                                                                               
{'loss': '0.05135', 'grad_norm': '0.03229', 'learning_rate': '1.439e-05', 'epoch': '2.118'}                                                                                                             
{'loss': '0.006137', 'grad_norm': '0.03084', 'learning_rate': '1.421e-05', 'epoch': '2.165'}                                                                                                            
{'loss': '0.02426', 'grad_norm': '0.3948', 'learning_rate': '1.404e-05', 'epoch': '2.212'}                                                                                                              
{'loss': '0.08942', 'grad_norm': '0.0313', 'learning_rate': '1.386e-05', 'epoch': '2.259'}                                                                                                              
{'loss': '0.01838', 'grad_norm': '0.03579', 'learning_rate': '1.369e-05', 'epoch': '2.306'}                                                                                                             
{'loss': '0.02221', 'grad_norm': '89.93', 'learning_rate': '1.352e-05', 'epoch': '2.353'}                                                                                                                                             
{'loss': '0.13', 'grad_norm': '14', 'learning_rate': '1.334e-05', 'epoch': '2.4'}                                                                                                                                                     
{'loss': '0.03729', 'grad_norm': '0.0318', 'learning_rate': '1.317e-05', 'epoch': '2.447'}                                                                                                                                            
{'loss': '0.04421', 'grad_norm': '27.74', 'learning_rate': '1.299e-05', 'epoch': '2.494'}                                                                                                                                             
{'loss': '0.05322', 'grad_norm': '0.6899', 'learning_rate': '1.282e-05', 'epoch': '2.541'}                                                                                                                                            
{'loss': '0.05734', 'grad_norm': '0.06326', 'learning_rate': '1.264e-05', 'epoch': '2.588'}                                                                                                                                           
{'loss': '0.05332', 'grad_norm': '0.06988', 'learning_rate': '1.247e-05', 'epoch': '2.635'}                                                                                                                                           
{'loss': '0.02028', 'grad_norm': '8.464', 'learning_rate': '1.23e-05', 'epoch': '2.682'}                                                                                                                                              
{'loss': '0.08631', 'grad_norm': '0.6026', 'learning_rate': '1.212e-05', 'epoch': '2.729'}                                                                                                                                            
{'loss': '0.0648', 'grad_norm': '0.1248', 'learning_rate': '1.195e-05', 'epoch': '2.776'}                                                                                                                                             
{'loss': '0.05095', 'grad_norm': '9.811', 'learning_rate': '1.177e-05', 'epoch': '2.824'}                                                                                                                                             
{'loss': '0.02459', 'grad_norm': '0.6373', 'learning_rate': '1.16e-05', 'epoch': '2.871'}                                                                                                                                             
{'loss': '0.06157', 'grad_norm': '45.21', 'learning_rate': '1.142e-05', 'epoch': '2.918'}                                                                                                                                             
{'loss': '0.07122', 'grad_norm': '0.05342', 'learning_rate': '1.125e-05', 'epoch': '2.965'}                                                                                                                                           
{'eval_loss': '0.1302', 'eval_accuracy': '0.9756', 'eval_precision': '0.9565', 'eval_recall': '0.9966', 'eval_f1': '0.9761', 'eval_auroc': '0.9988', 'eval_tpr@1%fpr': '0.9911', 'eval_fpr_nghi_oan': '0.04533', 'eval_ece': '0.02242', 'eval_runtime': '24.4', 'eval_samples_per_second': '119.4', 'eval_steps_per_second': '3.73', 'epoch': '3'}                                                                                                                           
Writing model shards: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 1/1 [00:00<00:00,  5.22it/s]
{'train_runtime': '1536', 'train_samples_per_second': '26.55', 'train_steps_per_second': '0.83', 'train_loss': '0.2174', 'epoch': '3'}                                                                                                
 50%|██████████████████████████████████████████████████████████████████████████████████████████████▌                                                                                              | 1275/2550 [25:36<25:36,  1.20s/it]
100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 92/92 [00:25<00:00,  3.67it/s]
100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 425/425 [01:58<00:00,  3.58it/s]

===== KẾT QUẢ – MÔ HÌNH 1 =====
metric            train     test
accuracy         0.9862   0.9749
precision        0.9766   0.9583
recall           0.9962   0.9931
f1               0.9863   0.9754
auroc            0.9992   0.9985
tpr@1%fpr        0.9913   0.9732
fpr_nghi_oan     0.0238   0.0432
ece              0.0072   0.0166

Chênh F1 train - test = 0.011 -> ổn (không overfit rõ)

Train loss / Val loss theo bước log:
 STT  epoch   loss eval_loss eval_f1
   1 0.0471 1.3898         -       -
   2 0.0941 1.3713         -       -
   3 0.1412 1.3181         -       -
   4 0.1882 1.2387         -       -
   5 0.2353 0.9865         -       -
   6 0.2824 0.6808         -       -
   7 0.3294 0.4800         -       -
   8 0.3765 0.3315         -       -
   9 0.4235 0.2936         -       -
  10 0.4706 0.2108         -       -
  11 0.5176 0.2120         -       -
  12 0.5647 0.2565         -       -
  13 0.6118 0.1930         -       -
  14 0.6588 0.1444         -       -
  15 0.7059 0.1785         -       -
  16 0.7529 0.1538         -       -
  17 0.8000 0.2168         -       -
  18 0.8471 0.1765         -       -
  19 0.8941 0.2858         -       -
  20 0.9412 0.2126         -       -
  21 0.9882 0.1512         -       -
  22 1.0000      -    0.0698  0.9820
  23 1.0353 0.0974         -       -
  24 1.0824 0.1164         -       -
  25 1.1294 0.0650         -       -
  26 1.1765 0.1190         -       -
  27 1.2235 0.0897         -       -
  28 1.2706 0.1866         -       -
  29 1.3176 0.1652         -       -
  30 1.3647 0.1653         -       -
  31 1.4118 0.1273         -       -
  32 1.4588 0.1077         -       -
  33 1.5059 0.1034         -       -
  34 1.5529 0.1220         -       -
  35 1.6000 0.0924         -       -
  36 1.6471 0.0377         -       -
  37 1.6941 0.1457         -       -
  38 1.7412 0.0696         -       -
  39 1.7882 0.1821         -       -
  40 1.8353 0.0515         -       -
  41 1.8824 0.0978         -       -
  42 1.9294 0.0784         -       -
  43 1.9765 0.0863         -       -
  44 2.0000      -    0.0834  0.9814
  45 2.0235 0.0470         -       -
  46 2.0706 0.0061         -       -
  47 2.1176 0.0513         -       -
  48 2.1647 0.0061         -       -
  49 2.2118 0.0243         -       -
  50 2.2588 0.0894         -       -
  51 2.3059 0.0184         -       -
  52 2.3529 0.0222         -       -
  53 2.4000 0.1300         -       -
  54 2.4471 0.0373         -       -
  55 2.4941 0.0442         -       -
  56 2.5412 0.0532         -       -
  57 2.5882 0.0573         -       -
  58 2.6353 0.0533         -       -
  59 2.6824 0.0203         -       -
  60 2.7294 0.0863         -       -
  61 2.7765 0.0648         -       -
  62 2.8235 0.0509         -       -
  63 2.8706 0.0246         -       -
  64 2.9176 0.0616         -       -
  65 2.9647 0.0712         -       -
  66 3.0000      -    0.1302  0.9761
  67 3.0000      -         -       -

So sánh trên tập test:  PhoBERT F1 = 0.9754 | TF-IDF F1 = 0.9138 | AUROC 0.9985 vs 0.9712
100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 87/87 [00:22<00:00,  4.39it/s]/Users/trankimlong/Documents/CODE/Projects/ai-text-detection/venv/lib/python3.14/site-packages/sklearn/metrics/_ranking.py:469: UndefinedMetricWarning: Only one class is present in y_true. ROC AUC score is not defined in that case.
  warnings.warn(
/Users/trankimlong/Documents/CODE/Projects/ai-text-detection/venv/lib/python3.14/site-packages/sklearn/metrics/_ranking.py:1355: UndefinedMetricWarning: No negative samples in y_true, false positive value should be meaningless
  warnings.warn(
/Users/trankimlong/Documents/CODE/Projects/ai-text-detection/TRAIN/PHO+XLM/train1_phanloai_1.py:170: RuntimeWarning: Mean of empty slice
  "fpr_nghi_oan": float(pred[y == 0].mean()),
/Users/trankimlong/Documents/CODE/Projects/ai-text-detection/venv/lib/python3.14/site-packages/numpy/_core/_methods.py:142: RuntimeWarning: invalid value encountered in scalar divide
  ret = ret.dtype.type(ret / rcount)
100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 87/87 [00:22<00:00,  3.79it/s]

Tỉ lệ bắt được AI theo kiểu tấn công (giảm càng ít càng bền):
               so_mau  recall  giam_so_voi_AI_sach
kind                                              
AI sạch          1457   0.993                0.000
backtranslate     260   0.992                0.001
combo             184   0.989                0.004
paraphrase        289   0.986                0.007
typo              310   0.968                0.025
humanize          266   0.966                0.027

Tỉ lệ bắt được theo LLM sinh bài:
llm
gemma2:9b      0.989
llama3.1:8b    0.984
qwen2.5:7b     0.987
Name: bat_duoc, dtype: float64

Số bài NGƯỜI bị nghi oan trong test: 63
  p_AI=1.00 | Các nhà lãnh đạo Trung Quốc đang lo lắng trước sự hiện diện ngày càng tăng của Mỹ tại khu vực châu Á - Thái Bình Dương, ...
  p_AI=0.99 | Liên quan đến vụ việc bà Hà Thúy Linh bị đầu độc chết ở Trung Quốc, ông Lê Hải Bình cho biết gia đình nạn nhân đã phối h...
  p_AI=0.99 | Ngày 8/12, Công an quận Cầu Giấy cho biết đã triệu tập Phạm Thị Tú Trinh ở phường Nghĩa Đô, quận Cầu Giấy, TP Hà Nội là ...
Writing model shards: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 1/1 [00:00<00:00,  6.20it/s]

Đã lưu mô hình và dự đoán vào models/PHO+XLM/train1/out_model1/
Đã lưu đồ thị PNG và HTML bo tròn mềm mại vào models/PHO+XLM/train1/out_model1/
```

