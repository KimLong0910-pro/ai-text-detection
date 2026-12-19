# Model XLM

## train1_phanloai 10k lần 1:
```text
===== KẾT QUẢ – MÔ HÌNH 1 XLM-R (seed 42) =====
metric            train     test   test+T  test+ngưỡng
accuracy         0.9819   0.9629   0.9629       0.9822
precision        0.9655   0.9315   0.9315       0.9737
recall           0.9995   0.9993   0.9993       0.9911
f1               0.9822   0.9642   0.9642       0.9823
auroc            0.9999   0.9993   0.9993       0.9993
tpr@1%fpr        0.9984   0.9842   0.9842       0.9842
fpr_nghi_oan     0.0357   0.0734   0.0734       0.0268
ece              0.0209   0.0495   0.0118       0.0118

Chênh AUROC train - test = 0.0006 | chênh F1 = 0.0180 -> ổn

Loss theo epoch:
            loss  eval_loss  eval_auroc  eval_f1
epoch                                           
0.039761  0.7166        NaN         NaN      NaN
0.079523  0.6988        NaN         NaN      NaN
0.119284  0.6982        NaN         NaN      NaN
0.159046  0.6919        NaN         NaN      NaN
0.198807  0.6287        NaN         NaN      NaN
...          ...        ...         ...      ...
4.850895  0.2023        NaN         NaN      NaN
4.890656  0.1992        NaN         NaN      NaN
4.930417  0.1991        NaN         NaN      NaN
4.970179  0.1992        NaN         NaN      NaN
5.000000     NaN     0.2872       0.992   0.9635



Tỉ lệ bắt được AI theo kiểu tấn công:
                    so_mau  recall_05  recall_nguong  giam_so_voi_AI_sach
kind                                                                     
backtranslate (v1)      75      1.000          1.000               -0.009
backtranslate (v2)     185      1.000          1.000               -0.009
paraphrase (v1)         60      1.000          1.000               -0.009
paraphrase (v2)        229      0.996          0.996               -0.005
AI sạch               1457      0.999          0.991                0.000
combo (v2)             184      1.000          0.989                0.002
typo (v1)               76      0.987          0.987                0.004
humanize (v1)           81      0.988          0.975                0.016
humanize (v2)          185      0.978          0.951                0.040
typo (v2)              234      0.979          0.936                0.055
```


## train1_phanloai 10k lần 2:
```text
===== KẾT QUẢ – MÔ HÌNH 1 XLM-R (seed 42) =====
metric            train     test   test+T  test+ngưỡng
accuracy         0.9863   0.9592   0.9592       0.9825
precision        0.9735   0.9256   0.9256       0.9737
recall           0.9999   0.9986   0.9986       0.9918
f1               0.9865   0.9607   0.9607       0.9827
auroc            1.0000   0.9990   0.9990       0.9990
tpr@1%fpr        0.9999   0.9849   0.9849       0.9849
fpr_nghi_oan     0.0272   0.0803   0.0803       0.0268
ece              0.0222   0.0317   0.0126       0.0126

Chênh AUROC train - test = 0.0010 | chênh F1 = 0.0258 -> ổn

Loss theo epoch:
            loss  eval_loss  eval_auroc  eval_f1
epoch                                           
0.039761  0.7166        NaN         NaN      NaN
0.079523  0.6988        NaN         NaN      NaN
0.119284  0.6982        NaN         NaN      NaN
0.159046  0.6919        NaN         NaN      NaN
0.198807  0.6287        NaN         NaN      NaN
...          ...        ...         ...      ...
4.850895  0.2027        NaN         NaN      NaN
4.890656  0.1992        NaN         NaN      NaN
4.930417  0.1992        NaN         NaN      NaN
4.970179  0.2041        NaN         NaN      NaN
5.000000     NaN     0.2798      0.9989    0.967


Tỉ lệ bắt được AI theo kiểu tấn công:
                    so_mau  recall_05  recall_nguong  giam_so_voi_AI_sach
kind                                                                     
backtranslate (v1)      75      1.000          1.000               -0.008
backtranslate (v2)     185      1.000          1.000               -0.008
paraphrase (v1)         60      1.000          1.000               -0.008
paraphrase (v2)        229      1.000          0.996               -0.004
AI sạch               1457      0.999          0.992                0.000
combo (v2)             184      1.000          0.989                0.003
humanize (v1)           81      1.000          0.988                0.004
typo (v1)               76      0.987          0.987                0.005
humanize (v2)          185      0.978          0.962                0.030
typo (v2)              234      0.979          0.936                0.056
```


## train2_chongtancong 10k lần 1:
```text
===== KẾT QUẢ – MÔ HÌNH 2 XLM-R (seed 42) =====
metric            train     test
accuracy         0.9832   0.9815
precision        0.9881   0.9895
recall           0.9781   0.9732
f1               0.9831   0.9813
auroc            0.9962   0.9957
tpr@1%fpr        0.9754   0.9691
fpr_nghi_oan     0.0118   0.0103
ece              0.0120   0.0143

Chênh F1 train - test = 0.002 -> ổn (không overfit rõ)

Loss theo epoch (val loss tăng trong khi train loss giảm = overfit):
            loss  eval_loss  eval_f1
epoch                               
0.047087  2.7809        NaN      NaN
0.094173  2.7756        NaN      NaN
0.141260  2.7743        NaN      NaN
0.188346  2.6915        NaN      NaN
0.235433  2.4314        NaN      NaN
...          ...        ...      ...
2.824014  0.1493        NaN      NaN
2.871101  0.0483        NaN      NaN
2.918187  0.1670        NaN      NaN
2.965274  0.1962        NaN      NaN
3.000000     NaN     0.6646   0.9193

Tỉ lệ bắt được AI theo kiểu tấn công (giảm càng ít càng bền):
                    so_mau  recall  giam_so_voi_AI_sach
kind                                                   
backtranslate (v1)      75   1.000               -0.025
paraphrase (v1)         60   1.000               -0.025
typo (v2)              234   0.987               -0.013
typo (v1)               76   0.987               -0.012
backtranslate (v2)     185   0.984               -0.009
paraphrase (v2)        229   0.983               -0.008
AI sạch               1457   0.975                0.000
combo (v2)             184   0.973                0.002
humanize (v1)           81   0.963                0.012
humanize (v2)          185   0.941                0.034
```


## train3_timranhgioi 10k lần 1:
```text
===== KẾT QUẢ – MÔ HÌNH 3 XLM-R (ranh giới, seed 42) =====
metric                  train     test
mae_tu                 0.3141   4.3968
acc_pm5_tu             0.9889   0.8667
acc_dung_tuyet_doi     0.9784   0.8492
f1_tung_tu             0.9974   0.9655

Baseline 'đoán giữa bài': MAE = 22.4 từ | acc±5 = 0.166

Theo loại mẫu:
       so_mau     mae  acc_pm5
kind                          
AI        104   3.615    0.923
lai      1492   3.535    0.874
người     115  16.287    0.722

Bài lai theo LLM:
               mae  acc_pm5
llm                        
gemma2:9b    3.181    0.895
llama3.1:8b  4.182    0.848
qwen2.5:7b   3.244    0.879
  (Bài toàn-người đúng khi đoán ranh giới = cuối bài; toàn-AI đúng khi = 0)

Loss theo epoch:
            loss  eval_loss  eval_mae_tu
epoch                                   
0.079051  2.7656        NaN          NaN
0.158103  2.6634        NaN          NaN
0.237154  1.7688        NaN          NaN
0.316206  0.9487        NaN          NaN
0.395257  0.8146        NaN          NaN
...          ...        ...          ...
7.747036  0.0236        NaN          NaN
7.826087  0.0195        NaN          NaN
7.905138  0.0163        NaN          NaN
7.984190  0.0116        NaN          NaN
8.000000     NaN     0.2512       5.2116
```