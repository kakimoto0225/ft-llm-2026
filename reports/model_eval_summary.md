# モデル評価結果まとめ

- 作成日: 2026-02-17 23:43
- 集計対象:
  - `/groups/gch51701/Team042/ft-llm-2026-eval-kakimoto/outputs`（チューニング前モデル）
  - `/groups/gch51701/Team042/ft-llm-2026-phase3-final/eval`（チューニング後モデル）
- 方針: 各タスクについてタイムスタンプが最新のJSONを採用

## 1) チューニング前モデル（v4-8b-decay2m-ipt_v3.1-instruct4）

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| gsm8k | accuracy=0.5845 | correct/total=771/1319 | `ft-llm-2026-eval-kakimoto/outputs/gsm8k/gsm8k_metrics_20260102_234233.json` |
| jdocqa | accuracy=0.0000 | correct/total=0/1176; error_count=1176 | `ft-llm-2026-eval-kakimoto/outputs/JDocQA/jdocqa/results_20260127_193227.json` |
| chabsa | accuracy=0.8591 | correct/total=6413/7465; error_count=0 | `ft-llm-2026-eval-kakimoto/outputs/JP_harness/chabsa/jp_harness_chabsa_v4-8b-decay2m-ipt_v3.1-instruct4_20260103_170756.json` |
| cma_basics | accuracy=0.3421 | correct/total=13/38; error_count=0 | `ft-llm-2026-eval-kakimoto/outputs/JP_harness/cma_basics/jp_harness_cma_basics_v4-8b-decay2m-ipt_v3.1-instruct4_20260103_145609.json` |
| security_sales_1 | accuracy=0.4737 | correct/total=27/57; error_count=0 | `ft-llm-2026-eval-kakimoto/outputs/JP_harness/security_sales_1/jp_harness_security_sales_1_v4-8b-decay2m-ipt_v3.1-instruct4_20260103_145614.json` |
| fp2 | accuracy=0.2989 | correct/total=142/475; error_count=0 | `ft-llm-2026-eval-kakimoto/outputs/JP_harness/fp2/jp_harness_fp2_v4-8b-decay2m-ipt_v3.1-instruct4_20260103_145653.json` |
| cpa_audit | accuracy=0.2764 | correct/total=110/398; error_count=0 | `ft-llm-2026-eval-kakimoto/outputs/JP_harness/cpa_audit/jp_harness_cpa_audit_v4-8b-decay2m-ipt_v3.1-instruct4_20260103_154426.json` |
| fraud_detection | accuracy=0.5223 | correct/total=117/224; error_count=0 | `ft-llm-2026-eval-kakimoto/outputs/edinet_test/fraud_detection/edinet_fraud_detection_20260102_235523.json` |
| earnings_forecast | accuracy=0.3481 | correct/total=157/451; error_count=0 | `ft-llm-2026-eval-kakimoto/outputs/edinet_test/earnings_forecast/edinet_earnings_forecast_20260102_235841.json` |
| industry_prediction | accuracy=0.4597 | correct/total=228/496; error_count=0 | `ft-llm-2026-eval-kakimoto/outputs/edinet_test/industry_prediction/edinet_industry_prediction_20260102_235625.json` |

## 2) チューニング後モデル（phase3-final/eval）

### version1-DPO

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| gsm8k | accuracy=0.5891 | correct/total=777/1319 | `ft-llm-2026-phase3-final/eval/version1-DPO/results/gsm8k/gsm8k_metrics_20260203_221340.json` |
| jdocqa | accuracy=0.2560 | correct/total=301/1176; error_count=11 | `ft-llm-2026-phase3-final/eval/version1-DPO/results/jdocqa/results_20260203_213238.json` |
| chabsa | accuracy=0.8991 | correct/total=6712/7465; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-DPO/results/jp_harness/chabsa/jp_harness_chabsa_merged_model_20260204_012243.json` |
| cma_basics | accuracy=0.5000 | correct/total=19/38; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-DPO/results/jp_harness/cma_basics/jp_harness_cma_basics_merged_model_20260203_213724.json` |
| security_sales_1 | accuracy=0.5088 | correct/total=29/57; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-DPO/results/jp_harness/security_sales_1/jp_harness_security_sales_1_merged_model_20260203_213743.json` |
| fp2 | accuracy=0.3116 | correct/total=148/475; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-DPO/results/jp_harness/fp2/jp_harness_fp2_merged_model_20260203_213940.json` |
| cpa_audit | accuracy=0.2462 | correct/total=98/398; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-DPO/results/jp_harness/cpa_audit/jp_harness_cpa_audit_merged_model_20260203_213848.json` |
| fraud_detection | accuracy=0.5223 | correct/total=117/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-DPO/results/edinet/fraud_detection/edinet_fraud_detection_20260203_211216.json` |
| earnings_forecast | accuracy=0.6519 | correct/total=294/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-DPO/results/edinet/earnings_forecast/edinet_earnings_forecast_20260203_211703.json` |
| industry_prediction | accuracy=0.4133 | correct/total=205/496; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-DPO/results/edinet/industry_prediction/edinet_industry_prediction_20260203_211951.json` |

### version1-DPO-1epoch

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| chabsa | accuracy=0.8993 | correct/total=6713/7465; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-DPO-1epoch/results/jp_harness/chabsa/jp_harness_chabsa_merged_model_20260204_090558.json` |
| cma_basics | accuracy=0.5000 | correct/total=19/38; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-DPO-1epoch/results/jp_harness/cma_basics/jp_harness_cma_basics_merged_model_20260204_090645.json` |
| security_sales_1 | accuracy=0.5088 | correct/total=29/57; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-DPO-1epoch/results/jp_harness/security_sales_1/jp_harness_security_sales_1_merged_model_20260204_090705.json` |
| fp2 | accuracy=0.3053 | correct/total=145/475; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-DPO-1epoch/results/jp_harness/fp2/jp_harness_fp2_merged_model_20260204_090900.json` |
| cpa_audit | accuracy=0.2387 | correct/total=95/398; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-DPO-1epoch/results/jp_harness/cpa_audit/jp_harness_cpa_audit_merged_model_20260204_090810.json` |
| fraud_detection | accuracy=0.5179 | correct/total=116/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-DPO-1epoch/results/edinet/fraud_detection/edinet_fraud_detection_20260204_090041.json` |
| earnings_forecast | accuracy=0.6519 | correct/total=294/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-DPO-1epoch/results/edinet/earnings_forecast/edinet_earnings_forecast_20260204_090528.json` |
| industry_prediction | accuracy=0.4073 | correct/total=202/496; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-DPO-1epoch/results/edinet/industry_prediction/edinet_industry_prediction_20260204_090816.json` |

### version1-SFT

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| gsm8k | accuracy=0.5557 | correct/total=733/1319 | `ft-llm-2026-phase3-final/eval/version1-SFT/results/gsm8k/gsm8k_metrics_20260203_220702.json` |
| jdocqa | accuracy=0.2560 | correct/total=301/1176; error_count=11 | `ft-llm-2026-phase3-final/eval/version1-SFT/results/jdocqa/results_20260203_213254.json` |
| chabsa | accuracy=0.8762 | correct/total=6541/7465; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-SFT/results/jp_harness/chabsa/jp_harness_chabsa_merged_model_20260203_230005.json` |
| cma_basics | accuracy=0.5000 | correct/total=19/38; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-SFT/results/jp_harness/cma_basics/jp_harness_cma_basics_merged_model_20260203_230130.json` |
| security_sales_1 | accuracy=0.4912 | correct/total=28/57; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-SFT/results/jp_harness/security_sales_1/jp_harness_security_sales_1_merged_model_20260203_230207.json` |
| fp2 | accuracy=0.3053 | correct/total=145/475; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-SFT/results/jp_harness/fp2/jp_harness_fp2_merged_model_20260203_230446.json` |
| cpa_audit | accuracy=0.2437 | correct/total=97/398; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-SFT/results/jp_harness/cpa_audit/jp_harness_cpa_audit_merged_model_20260203_230338.json` |
| fraud_detection | accuracy=0.5402 | correct/total=121/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-SFT/results/edinet/fraud_detection/edinet_fraud_detection_20260203_212544.json` |
| earnings_forecast | accuracy=0.6519 | correct/total=294/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-SFT/results/edinet/earnings_forecast/edinet_earnings_forecast_20260203_213048.json` |
| industry_prediction | accuracy=0.4093 | correct/total=203/496; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-SFT/results/edinet/industry_prediction/edinet_industry_prediction_20260203_213346.json` |

### version1-SFT-1epoch

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| chabsa | accuracy=0.8766 | correct/total=6544/7465; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-SFT-1epoch/results/jp_harness/chabsa/jp_harness_chabsa_merged_model_20260204_090523.json` |
| cma_basics | accuracy=0.4737 | correct/total=18/38; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-SFT-1epoch/results/jp_harness/cma_basics/jp_harness_cma_basics_merged_model_20260204_090610.json` |
| security_sales_1 | accuracy=0.4912 | correct/total=28/57; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-SFT-1epoch/results/jp_harness/security_sales_1/jp_harness_security_sales_1_merged_model_20260204_090629.json` |
| fp2 | accuracy=0.3095 | correct/total=147/475; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-SFT-1epoch/results/jp_harness/fp2/jp_harness_fp2_merged_model_20260204_090827.json` |
| cpa_audit | accuracy=0.2462 | correct/total=98/398; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-SFT-1epoch/results/jp_harness/cpa_audit/jp_harness_cpa_audit_merged_model_20260204_090739.json` |
| fraud_detection | accuracy=0.5312 | correct/total=119/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-SFT-1epoch/results/edinet/fraud_detection/edinet_fraud_detection_20260204_085115.json` |
| earnings_forecast | accuracy=0.6519 | correct/total=294/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-SFT-1epoch/results/edinet/earnings_forecast/edinet_earnings_forecast_20260204_085614.json` |
| industry_prediction | accuracy=0.4073 | correct/total=202/496; error_count=0 | `ft-llm-2026-phase3-final/eval/version1-SFT-1epoch/results/edinet/industry_prediction/edinet_industry_prediction_20260204_085912.json` |

### version2-DPO

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| gsm8k | accuracy=0.5868 | correct/total=774/1319 | `ft-llm-2026-phase3-final/eval/version2-DPO/results/gsm8k/gsm8k_metrics_20260203_220614.json` |
| jdocqa | accuracy=0.2236 | correct/total=263/1176; error_count=11 | `ft-llm-2026-phase3-final/eval/version2-DPO/results/jdocqa/results_20260203_213313.json` |
| chabsa | accuracy=0.9293 | correct/total=6937/7465; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-DPO/results/jp_harness/chabsa/jp_harness_chabsa_merged_model_20260203_213631.json` |
| cma_basics | accuracy=0.5263 | correct/total=20/38; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-DPO/results/jp_harness/cma_basics/jp_harness_cma_basics_merged_model_20260203_213717.json` |
| security_sales_1 | accuracy=0.5088 | correct/total=29/57; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-DPO/results/jp_harness/security_sales_1/jp_harness_security_sales_1_merged_model_20260203_213736.json` |
| fp2 | accuracy=0.3116 | correct/total=148/475; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-DPO/results/jp_harness/fp2/jp_harness_fp2_merged_model_20260203_213849.json` |
| cpa_audit | accuracy=0.2638 | correct/total=105/398; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-DPO/results/jp_harness/cpa_audit/jp_harness_cpa_audit_merged_model_20260203_213811.json` |
| fraud_detection | accuracy=0.5223 | correct/total=117/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-DPO/results/edinet/fraud_detection/edinet_fraud_detection_20260203_212428.json` |
| earnings_forecast | accuracy=0.6475 | correct/total=292/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-DPO/results/edinet/earnings_forecast/edinet_earnings_forecast_20260203_212908.json` |
| industry_prediction | accuracy=0.5524 | correct/total=274/496; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-DPO/results/edinet/industry_prediction/edinet_industry_prediction_20260203_213115.json` |

### version2-DPO-1epoch

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| chabsa | accuracy=0.9283 | correct/total=6930/7465; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-DPO-1epoch/results/jp_harness/chabsa/jp_harness_chabsa_merged_model_20260204_090616.json` |
| cma_basics | accuracy=0.5526 | correct/total=21/38; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-DPO-1epoch/results/jp_harness/cma_basics/jp_harness_cma_basics_merged_model_20260204_090700.json` |
| security_sales_1 | accuracy=0.5088 | correct/total=29/57; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-DPO-1epoch/results/jp_harness/security_sales_1/jp_harness_security_sales_1_merged_model_20260204_090718.json` |
| fp2 | accuracy=0.2989 | correct/total=142/475; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-DPO-1epoch/results/jp_harness/fp2/jp_harness_fp2_merged_model_20260204_090831.json` |
| cpa_audit | accuracy=0.2613 | correct/total=104/398; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-DPO-1epoch/results/jp_harness/cpa_audit/jp_harness_cpa_audit_merged_model_20260204_090753.json` |
| fraud_detection | accuracy=0.5402 | correct/total=121/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-DPO-1epoch/results/edinet/fraud_detection/edinet_fraud_detection_20260204_090352.json` |
| earnings_forecast | accuracy=0.6475 | correct/total=292/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-DPO-1epoch/results/edinet/earnings_forecast/edinet_earnings_forecast_20260204_090847.json` |
| industry_prediction | accuracy=0.5524 | correct/total=274/496; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-DPO-1epoch/results/edinet/industry_prediction/edinet_industry_prediction_20260204_091056.json` |

### version2-SFT

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| gsm8k | accuracy=0.5504 | correct/total=726/1319 | `ft-llm-2026-phase3-final/eval/version2-SFT/results/gsm8k/gsm8k_metrics_20260203_220508.json` |
| jdocqa | accuracy=0.2543 | correct/total=299/1176; error_count=11 | `ft-llm-2026-phase3-final/eval/version2-SFT/results/jdocqa/results_20260203_213257.json` |
| chabsa | accuracy=0.9212 | correct/total=6877/7465; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-SFT/results/jp_harness/chabsa/jp_harness_chabsa_merged_model_20260203_213612.json` |
| cma_basics | accuracy=0.5526 | correct/total=21/38; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-SFT/results/jp_harness/cma_basics/jp_harness_cma_basics_merged_model_20260203_213657.json` |
| security_sales_1 | accuracy=0.5088 | correct/total=29/57; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-SFT/results/jp_harness/security_sales_1/jp_harness_security_sales_1_merged_model_20260203_213715.json` |
| fp2 | accuracy=0.3011 | correct/total=143/475; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-SFT/results/jp_harness/fp2/jp_harness_fp2_merged_model_20260203_213827.json` |
| cpa_audit | accuracy=0.2638 | correct/total=105/398; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-SFT/results/jp_harness/cpa_audit/jp_harness_cpa_audit_merged_model_20260203_213749.json` |
| fraud_detection | accuracy=0.4598 | correct/total=103/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-SFT/results/edinet/fraud_detection/edinet_fraud_detection_20260203_211348.json` |
| earnings_forecast | accuracy=0.6519 | correct/total=294/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-SFT/results/edinet/earnings_forecast/edinet_earnings_forecast_20260203_211843.json` |
| industry_prediction | accuracy=0.5887 | correct/total=292/496; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-SFT/results/edinet/industry_prediction/edinet_industry_prediction_20260203_212049.json` |

### version2-SFT-1epoch

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| chabsa | accuracy=0.9219 | correct/total=6882/7465; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-SFT-1epoch/results/jp_harness/chabsa/jp_harness_chabsa_merged_model_20260204_090604.json` |
| cma_basics | accuracy=0.5526 | correct/total=21/38; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-SFT-1epoch/results/jp_harness/cma_basics/jp_harness_cma_basics_merged_model_20260204_090651.json` |
| security_sales_1 | accuracy=0.5088 | correct/total=29/57; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-SFT-1epoch/results/jp_harness/security_sales_1/jp_harness_security_sales_1_merged_model_20260204_090710.json` |
| fp2 | accuracy=0.3116 | correct/total=148/475; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-SFT-1epoch/results/jp_harness/fp2/jp_harness_fp2_merged_model_20260204_090823.json` |
| cpa_audit | accuracy=0.2613 | correct/total=104/398; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-SFT-1epoch/results/jp_harness/cpa_audit/jp_harness_cpa_audit_merged_model_20260204_090745.json` |
| fraud_detection | accuracy=0.4866 | correct/total=109/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-SFT-1epoch/results/edinet/fraud_detection/edinet_fraud_detection_20260204_090058.json` |
| earnings_forecast | accuracy=0.6519 | correct/total=294/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-SFT-1epoch/results/edinet/earnings_forecast/edinet_earnings_forecast_20260204_090613.json` |
| industry_prediction | accuracy=0.5948 | correct/total=295/496; error_count=0 | `ft-llm-2026-phase3-final/eval/version2-SFT-1epoch/results/edinet/industry_prediction/edinet_industry_prediction_20260204_090825.json` |

### version3-DPO

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| jdocqa | accuracy=0.2526 | correct/total=297/1176; error_count=11 | `ft-llm-2026-phase3-final/eval/version3-DPO/results/jdocqa/results_20260204_081952.json` |
| chabsa | accuracy=0.0000 | correct/total=0/7465; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-DPO/results/jp_harness/chabsa/jp_harness_chabsa_merged_model_20260204_084232.json` |
| cma_basics | accuracy=0.0000 | correct/total=0/38; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-DPO/results/jp_harness/cma_basics/jp_harness_cma_basics_merged_model_20260204_084331.json` |
| security_sales_1 | accuracy=0.0000 | correct/total=0/57; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-DPO/results/jp_harness/security_sales_1/jp_harness_security_sales_1_merged_model_20260204_084408.json` |
| fp2 | accuracy=0.0000 | correct/total=0/475; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-DPO/results/jp_harness/fp2/jp_harness_fp2_merged_model_20260204_085030.json` |
| cpa_audit | accuracy=0.0000 | correct/total=0/398; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-DPO/results/jp_harness/cpa_audit/jp_harness_cpa_audit_merged_model_20260204_084704.json` |
| fraud_detection | accuracy=0.0000 | correct/total=0/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-DPO/results/edinet/fraud_detection/edinet_fraud_detection_20260204_080013.json` |
| earnings_forecast | accuracy=0.0000 | correct/total=0/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-DPO/results/edinet/earnings_forecast/edinet_earnings_forecast_20260204_080557.json` |
| industry_prediction | accuracy=0.0000 | correct/total=0/496; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-DPO/results/edinet/industry_prediction/edinet_industry_prediction_20260204_081213.json` |

### version3-DPO-1epoch

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| fraud_detection | accuracy=0.0000 | correct/total=0/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-DPO-1epoch/results/edinet/fraud_detection/edinet_fraud_detection_20260204_091330.json` |
| earnings_forecast | accuracy=0.0000 | correct/total=0/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-DPO-1epoch/results/edinet/earnings_forecast/edinet_earnings_forecast_20260204_091821.json` |
| industry_prediction | accuracy=0.0000 | correct/total=0/496; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-DPO-1epoch/results/edinet/industry_prediction/edinet_industry_prediction_20260204_092324.json` |

### version3-SFT

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| gsm8k | accuracy=0.5527 | correct/total=729/1319 | `ft-llm-2026-phase3-final/eval/version3-SFT/results/gsm8k/gsm8k_metrics_20260204_085228.json` |
| jdocqa | accuracy=0.2687 | correct/total=316/1176; error_count=11 | `ft-llm-2026-phase3-final/eval/version3-SFT/results/jdocqa/results_20260204_081941.json` |
| chabsa | accuracy=0.9219 | correct/total=6882/7465; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-SFT/results/jp_harness/chabsa/jp_harness_chabsa_merged_model_20260204_081231.json` |
| cma_basics | accuracy=0.5526 | correct/total=21/38; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-SFT/results/jp_harness/cma_basics/jp_harness_cma_basics_merged_model_20260204_081316.json` |
| security_sales_1 | accuracy=0.5088 | correct/total=29/57; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-SFT/results/jp_harness/security_sales_1/jp_harness_security_sales_1_merged_model_20260204_081335.json` |
| fp2 | accuracy=0.3116 | correct/total=148/475; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-SFT/results/jp_harness/fp2/jp_harness_fp2_merged_model_20260204_081447.json` |
| cpa_audit | accuracy=0.2563 | correct/total=102/398; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-SFT/results/jp_harness/cpa_audit/jp_harness_cpa_audit_merged_model_20260204_081409.json` |
| fraud_detection | accuracy=0.4821 | correct/total=108/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-SFT/results/edinet/fraud_detection/edinet_fraud_detection_20260204_075828.json` |
| earnings_forecast | accuracy=0.6519 | correct/total=294/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-SFT/results/edinet/earnings_forecast/edinet_earnings_forecast_20260204_080349.json` |
| industry_prediction | accuracy=0.5927 | correct/total=294/496; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-SFT/results/edinet/industry_prediction/edinet_industry_prediction_20260204_080606.json` |

### version3-SFT-1epoch

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| fraud_detection | accuracy=0.0000 | correct/total=0/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-SFT-1epoch/results/edinet/fraud_detection/edinet_fraud_detection_20260204_090816.json` |
| earnings_forecast | accuracy=0.0000 | correct/total=0/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-SFT-1epoch/results/edinet/earnings_forecast/edinet_earnings_forecast_20260204_091327.json` |
| industry_prediction | accuracy=0.0000 | correct/total=0/496; error_count=0 | `ft-llm-2026-phase3-final/eval/version3-SFT-1epoch/results/edinet/industry_prediction/edinet_industry_prediction_20260204_091913.json` |

### version4-DPO

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| jdocqa | accuracy=0.2551 | correct/total=300/1176; error_count=11 | `ft-llm-2026-phase3-final/eval/version4-DPO/results/jdocqa/results_20260204_082021.json` |
| chabsa | accuracy=0.8823 | correct/total=6586/7465; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-DPO/results/jp_harness/chabsa/jp_harness_chabsa_merged_model_20260204_081710.json` |
| cma_basics | accuracy=0.4737 | correct/total=18/38; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-DPO/results/jp_harness/cma_basics/jp_harness_cma_basics_merged_model_20260204_081755.json` |
| security_sales_1 | accuracy=0.5088 | correct/total=29/57; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-DPO/results/jp_harness/security_sales_1/jp_harness_security_sales_1_merged_model_20260204_081815.json` |
| fp2 | accuracy=0.2821 | correct/total=134/475; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-DPO/results/jp_harness/fp2/jp_harness_fp2_merged_model_20260204_081943.json` |
| cpa_audit | accuracy=0.2412 | correct/total=96/398; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-DPO/results/jp_harness/cpa_audit/jp_harness_cpa_audit_merged_model_20260204_081858.json` |
| fraud_detection | accuracy=0.5223 | correct/total=117/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-DPO/results/edinet/fraud_detection/edinet_fraud_detection_20260204_081129.json` |
| earnings_forecast | accuracy=0.6519 | correct/total=294/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-DPO/results/edinet/earnings_forecast/edinet_earnings_forecast_20260204_081615.json` |
| industry_prediction | accuracy=0.4617 | correct/total=229/496; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-DPO/results/edinet/industry_prediction/edinet_industry_prediction_20260204_081904.json` |

### version4-DPO-1epoch

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| chabsa | accuracy=0.8861 | correct/total=6615/7465; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-DPO-1epoch/results/jp_harness/chabsa/jp_harness_chabsa_merged_model_20260204_091056.json` |
| cma_basics | accuracy=0.4737 | correct/total=18/38; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-DPO-1epoch/results/jp_harness/cma_basics/jp_harness_cma_basics_merged_model_20260204_091141.json` |
| security_sales_1 | accuracy=0.5088 | correct/total=29/57; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-DPO-1epoch/results/jp_harness/security_sales_1/jp_harness_security_sales_1_merged_model_20260204_091202.json` |
| fp2 | accuracy=0.2821 | correct/total=134/475; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-DPO-1epoch/results/jp_harness/fp2/jp_harness_fp2_merged_model_20260204_091335.json` |
| cpa_audit | accuracy=0.2362 | correct/total=94/398; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-DPO-1epoch/results/jp_harness/cpa_audit/jp_harness_cpa_audit_merged_model_20260204_091247.json` |
| fraud_detection | accuracy=0.5536 | correct/total=124/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-DPO-1epoch/results/edinet/fraud_detection/edinet_fraud_detection_20260204_091558.json` |
| earnings_forecast | accuracy=0.6519 | correct/total=294/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-DPO-1epoch/results/edinet/earnings_forecast/edinet_earnings_forecast_20260204_092056.json` |
| industry_prediction | accuracy=0.4617 | correct/total=229/496; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-DPO-1epoch/results/edinet/industry_prediction/edinet_industry_prediction_20260204_092351.json` |

### version4-SFT

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| gsm8k | accuracy=0.5451 | correct/total=719/1319 | `ft-llm-2026-phase3-final/eval/version4-SFT/results/gsm8k/gsm8k_metrics_20260204_085454.json` |
| jdocqa | accuracy=0.2219 | correct/total=261/1176; error_count=11 | `ft-llm-2026-phase3-final/eval/version4-SFT/results/jdocqa/results_20260204_082009.json` |
| chabsa | accuracy=0.3902 | correct/total=2913/7465; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-SFT/results/jp_harness/chabsa/jp_harness_chabsa_merged_model_20260204_083439.json` |
| cma_basics | accuracy=0.4474 | correct/total=17/38; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-SFT/results/jp_harness/cma_basics/jp_harness_cma_basics_merged_model_20260204_083524.json` |
| security_sales_1 | accuracy=0.4912 | correct/total=28/57; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-SFT/results/jp_harness/security_sales_1/jp_harness_security_sales_1_merged_model_20260204_083542.json` |
| fp2 | accuracy=0.3032 | correct/total=144/475; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-SFT/results/jp_harness/fp2/jp_harness_fp2_merged_model_20260204_083732.json` |
| cpa_audit | accuracy=0.2136 | correct/total=85/398; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-SFT/results/jp_harness/cpa_audit/jp_harness_cpa_audit_merged_model_20260204_083651.json` |
| fraud_detection | accuracy=0.5089 | correct/total=114/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-SFT/results/edinet/fraud_detection/edinet_fraud_detection_20260204_080248.json` |
| earnings_forecast | accuracy=0.6519 | correct/total=294/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-SFT/results/edinet/earnings_forecast/edinet_earnings_forecast_20260204_080739.json` |
| industry_prediction | accuracy=0.2601 | correct/total=129/496; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-SFT/results/edinet/industry_prediction/edinet_industry_prediction_20260204_081020.json` |

### version4-SFT-1epoch

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| fraud_detection | accuracy=0.4866 | correct/total=109/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-SFT-1epoch/results/edinet/fraud_detection/edinet_fraud_detection_20260204_091327.json` |
| earnings_forecast | accuracy=0.6519 | correct/total=294/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-SFT-1epoch/results/edinet/earnings_forecast/edinet_earnings_forecast_20260204_091844.json` |
| industry_prediction | accuracy=0.2540 | correct/total=126/496; error_count=0 | `ft-llm-2026-phase3-final/eval/version4-SFT-1epoch/results/edinet/industry_prediction/edinet_industry_prediction_20260204_092147.json` |

### version5-DPO

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| gsm8k | accuracy=0.5997 | correct/total=791/1319 | `ft-llm-2026-phase3-final/eval/version5-DPO/results/gsm8k/gsm8k_metrics_20260204_084956.json` |
| jdocqa | accuracy=0.2457 | correct/total=289/1176; error_count=11 | `ft-llm-2026-phase3-final/eval/version5-DPO/results/jdocqa/results_20260204_082021.json` |
| chabsa | accuracy=0.8928 | correct/total=6665/7465; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-DPO/results/jp_harness/chabsa/jp_harness_chabsa_merged_model_20260204_081306.json` |
| cma_basics | accuracy=0.5000 | correct/total=19/38; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-DPO/results/jp_harness/cma_basics/jp_harness_cma_basics_merged_model_20260204_081352.json` |
| security_sales_1 | accuracy=0.5088 | correct/total=29/57; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-DPO/results/jp_harness/security_sales_1/jp_harness_security_sales_1_merged_model_20260204_081412.json` |
| fp2 | accuracy=0.3179 | correct/total=151/475; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-DPO/results/jp_harness/fp2/jp_harness_fp2_merged_model_20260204_081527.json` |
| cpa_audit | accuracy=0.2186 | correct/total=87/398; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-DPO/results/jp_harness/cpa_audit/jp_harness_cpa_audit_merged_model_20260204_081447.json` |
| fraud_detection | accuracy=0.5134 | correct/total=115/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-DPO/results/edinet/fraud_detection/edinet_fraud_detection_20260204_081445.json` |
| earnings_forecast | accuracy=0.6519 | correct/total=294/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-DPO/results/edinet/earnings_forecast/edinet_earnings_forecast_20260204_082002.json` |
| industry_prediction | accuracy=0.3952 | correct/total=196/496; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-DPO/results/edinet/industry_prediction/edinet_industry_prediction_20260204_082337.json` |

### version5-DPO-1epoch

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| chabsa | accuracy=0.8991 | correct/total=6712/7465; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-DPO-1epoch/results/jp_harness/chabsa/jp_harness_chabsa_merged_model_20260204_091633.json` |
| cma_basics | accuracy=0.5000 | correct/total=19/38; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-DPO-1epoch/results/jp_harness/cma_basics/jp_harness_cma_basics_merged_model_20260204_091719.json` |
| security_sales_1 | accuracy=0.5088 | correct/total=29/57; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-DPO-1epoch/results/jp_harness/security_sales_1/jp_harness_security_sales_1_merged_model_20260204_091737.json` |
| fp2 | accuracy=0.3095 | correct/total=147/475; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-DPO-1epoch/results/jp_harness/fp2/jp_harness_fp2_merged_model_20260204_091852.json` |
| cpa_audit | accuracy=0.2186 | correct/total=87/398; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-DPO-1epoch/results/jp_harness/cpa_audit/jp_harness_cpa_audit_merged_model_20260204_091812.json` |
| fraud_detection | accuracy=0.4955 | correct/total=111/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-DPO-1epoch/results/edinet/fraud_detection/edinet_fraud_detection_20260204_092432.json` |

### version5-SFT

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| gsm8k | accuracy=0.5451 | correct/total=719/1319 | `ft-llm-2026-phase3-final/eval/version5-SFT/results/gsm8k/gsm8k_metrics_20260204_090009.json` |
| jdocqa | accuracy=0.2594 | correct/total=305/1176; error_count=11 | `ft-llm-2026-phase3-final/eval/version5-SFT/results/jdocqa/results_20260204_082015.json` |
| chabsa | accuracy=0.8829 | correct/total=6591/7465; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-SFT/results/jp_harness/chabsa/jp_harness_chabsa_merged_model_20260204_081438.json` |
| cma_basics | accuracy=0.5263 | correct/total=20/38; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-SFT/results/jp_harness/cma_basics/jp_harness_cma_basics_merged_model_20260204_081522.json` |
| security_sales_1 | accuracy=0.4912 | correct/total=28/57; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-SFT/results/jp_harness/security_sales_1/jp_harness_security_sales_1_merged_model_20260204_081541.json` |
| fp2 | accuracy=0.3053 | correct/total=145/475; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-SFT/results/jp_harness/fp2/jp_harness_fp2_merged_model_20260204_081659.json` |
| cpa_audit | accuracy=0.2211 | correct/total=88/398; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-SFT/results/jp_harness/cpa_audit/jp_harness_cpa_audit_merged_model_20260204_081617.json` |
| fraud_detection | accuracy=0.5089 | correct/total=114/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-SFT/results/edinet/fraud_detection/edinet_fraud_detection_20260204_081137.json` |
| earnings_forecast | accuracy=0.6519 | correct/total=294/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-SFT/results/edinet/earnings_forecast/edinet_earnings_forecast_20260204_081627.json` |
| industry_prediction | accuracy=0.4577 | correct/total=227/496; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-SFT/results/edinet/industry_prediction/edinet_industry_prediction_20260204_081920.json` |

### version5-SFT-1epoch

| Task | 主指標 | 補助指標 | 使用ファイル |
|---|---:|---|---|
| chabsa | accuracy=0.8825 | correct/total=6588/7465; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-SFT-1epoch/results/jp_harness/chabsa/jp_harness_chabsa_merged_model_20260204_091401.json` |
| cma_basics | accuracy=0.5263 | correct/total=20/38; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-SFT-1epoch/results/jp_harness/cma_basics/jp_harness_cma_basics_merged_model_20260204_091526.json` |
| security_sales_1 | accuracy=0.4912 | correct/total=28/57; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-SFT-1epoch/results/jp_harness/security_sales_1/jp_harness_security_sales_1_merged_model_20260204_091600.json` |
| fp2 | accuracy=0.2968 | correct/total=141/475; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-SFT-1epoch/results/jp_harness/fp2/jp_harness_fp2_merged_model_20260204_091752.json` |
| cpa_audit | accuracy=0.2236 | correct/total=89/398; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-SFT-1epoch/results/jp_harness/cpa_audit/jp_harness_cpa_audit_merged_model_20260204_091652.json` |
| fraud_detection | accuracy=0.5223 | correct/total=117/224; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-SFT-1epoch/results/edinet/fraud_detection/edinet_fraud_detection_20260204_092401.json` |
| earnings_forecast | accuracy=0.6519 | correct/total=294/451; error_count=0 | `ft-llm-2026-phase3-final/eval/version5-SFT-1epoch/results/edinet/earnings_forecast/edinet_earnings_forecast_20260204_092836.json` |

## 3) 参考: チューニング後モデル内のタスク別ベスト

| Task | ベストモデル | 指標 | 値 |
|---|---|---|---:|
| gsm8k | version5-DPO | accuracy | 0.5997 |
| jdocqa | version3-SFT | accuracy | 0.2687 |
| chabsa | version2-DPO | accuracy | 0.9293 |
| cma_basics | version2-DPO-1epoch | accuracy | 0.5526 |
| security_sales_1 | version1-DPO | accuracy | 0.5088 |
| fp2 | version5-DPO | accuracy | 0.3179 |
| cpa_audit | version2-DPO | accuracy | 0.2638 |
| fraud_detection | version4-DPO-1epoch | accuracy | 0.5536 |
| earnings_forecast | version1-DPO | accuracy | 0.6519 |
| industry_prediction | version2-SFT-1epoch | accuracy | 0.5948 |

## 4) 比較表（タスク×モデル）

- 値は各モデル・各タスクにおける最新評価JSONの主指標（主にaccuracy）です。

| Task | baseline(v4-8b) | version1-DPO | version1-DPO-1epoch | version1-SFT | version1-SFT-1epoch | version2-DPO | version2-DPO-1epoch | version2-SFT | version2-SFT-1epoch | version3-DPO | version3-DPO-1epoch | version3-SFT | version3-SFT-1epoch | version4-DPO | version4-DPO-1epoch | version4-SFT | version4-SFT-1epoch | version5-DPO | version5-DPO-1epoch | version5-SFT | version5-SFT-1epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gsm8k | 0.5845 | 0.5891 | - | 0.5557 | - | 0.5868 | - | 0.5504 | - | - | - | 0.5527 | - | - | - | 0.5451 | - | 0.5997 | - | 0.5451 | - |
| jdocqa | 0.0000 | 0.2560 | - | 0.2560 | - | 0.2236 | - | 0.2543 | - | 0.2526 | - | 0.2687 | - | 0.2551 | - | 0.2219 | - | 0.2457 | - | 0.2594 | - |
| chabsa | 0.8591 | 0.8991 | 0.8993 | 0.8762 | 0.8766 | 0.9293 | 0.9283 | 0.9212 | 0.9219 | 0.0000 | - | 0.9219 | - | 0.8823 | 0.8861 | 0.3902 | - | 0.8928 | 0.8991 | 0.8829 | 0.8825 |
| cma_basics | 0.3421 | 0.5000 | 0.5000 | 0.5000 | 0.4737 | 0.5263 | 0.5526 | 0.5526 | 0.5526 | 0.0000 | - | 0.5526 | - | 0.4737 | 0.4737 | 0.4474 | - | 0.5000 | 0.5000 | 0.5263 | 0.5263 |
| security_sales_1 | 0.4737 | 0.5088 | 0.5088 | 0.4912 | 0.4912 | 0.5088 | 0.5088 | 0.5088 | 0.5088 | 0.0000 | - | 0.5088 | - | 0.5088 | 0.5088 | 0.4912 | - | 0.5088 | 0.5088 | 0.4912 | 0.4912 |
| fp2 | 0.2989 | 0.3116 | 0.3053 | 0.3053 | 0.3095 | 0.3116 | 0.2989 | 0.3011 | 0.3116 | 0.0000 | - | 0.3116 | - | 0.2821 | 0.2821 | 0.3032 | - | 0.3179 | 0.3095 | 0.3053 | 0.2968 |
| cpa_audit | 0.2764 | 0.2462 | 0.2387 | 0.2437 | 0.2462 | 0.2638 | 0.2613 | 0.2638 | 0.2613 | 0.0000 | - | 0.2563 | - | 0.2412 | 0.2362 | 0.2136 | - | 0.2186 | 0.2186 | 0.2211 | 0.2236 |
| fraud_detection | 0.5223 | 0.5223 | 0.5179 | 0.5402 | 0.5312 | 0.5223 | 0.5402 | 0.4598 | 0.4866 | 0.0000 | 0.0000 | 0.4821 | 0.0000 | 0.5223 | 0.5536 | 0.5089 | 0.4866 | 0.5134 | 0.4955 | 0.5089 | 0.5223 |
| earnings_forecast | 0.3481 | 0.6519 | 0.6519 | 0.6519 | 0.6519 | 0.6475 | 0.6475 | 0.6519 | 0.6519 | 0.0000 | 0.0000 | 0.6519 | 0.0000 | 0.6519 | 0.6519 | 0.6519 | 0.6519 | 0.6519 | - | 0.6519 | 0.6519 |
| industry_prediction | 0.4597 | 0.4133 | 0.4073 | 0.4093 | 0.4073 | 0.5524 | 0.5524 | 0.5887 | 0.5948 | 0.0000 | 0.0000 | 0.5927 | 0.0000 | 0.4617 | 0.4617 | 0.2601 | 0.2540 | 0.3952 | - | 0.4577 | - |
