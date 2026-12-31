# Hierarchical multimodal learning for eye tracking classification of Dyslexia, ADHD and ASD

[English](README.md)

本套件以分層多模態模型進行受試者層級的眼動分類，支援 Dyslexia（ETDD70）、ADHD 與 ASD。前處理將眼動資料轉為三張 maps 與 12 項 scalar features，再以公開權重預測或自行訓練模型。

套件提供五項二分類任務、六種輸入條件及各五折權重，共 150 份 checkpoint。三個資料集均支援前處理、訓練與分類；IG 及配對事件移除適用於 Dyslexia、ADHD 的完整多模態模型。

還沒有研究資料時，安裝後可先執行[快速試用](#快速試用)，了解 CSV 摘要的輸入與輸出。

| 目標 | 操作順序 |
|---|---|
| [使用公開權重](#使用公開權重) | 準備資料 → 安裝 → 前處理 → 匯出預測 → 選擇 IG 或事件移除 → CSV 摘要 |
| [自行訓練](#自行訓練) | 準備資料 → 安裝 → 前處理 → 訓練 → 使用保存的預測進行分析 |

- [開始之前](#開始之前)
- [安裝](#安裝)
- [前處理](#前處理)
- [使用公開權重](#使用公開權重)
- [執行全部五折](#執行全部五折)
- [自行訓練](#自行訓練)
- [基準模型與其他分析](#基準模型與其他分析)
- [選用疊圖](#選用疊圖)
- [合成範例](#合成範例)
- [資料格式與方法規則](#資料格式與方法規則)
- [權重與流程架構](#權重與流程架構)
- [查詢參數](#查詢參數)

## 開始之前

研究資料與刺激圖片須依來源授權另行取得。請先確認手上的資料符合對應格式：

| 資料集 | 前處理需要的輸入 |
|---|---|
| Dyslexia | 解壓縮後的 ETDD70 根目錄，包含標籤及 T1／T4／T5 事件檔 |
| ADHD | 已含文字行與詞標註的 fixation CSV |
| ASD | 含 `Metadata_Participants.csv` 與 `Eye-tracking Output/` 的資料夾 |

取得方式、必要欄位與資料夾結構見[原始資料格式](#原始資料格式)。刺激圖片供 ADHD 亞型訓練及[選用疊圖](#選用疊圖)使用。

所有指令均從含 `preprocess.py` 的套件根目錄執行，`/path/to/...` 請換成實際路徑。前處理、預測、XAI 與摘要請指定尚未存在的輸出目錄，並保留完整輸出供後續步驟讀取；訓練另依續訓規則處理。

## 安裝

使用 Python 3.12。先選擇 **CPU 或 CUDA 其中一種** PyTorch 安裝方式。

CPU：

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
```

CUDA 12.4：

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

再安裝其餘相依套件：

```bash
python -m pip install -r requirements.txt
python -m pip check
```

前處理只需 CPU。OpenCV 使用 `opencv-python-headless`，不要另裝 `opencv-python`。眼動資料、GPU 驅動與所需字型需另行準備。

## 前處理

將原始眼動資料轉為後續模型使用的 maps、scalar features 與資料索引。選擇資料集對應的命令：

```bash
python preprocess.py --dataset adhd --input /path/to/adhd.csv --output outputs/adhd
python preprocess.py --dataset dyslexia --input /path/to/ETDD70 --output outputs/dyslexia
python preprocess.py --dataset asd --input /path/to/ASD --output outputs/asd
```

結果存於指定的 `outputs/<dataset>/`。後續指令使用其中自動產生的 `manifest.csv`，它記錄受試者、內容、標籤、特徵與 tensor 路徑。

| 輸出 | 用途 |
|---|---|
| `manifest.csv`、`tensors/*.npz` | 資料索引與數值 maps |
| `provenance.json`、`config_used.json` | 來源與設定紀錄 |
| `qc.csv`、`quality_summary.csv`、`exclusions.csv` | 品質計數與排除紀錄 |

先檢查資料可加 `--check-only`，此時不需 `--output`；另存預覽可加 `--save-previews`。預覽圖不改變 tensor。螢幕尺寸與表徵設定見 `configs/`；使用公開權重時須符合原輸入規格。

## 使用公開權重

以下接續 Dyslexia 前處理結果，示範**完整多模態第 0 折的原測試資料**。同一折資料夾內的權重與校驗檔須一起使用，`--compatibility` 用來確認兩者相符。

匯出預測後，可選擇 IG、事件移除或兩者都執行，再產生對應摘要。ASD 與消融權重可沿用預測匯出方式；以下兩種 XAI 僅適用完整多模態閱讀模型。使用相容的新資料時，請先閱讀[模式說明](#分析相容的新資料)。

### 1. 匯出預測

載入公開權重，取得該折測試受試者的分類機率與結果，供後續 XAI 使用。

```bash
python -m checkpointing.export_test_predictions \
  --checkpoint checkpoints/dyslexia/multimodal/fold_0/best_loss.pt \
  --compatibility checkpoints/dyslexia/multimodal/fold_0/legacy_compatibility.json \
  --manifest outputs/dyslexia/manifest.csv \
  --output predictions/dyslexia/fold_0 --mode reproduce
```

結果位於 `predictions/dyslexia/fold_0/`。`test_predictions.csv` 保存機率、分類結果與 TN／TP／FP／FN 分組；`provenance.json` 記錄這次預測使用的權重與資料，請一起保留。

### 2A. 計算 IG

計算各張 map 與 scalar features 對模型陽性類別分數的貢獻。

```bash
python explain.py ig \
  --checkpoint checkpoints/dyslexia/multimodal/fold_0/best_loss.pt \
  --compatibility checkpoints/dyslexia/multimodal/fold_0/legacy_compatibility.json \
  --manifest outputs/dyslexia/manifest.csv \
  --predictions predictions/dyslexia/fold_0/test_predictions.csv \
  --output xai/dyslexia/fold_0 --mode reproduce
```

結果位於 `xai/dyslexia/fold_0/`。每人的 `joint_ig.npz` 保存完整像素與 scalar 歸因；整次分析的 `content_signed_ig.csv` 則供下一步產生摘要。

### 2B. 執行配對事件移除

比較移除不同眼動事件後，模型分數如何改變。此分析可獨立於 IG 執行，讀取預測及原始眼動事件，以重建移除後的 map。

```bash
python explain.py removal \
  --checkpoint checkpoints/dyslexia/multimodal/fold_0/best_loss.pt \
  --compatibility checkpoints/dyslexia/multimodal/fold_0/legacy_compatibility.json \
  --manifest outputs/dyslexia/manifest.csv \
  --predictions predictions/dyslexia/fold_0/test_predictions.csv \
  --source /path/to/ETDD70 \
  --output xai/dyslexia/fold_0_removal --mode reproduce
```

結果位於 `xai/dyslexia/fold_0_removal/`。`content_means.csv` 保存每人各任務的平均移除效果，供下一步摘要使用；`trials.csv` 與 `coverage.csv` 保留逐次結果及配對覆蓋率。比較條件見[配對移除與缺失值](#配對移除與缺失值)。

### 3. 產生 CSV 摘要

將前一步結果整理為受試者與群組統計。完成 IG 時執行第一個命令；完成事件移除時執行第二個。兩者分別讀取目錄及子目錄中的 `content_signed_ig.csv`、`content_means.csv`，也可直接指定一份 CSV；同一筆結果只納入一次。

```bash
python -m reporting.summarize_ig --dataset dyslexia \
  --input xai/dyslexia --output outputs/dyslexia_ig_summary
```

```bash
python -m reporting.removal --dataset dyslexia \
  --input xai/dyslexia --output outputs/dyslexia_removal_summary
```

摘要分別存於 `outputs/dyslexia_ig_summary/` 與 `outputs/dyslexia_removal_summary/`。兩者均有受試者層級的 `participant_summary.csv`、群組統計的 `group_summary.csv` 及來源紀錄 `provenance.json`。

IG 另產生 `ig_median_summary.csv`，以四位小數呈現 TN／TP 各輸入分支的中位數，方便比較整體歸因；完整空間分佈仍保留在前一步的 NPZ。

### 改用 ADHD 或其他折次

| 任務名稱 | 分類對象 | 完整多模態權重目錄 |
|---|---|---|
| `merged` | Control 與全部 ADHD | `checkpoints/adhd/merged/multimodal/` |
| `control-vs-c` | Control 與 ADHD-C | `checkpoints/adhd/control-vs-c/multimodal/` |
| `control-vs-i` | Control 與 ADHD-I | `checkpoints/adhd/control-vs-i/multimodal/` |

ADHD 三項任務共用 `outputs/adhd/manifest.csv`；事件移除的 `--source` 改為原始 ADHD CSV。各模型的預測與 XAI 結果使用獨立目錄。

ADHD 的兩種 XAI 摘要均加上 `--dataset adhd`，並以 `--input merged=/path/to/results` 指定模型；可在同一 `--input` 後加入 `control-vs-c=PATH`、`control-vs-i=PATH`。不需新增 CSV 的 `task` 欄；已有該欄時須與指定名稱一致。

五折批次操作見[執行全部五折](#執行全部五折)。每折使用對應權重、相容性紀錄與預測；每人只納入其原測試折結果。

### 執行全部五折

以下 Bash 範例以 Dyslexia 完整多模態模型為例，依序執行 `fold_0` 至 `fold_4`。先完成前處理及五折預測匯出，再選擇執行 IG、事件移除或兩者。每段遇到錯誤即停止。

結果另存於 `predictions/dyslexia_all_folds/` 與 `xai/dyslexia_all_folds/`，可與前面的單折範例分開。請使用尚未存在的各折輸出目錄；有可用的 NVIDIA GPU 時，可在下列三種 Python 命令加上 `--device cuda`，預設使用 CPU。

#### 五折預測匯出

```bash
(
  for fold in 0 1 2 3 4; do
    python -m checkpointing.export_test_predictions \
      --checkpoint "checkpoints/dyslexia/multimodal/fold_${fold}/best_loss.pt" \
      --compatibility "checkpoints/dyslexia/multimodal/fold_${fold}/legacy_compatibility.json" \
      --manifest outputs/dyslexia/manifest.csv \
      --output "predictions/dyslexia_all_folds/fold_${fold}" \
      --mode reproduce || exit 1
  done
)
```

各折的 `test_predictions.csv` 保存在對應的 `predictions/dyslexia_all_folds/fold_<n>/`。

#### 五折 IG

```bash
(
  for fold in 0 1 2 3 4; do
    python explain.py ig \
      --checkpoint "checkpoints/dyslexia/multimodal/fold_${fold}/best_loss.pt" \
      --compatibility "checkpoints/dyslexia/multimodal/fold_${fold}/legacy_compatibility.json" \
      --manifest outputs/dyslexia/manifest.csv \
      --predictions "predictions/dyslexia_all_folds/fold_${fold}/test_predictions.csv" \
      --output "xai/dyslexia_all_folds/ig/fold_${fold}" \
      --mode reproduce || exit 1
  done
)
```

各折的完整歸因與 `content_signed_ig.csv` 存於 `xai/dyslexia_all_folds/ig/fold_<n>/`。

#### 五折事件移除

此迴圈使用五折預測與原始事件，可獨立於 IG 執行。將 `--source` 換成 ETDD70 的實際位置。

```bash
(
  for fold in 0 1 2 3 4; do
    python explain.py removal \
      --checkpoint "checkpoints/dyslexia/multimodal/fold_${fold}/best_loss.pt" \
      --compatibility "checkpoints/dyslexia/multimodal/fold_${fold}/legacy_compatibility.json" \
      --manifest outputs/dyslexia/manifest.csv \
      --predictions "predictions/dyslexia_all_folds/fold_${fold}/test_predictions.csv" \
      --source /path/to/ETDD70 \
      --output "xai/dyslexia_all_folds/removal/fold_${fold}" \
      --mode reproduce || exit 1
  done
)
```

各折的 `content_means.csv`、逐次結果與覆蓋率存於 `xai/dyslexia_all_folds/removal/fold_<n>/`。

#### 彙整五折結果

確認所選分析的五折均完成後，以其共同父目錄產生一次摘要。只執行已完成分析所對應的命令：

```bash
python -m reporting.summarize_ig --dataset dyslexia \
  --input xai/dyslexia_all_folds/ig --output outputs/dyslexia_all_folds_ig_summary
python -m reporting.removal --dataset dyslexia \
  --input xai/dyslexia_all_folds/removal --output outputs/dyslexia_all_folds_removal_summary
```

摘要會讀取各折子目錄；請只納入這次五折結果，避免混入先前單折或重複執行的資料。改用 ADHD 時，依上方任務表替換權重、manifest 與原始事件路徑，各任務使用獨立輸出目錄，摘要採 `--dataset adhd --input TASK=PATH`。

### 分析相容的新資料

公開權重預設 `--mode reproduce`，要求原研究資料指紋與該折測試受試者。`--mode new-data` 則分析所提供的相容、有診斷標籤資料；前處理、預測匯出與 XAI 都須使用同一模式。

新資料仍須符合原材料、事件格式、特徵順序與座標系統；Dyslexia 可提供部分受試者或 T1／T4／T5 任務。ADHD 原始輸入仍須符合[文章結構要求](#原始資料格式)。正規化與移除門檻沿用原訓練折數值。輸出仍名為 `test_predictions.csv`，不表示新受試者原本屬於測試組，也不代表已完成外部驗證。

## 自行訓練

完成前處理後，可使用根目錄的 `train.py` 訓練模型。ADHD 先建立共用切分，讓三項任務沿用相同受試者角色：

```bash
python train.py splits --dataset adhd --manifest outputs/adhd/manifest.csv --output adhd_splits.json
```

依需要選擇任務：

```bash
python train.py train --task dyslexia --manifest outputs/dyslexia/manifest.csv --output-dir runs
python train.py train --task asd --manifest outputs/asd/manifest.csv --output-dir runs
python train.py train --task merged --manifest outputs/adhd/manifest.csv --splits adhd_splits.json --output-dir runs
python train.py train --task control-vs-c --manifest outputs/adhd/manifest.csv \
  --splits adhd_splits.json --source /path/to/adhd.csv --stimuli /path/to/stimuli --output-dir runs
python train.py train --task control-vs-i --manifest outputs/adhd/manifest.csv \
  --splits adhd_splits.json --source /path/to/adhd.csv --stimuli /path/to/stimuli --output-dir runs
```

ADHD 亞型訓練使用類別平衡抽樣與座標擾動，另需原始 CSV 與刺激 PNG；驗證與測試不做增強。預設輸入為 `multimodal`，其他條件是 `maps-only`、`scalars-only`、`map1`、`map2`、`map3`。`--fold 0` 只跑一折；`--prepare-only` 只驗證及準備資料；`--dry-run` 核對輸入並顯示命令。

實驗預設存於 `runs/<task>-<input>/`，含 `splits.json` 及各折的 `best_checkpoint.pt`、`normalization.json`、`test_predictions.csv` 與評估結果。模型設定見 `modeling/profiles.json`。

自行訓練的完整多模態閱讀模型可直接使用保存的預測進行 XAI，以 `--experiment` 取代 `--compatibility`，兩者擇一：

```bash
python explain.py ig \
  --checkpoint runs/dyslexia-multimodal/fold_0/best_checkpoint.pt \
  --experiment runs/dyslexia-multimodal \
  --manifest outputs/dyslexia/manifest.csv \
  --predictions runs/dyslexia-multimodal/fold_0/test_predictions.csv \
  --output xai/dyslexia_new/fold_0 --mode reproduce
```

事件移除採相同替換方式，另提供 `--source`。自行訓練權重目前只支援 `reproduce` 的保存測試折流程；`new-data` 需使用附相容性紀錄的公開權重。

## 基準模型與其他分析

### Scalar 基準模型

以相同五折切分訓練 LR、SVM 與 RF：

```bash
python -m modeling.train_baselines --dataset dyslexia --task binary \
  --manifest outputs/dyslexia/manifest.csv \
  --splits runs/dyslexia-multimodal/splits.json \
  --feature-mode mean --output analyses/dyslexia_ml_mean
```

`--feature-mode mean` 對每人的可用內容等權平均；`content` 則依固定內容順序串接，兩種條件分開執行。輸出包含每個模型各折的預測、保存模型與選模紀錄。Dyslexia／ASD 使用 `--task binary`；ADHD 使用三個任務名稱之一。ADHD 亞型需提供完整 cohort 的共同切分。

### 效能比較與摘要

先準備每個模型的五折測試預測，再計算指標與統計區間。範例中的 Maps-only 路徑需指向已完成的對應實驗：

```bash
python -m analysis.report --task dyslexia \
  --models Multimodal=runs/dyslexia-multimodal Maps-only=/path/to/maps_only LR-average=analyses/dyslexia_ml_mean/lr \
  --reference Multimodal --output analyses/dyslexia_report
```

主要輸出為 `fold_metrics.csv`、`conditional_intervals.csv`、`paired_auroc.csv`、機率品質指標與 `calibration_bins.csv`。各模型須有相同的測試受試者、標籤與切分；模型名稱由 `--models NAME=PATH` 指定。

再將逐折指標彙整成比較表：

```bash
python -m reporting.performance \
  --input dyslexia=analyses/dyslexia_report \
  --reference Multimodal --baseline-models LR-average \
  --input-models Multimodal Maps-only \
  --output outputs/dyslexia_performance_summary
```

輸出 `model_summary.csv`、`classification_table.csv`、`ablation_table.csv` 及來源紀錄。模型名稱須與上一個命令一致；省略 `--baseline-models` 即不選最高 baseline。此命令依五折平均測試 AUROC 選擇呈現的 baseline，同分依清單順序，不重新選模或進行檢定。

### 眼動行為分析與摘要

此分析讀取原始閱讀事件與切分，計算診斷組的事件比例。ADHD 使用 merged 模型的完整 cohort 切分：

```bash
python -m analysis.behavior --dataset adhd --source /path/to/adhd.csv \
  --manifest outputs/adhd/manifest.csv --splits adhd_splits.json \
  --output analyses/adhd_behavior
```

再以其 `participant_content.csv` 產生摘要：

```bash
python -m reporting.behavior --dataset adhd \
  --input analyses/adhd_behavior --output outputs/adhd_behavior_summary
```

輸出受試者、群組摘要與 `behavior_table.csv`。Dyslexia 改用 `--dataset dyslexia`、ETDD70 的 `--source`、對應 manifest 與切分；摘要同樣指定 Dyslexia。此分析包含全部診斷組受試者，不依預測正確與否篩選。

## 選用疊圖

IG 完成且收斂後，可將歸因與實際輸入疊在原始閱讀材料上：

```bash
python explain.py overlay \
  --ig-runs xai/dyslexia/fold_0 \
  --stimuli /path/to/stimuli --output xai/dyslexia/overlays
```

`--stimuli` 只接受圖片目錄，遞迴搜尋以下檔名，不需要刺激索引 CSV。

| 資料集 | 圖片命名與尺寸 |
|---|---|
| Dyslexia | `s7_stimuli_t1.jpg`、`s7_stimuli_t4.jpg`、`s7_stimuli_t5.jpg`，1680 × 1050；亦接受 `.jpeg`／`.png` |
| ADHD | `emrlab_i001t010p01l01.png` 格式，1024 × 768；`i` 為文章、`p` 為頁碼、後綴須為 `l01` |

缺圖、重複對應與尺寸不符會報錯。ADHD 兩頁紀錄依 segment 順序對應頁碼；單頁紀錄無法確定頁碼時，另提供 `--page-map /path/to/page_map.csv`，欄位為 `subject_id,observation_id,page`，並涵蓋所有納入紀錄。

可在 `--ig-runs` 後提供多折結果，但須屬於同一模型與模式。輸出含 300 dpi PNG、數值組平均、`membership.csv`、`display_scales.csv` 與來源設定；顯示縮放不改動 IG 數值。

## 合成範例

這些範例使用人工建立的歸因值、指標與計數，供安裝後熟悉摘要操作，不需真實受試者資料。它們整理已存在的數值，不執行模型訓練或 IG 計算。

### 快速試用

先用一份 Dyslexia 合成 IG 資料產生受試者與群組摘要：

```bash
python -m reporting.summarize_ig --dataset dyslexia \
  --input reporting/examples/synthetic_dyslexia_ig.csv --output outputs/example_dyslexia_ig
```

執行後開啟 `outputs/example_dyslexia_ig/ig_median_summary.csv`，即可查看 T1／T4／T5 各輸入分支的 TN／TP 中位數。同一目錄另有 `participant_summary.csv` 與 `group_summary.csv`，分別保存受試者值與群組統計。

### 其他摘要範例

依需要選擇下列命令；每個範例使用獨立輸出目錄。

```bash
# ADHD joint IG summaries
python -m reporting.summarize_ig \
  --input merged=reporting/examples/synthetic_ig_merged.csv  \
          control-vs-c=reporting/examples/synthetic_ig_adhdc.csv  \
          control-vs-i=reporting/examples/synthetic_ig_adhdi.csv \
  --output outputs/example_adhd_ig

# Paired event-removal summaries
python -m reporting.removal --dataset adhd \
  --input merged=reporting/examples/synthetic_removal_content.csv --output outputs/example_adhd_removal
python -m reporting.removal --dataset dyslexia \
  --input reporting/examples/synthetic_dyslexia_removal_content.csv --output outputs/example_dyslexia_removal

# Classification performance summary
python -m reporting.performance --input custom=reporting/examples/synthetic_fold_metrics.csv \
  --baseline-models LR RF --output outputs/example_performance

# Eye-movement behavior summaries
python -m reporting.behavior --dataset adhd \
  --input reporting/examples/synthetic_behavior_content.csv --output outputs/example_adhd_behavior
python -m reporting.behavior --dataset dyslexia \
  --input reporting/examples/synthetic_dyslexia_behavior_content.csv --output outputs/example_dyslexia_behavior
```

## 資料格式與方法規則

### 原始資料格式

| 資料集 | 取得方式與預設螢幕尺寸 |
|---|---|
| ADHD | 向資料持有者依授權程序取得；1024 × 768 |
| Dyslexia | [ETDD70](https://doi.org/10.5281/zenodo.13332134)；1680 × 1050 |
| ASD | [來源資料集](https://doi.org/10.6084/m9.figshare.20113592.v1)；1280 × 1024 |

**ADHD：**每列為 fixation 事件，時間以 ms、座標以像素表示。必要欄位為 `id, group, trial, psid, line_page, witem, wno, fno, fonset, xpos, ypos, fixdur, sacdur`。`group` 為 1 Control、2 ADHD-C、3 ADHD-I；`psid` 是文章，`trial` 是頁面紀錄。整份來源需含 22 個文章標籤；每人 1–22 篇、每篇一至兩頁，兩頁 trial 須相鄰且詞序連續，行號有效範圍為 1–4。逐取樣 gaze 不能直接當成 fixation 表；文字行與詞的標籤須已準備完成，本套件不含原研究的人工 AOI 校正介面。

**Dyslexia：**指定解壓縮後的 ETDD70 根目錄，含 `dyslexia_class_label.csv` 與 `data/data/Subject_*_T1_*_fixations.csv`、`*_saccades.csv`，另有 T4／T5 對應檔。標籤欄為 `subject_id,class_id`（0／1）；fixation 欄為 `fix_x,fix_y,duration_ms,start_ms,end_ms,aoi_line`；saccade 欄為 `start_x,start_y,end_x,end_y,duration_ms`。沿用已提供的事件，不重新偵測。原研究模式要求 70 人、210 筆紀錄。

**ASD：**根目錄含 `Metadata_Participants.csv` 與 `Eye-tracking Output/`。Metadata 需 `ParticipantID,Class`（ASD／TD）；眼動 CSV 需 `Participant,Trial,Stimulus,RecordingTime [ms],Category Right,Index Right,Point of Regard Right X [px],Point of Regard Right Y [px]`。CSV 檔案數不等於受試者人數，實際有效人數以輸出 manifest 為準。

ASD 依右眼取樣重建事件：同時間相同取樣留一次，衝突取樣視為無效；間隔基準為正時間差中位數，無法估計時用 20 ms，超過三倍間隔或無效取樣均中斷序列。只合併連續、類型與 index 相同的有效 Fixation／Saccade。持續時間是取樣時間支持的總和，座標為時間加權平均，不是儀器直接匯出的事件持續時間。同受試者、trial、刺激與完整有序輸入相同的重複片段僅保留一次。排除、重複與來源資訊記錄於輸出稽核檔。

### Maps 與特徵順序

Map1 對全螢幕內的測量有效 fixation，以 `log1p(duration_ms)` 加權 Gaussian；Map2／Map3 表示相鄰有效 fixation 的水平向右／向左轉移，不跨無效事件連線，水平位移為零者不加入方向 maps。輸出為 float32、`3 × 224 × 224`，Gaussian sigma 為輸出座標 2 px、截斷 3 sigma，重疊強度累加。前處理不擬合訓練折正規化。

12 項 scalar 順序如下；同樣記錄於 manifest 的 `scalar_feature_order`，請勿自行重排。ASD 的最後三項是水平移動特徵，不代表閱讀順序。

| 順序 | ADHD／Dyslexia | ASD |
|---|---|---|
| 1 | `log1p_recording_duration_ms` | 同閱讀資料 |
| 2 | `log1p_fixation_count` | 同閱讀資料 |
| 3 | `log1p_total_fixation_duration_ms` | 同閱讀資料 |
| 4 | `mean_fixation_duration_ms` | 同閱讀資料 |
| 5 | `std_fixation_duration_ms` | 同閱讀資料 |
| 6 | `mean_saccade_duration_ms` | 同閱讀資料 |
| 7 | `std_saccade_duration_ms` | 同閱讀資料 |
| 8 | `mean_saccade_amplitude_roi` | 同閱讀資料 |
| 9 | `std_saccade_amplitude_roi` | 同閱讀資料 |
| 10 | `regression_fraction` | `leftward_fraction` |
| 11 | `mean_progression_amplitude_roi` | `mean_rightward_amplitude_roi` |
| 12 | `mean_regression_amplitude_roi` | `mean_leftward_amplitude_roi` |

`--config` 可指定由 `configs/<dataset>.json` 複製的設定，只接受 `dataset`、`screen.width`、`screen.height`、`representation_mode`；表徵值保留 `all_valid_horizontal_c3`。不提供欄位改名或事件公式設定。`qc.csv` 與 `quality_summary.csv` 為逐紀錄計數，不是群組平均；ASD 另有刺激、來源、重複與序列附檔，目前 CNN 不以序列附檔作 LSTM 輸入。

### 切分與選模

以受試者為單位分層五折：一折測試、下一折驗證、其餘三折訓練。ADHD 依三個診斷組分層，亞型保留共同切分的對應組別。Map clipping（P99）、正規化、scalar 標準化及類別權重只由訓練組估計。

神經網路以 validation loss 選 checkpoint；差值不超過 `1e-12` 時，以 validation AUROC 決定，並依改善情況執行 early stopping。分類門檻固定 0.5。預設最大 epochs／patience 為 Dyslexia 100／20、ASD 100／10、ADHD 150／25；其他設定以 `modeling/profiles.json` 為準，覆寫設定會改變研究流程。

Baseline 的補值、缺失指示欄與 LR／SVM 標準化只用訓練資料擬合，依 validation AUROC 選候選模型，同分取網格中第一個，不合併訓練與驗證資料重訓。

### IG 與摘要

Joint IG 同時歸因 maps 與 scalars，目標為陽性類別的受試者 logit。Map 參考值為原始零圖經保存正規化後的輸入，scalar 參考值為標準化空間的零。梯形積分由 64 區間開始，殘差超過 0.01 logit 時加倍，最多 1,024；未收斂結果會保留並標記，不能視為通過完整性檢查，overlay 會拒絕使用。

每人的 `joint_ig.npz` 保存完整像素與 scalar 歸因，`ig_completeness.json` 記錄完整性檢查，`segment_index.csv` 對應各筆輸入紀錄。請保留 NPZ；分支歸因總和無法還原空間分佈。

摘要讀取 `content_signed_ig.csv`，先在每人每個內容加總 12 項 scalar 歸因，再對 ADHD 可用文章等權平均；Dyslexia 的 T1／T4／T5 分開。保留正負號，不取絕對值。受試者摘要保留 TN／TP／FP／FN，群組中位數與四分位數僅呈現 TN／TP。後兩組是依原預測定義的子群，不代表完整診斷組；不同模型的歸因尺度不能直接比較。

輸入需 `subject_id,group,content_id,component,signed_sum`；`component` 為三個 maps 加完整 12 項 scalar，或一列已加總的 scalar。`fold` 選填且每人／模型須一致。Dyslexia 亦支援舊版 `task=T1/T4/T5` 而無 `content_id` 的格式。程式檢查結構與聚合一致性，不驗證預先加總值的來源或研究結果是否重現。

### 配對移除與缺失值

支援短／長注視、同列短／長距離向右與向左轉移，以及同列／跨列向左比較。同列／跨列向右比較未納入公開程式：Dyslexia 無人符合配對事件數要求，ADHD 的可配對文章覆蓋率有限且不穩定，因此未列為主要結果。

長短門檻依各折訓練受試者、各內容分別取注視時間及同列方向轉移距離的中位數：≤ 中位數為短，> 中位數為長。同列／跨列要求可識別的端點行標籤；跨列向左不直接等同 return sweep。

每次在同一人、同內容、同 map 的兩個事件池各不放回抽取 3 個事件，分別移除，預設 30 次、seed 42。每次只重建指定 map 通道，其餘 maps 與 scalars 不變。`Δlogit = 原始 logit − 移除後 logit`；正值表示移除後降低。`Excess = target_delta − control_delta`，先在配對試次相減，不是兩組中位數相減。

先確認原始事件能重建原 maps。公開權重的 `reproduce` 會重算訓練門檻並核對隨附檔；`new-data` 直接讀取該折 `train_thresholds.csv`，不得用新資料重估。事件不足的試次／文章排除，不補零。成功試次先在每人每篇平均，ADHD 再對成功文章等權平均；Dyslexia 按任務分開。摘要讀取 `content_means.csv`，不要使用 `trials.csv` 或已平均的 `subject_means.csv`。

必要欄位為 `subject_id,group,content_id,channel,condition,target_delta,control_delta,excess`；`fold` 選填且須一致。保留 `coverage.csv` 與 trial 資料，因成功內容平均不能還原失敗配對。某條件完全無成功配對者不計入其摘要人數。移除分析與 IG 都不構成因果證據。

### 行為與效能統計

行為比例先按每人／內容計算，再對 ADHD 的可用文章等權平均；Dyslexia 分開任務。長注視分母為全部有效 fixation；長方向轉移分母為該方向可識別行標籤的全部同列轉移；跨列向左分母為全部有效向左轉移，含未知行標籤。零分子保留為零、零分母為缺失；群組平均與樣本 SD 使用受試者值，n<2 的 SD 未定義。Merged ADHD 與亞型成員重疊，不是額外獨立 cohort。

行為摘要需 `participant_content.csv` 的 `subject_id,content_id,stratify_label,measure,target_count,denominator_count`，不使用已彙整結果。計數須為非負整數且分子不超過分母；若有 `proportion`，須符合計數。每次提供單一 cohort 的門檻分析；選填的 `line_availability` 依有方向事件的內容平均。ADHD 行為用共同 merged 門檻，亞型移除則使用各模型自己的訓練門檻。

效能分析要求每個模型含 `fold_0` 至 `fold_4`，各折保存 `test_predictions.csv`（亦接受 `by_loss/` 子目錄），每人只出現於一個測試折。分類指標包括 AUROC、balanced accuracy、sensitivity、specificity、F1；另計 Brier score 與 log loss。預設 10,000 次按折與類別分層的受試者 bootstrap，固定模型不重訓，各模型共用抽樣索引計算配對 AUROC 差值；區間不含重訓變異，也未做多重比較校正。參考模型的五折預測另輸出五個固定分箱的校準數據，不重新校準或繪圖。

效能摘要讀取 `fold_metrics.csv`，需 `model,fold,auroc,balanced_accuracy,sensitivity,specificity,f1`，每個模型恰有 0–4 五折；以 `TASK=PATH` 指定任務。輸出平均與樣本 SD，不是新的信賴區間。`--baseline-models` 與神經網路輸入清單不可重疊；列出的 baseline 須在該任務均存在，不同候選清單分開執行。

## 權重與流程架構

Dyslexia／ASD 權重位於 `checkpoints/<dataset>/<condition>/fold_<n>/`；ADHD 位於 `checkpoints/adhd/<task>/<condition>/fold_<n>/`。同一折的檔案須一起保留，輸入條件間沿用相同任務切分。

ADHD 亞型的材料來源紀錄保存檔名、圖片 SHA256、文章／頁碼與文字行幾何資訊，不需沿用原主機的圖片絕對路徑。

| 檔案 | 用途 |
|---|---|
| `best_loss.pt` | 公開模型權重與設定 |
| `normalization.json` | 該折訓練資料估計的正規化參數 |
| `legacy_compatibility.json` | 核對權重、資料指紋與模型來源 |
| `input_spec.json` | 新資料模式需符合的表徵、內容與座標規格 |
| `train_thresholds.csv` | 完整多模態閱讀模型的事件門檻，共 20 折提供 |
| 上層的 `splits.json` | 原始五折的訓練、驗證與測試受試者角色 |

```mermaid
flowchart LR
    raw[原始資料] --> prep[前處理]
    prep --> inputs[Manifest 與 tensors]
    inputs --> train[訓練或公開權重推論]
    train --> predictions[預測]
    predictions --> analysis[效能分析或閱讀 XAI]
    inputs --> analysis
    raw --> analysis
    analysis --> summary[CSV 摘要]
```

## 查詢參數

完整選項請查詢各命令的 `--help`：

| 命令 |
|---|
| `python preprocess.py --help` |
| `python train.py splits --help` |
| `python train.py train --help` |
| `python -m checkpointing.export_test_predictions --help` |
| `python explain.py ig --help` |
| `python explain.py removal --help` |
| `python explain.py overlay --help` |
| `python -m modeling.train_baselines --help` |
| `python -m analysis.report --help` |
| `python -m analysis.behavior --help` |
| `python -m reporting.summarize_ig --help` |
| `python -m reporting.removal --help` |
| `python -m reporting.performance --help` |
| `python -m reporting.behavior --help` |

公開權重的環境與容許誤差以逐折相容性紀錄為準。部分真實資料流程已核對，但尚未完整重跑五折訓練與全研究規模 XAI；合成範例成功執行不代表論文效能已重現。
