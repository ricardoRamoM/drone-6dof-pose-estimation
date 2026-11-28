# Estructura del Proyecto
```text
.
├── dataset
│   ├── v1_0
│   │   ├── frames
│   │   │   ├── bebop_001_desde_piso  [31 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_002_avance_bajo  [37 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_003_elevacion  [32 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_004_avance_elevacion  [36 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_005_pared_1  [30 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_006_pared_2  [28 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_007_avance_giro  [52 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_008_diagonal  [30 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_009_esquina_opuesta  [57 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_010_recorrido_lateral  [47 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_011_recorrido_circular  [94 entries exceeds filelimit, not opening dir]
│   │   │   └── bebop_012_recorrido_completo  [172 entries exceeds filelimit, not opening dir]
│   │   ├── frames_all  [646 entries exceeds filelimit, not opening dir]
│   │   ├── videos
│   │   │   ├── bebop_001_desde_piso.avi
│   │   │   ├── bebop_002_avance_bajo.avi
│   │   │   ├── bebop_003_elevacion.avi
│   │   │   ├── bebop_004_avance_elevacion.avi
│   │   │   ├── bebop_005_pared_1.avi
│   │   │   ├── bebop_006_pared_2.avi
│   │   │   ├── bebop_007_avance_giro.avi
│   │   │   ├── bebop_008_diagonal.avi
│   │   │   ├── bebop_009_esquina_opuesta.avi
│   │   │   ├── bebop_010_recorrido_lateral.avi
│   │   │   ├── bebop_011_recorrido_circular.avi
│   │   │   └── bebop_012_recorrido_completo.avi
│   │   ├── colmap_alignment_stage1.json
│   │   ├── poses_colmap.csv
│   │   ├── poses_colmap_metric_aligned_A.csv
│   │   └── poses_colmap_split.csv
│   ├── v1_0_v2_0
│   │   ├── frames
│   │   │   ├── bebop_001_desde_piso  [31 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_001_val  [325 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_002_avance_bajo  [37 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_002_train  [165 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_003_elevacion  [32 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_003_train  [222 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_004_avance_elevacion  [36 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_004_train  [268 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_005_pared_1  [30 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_005_train  [319 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_006_pared_2  [28 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_007_avance_giro  [52 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_008_diagonal  [30 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_009_esquina_opuesta  [57 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_010_recorrido_lateral  [47 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_011_recorrido_circular  [94 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_012_recorrido_completo  [172 entries exceeds filelimit, not opening dir]
│   │   │   └── ref_frame
│   │   │       ├── ref_frame001.jpg
│   │   │       ├── ref_frame002.jpg
│   │   │       ├── ref_frame003.jpg
│   │   │       ├── ref_frame004.jpg
│   │   │       ├── ref_frame005.jpg
│   │   │       ├── ref_frame006.jpg
│   │   │       ├── ref_frame007.jpg
│   │   │       ├── ref_frame008.jpg
│   │   │       ├── ref_frame009.jpg
│   │   │       ├── ref_frame010.jpg
│   │   │       ├── ref_frame011.jpg
│   │   │       ├── ref_frame012.jpg
│   │   │       ├── ref_frame013.jpg
│   │   │       ├── ref_frame014.jpg
│   │   │       └── ref_frame015.jpg
│   │   └── frames_all  [1315 entries exceeds filelimit, not opening dir]
│   ├── v2_0
│   │   ├── bebop_tests
│   │   │   ├── bebop_001_val.avi
│   │   │   ├── bebop_002_train.avi
│   │   │   ├── bebop_003_train.avi
│   │   │   ├── bebop_004_train.avi
│   │   │   ├── bebop_005_train.avi
│   │   │   ├── bebop_test_001.avi
│   │   │   ├── bebop_test_002.avi
│   │   │   ├── bebop_test_003.avi
│   │   │   ├── bebop_test_004.avi
│   │   │   ├── bebop_test_005.avi
│   │   │   ├── bebop_test_006.avi
│   │   │   ├── bebop_test_007.avi
│   │   │   ├── bebop_test_008.avi
│   │   │   ├── bebop_test_009.avi
│   │   │   ├── bebop_test_010.avi
│   │   │   └── bebop_test_011.avi
│   │   ├── frames
│   │   │   ├── bebop_001_val  [325 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_002_train  [165 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_003_train  [222 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_004_train  [268 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_005_train  [319 entries exceeds filelimit, not opening dir]
│   │   │   └── ref
│   │   │       ├── ref_frame001.jpg
│   │   │       ├── ref_frame002.jpg
│   │   │       ├── ref_frame003.jpg
│   │   │       ├── ref_frame004.jpg
│   │   │       ├── ref_frame005.jpg
│   │   │       ├── ref_frame006.jpg
│   │   │       ├── ref_frame007.jpg
│   │   │       ├── ref_frame008.jpg
│   │   │       ├── ref_frame009.jpg
│   │   │       ├── ref_frame010.jpg
│   │   │       ├── ref_frame011.jpg
│   │   │       ├── ref_frame012.jpg
│   │   │       ├── ref_frame013.jpg
│   │   │       ├── ref_frame014.jpg
│   │   │       └── ref_frame015.jpg
│   │   ├── frames_all  [1314 entries exceeds filelimit, not opening dir]
│   │   ├── videos
│   │   │   └── bebop_test_001.avi
│   │   ├── colmap_reference_positions.txt
│   │   └── poses_split.csv
│   ├── v2_1
│   │   ├── frames
│   │   │   ├── bebop_test_001  [80 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_test_002  [91 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_test_003  [74 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_test_004  [140 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_test_005  [88 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_test_006  [57 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_test_007  [112 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_test_008  [119 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_test_009  [101 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_test_010  [115 entries exceeds filelimit, not opening dir]
│   │   │   └── bebop_test_011  [146 entries exceeds filelimit, not opening dir]
│   │   ├── frames_all  [1123 entries exceeds filelimit, not opening dir]
│   │   └── videos
│   │       ├── bebop_test_001.avi
│   │       ├── bebop_test_002.avi
│   │       ├── bebop_test_003.avi
│   │       ├── bebop_test_004.avi
│   │       ├── bebop_test_005.avi
│   │       ├── bebop_test_006.avi
│   │       ├── bebop_test_007.avi
│   │       ├── bebop_test_008.avi
│   │       ├── bebop_test_009.avi
│   │       ├── bebop_test_010.avi
│   │       └── bebop_test_011.avi
│   ├── .~lock.poses_colmap_metric_aligned_A.csv#
│   └── .~lock.poses_colmap_split.csv#
├── outputs_nn
│   ├── resnet18
│   │   ├── analysis
│   │   │   ├── runs
│   │   │   │   ├── v2_0_run_01_ep2_bs2_lr0p0001
│   │   │   │   │   ├── 01_loss.png
│   │   │   │   │   ├── 02_position_error.png
│   │   │   │   │   ├── 03_orientation_error.png
│   │   │   │   │   ├── 04_learning_rate.png
│   │   │   │   │   ├── 05_generalization_gap.png
│   │   │   │   │   ├── 06_summary.png
│   │   │   │   │   └── report.md
│   │   │   │   ├── v2_0_run_02_ep4_bs1_lr0p0001
│   │   │   │   │   ├── 01_loss.png
│   │   │   │   │   ├── 02_position_error.png
│   │   │   │   │   ├── 03_orientation_error.png
│   │   │   │   │   ├── 04_learning_rate.png
│   │   │   │   │   ├── 05_generalization_gap.png
│   │   │   │   │   ├── 06_summary.png
│   │   │   │   │   └── report.md
│   │   │   │   ├── v2_0_run_03_ep80_bs4_lr0p0001
│   │   │   │   │   ├── 01_loss.png
│   │   │   │   │   ├── 02_position_error.png
│   │   │   │   │   ├── 03_orientation_error.png
│   │   │   │   │   ├── 04_learning_rate.png
│   │   │   │   │   ├── 05_generalization_gap.png
│   │   │   │   │   ├── 06_summary.png
│   │   │   │   │   └── report.md
│   │   │   │   ├── v2_0_run_04_ep10_bs8_lr0p0001
│   │   │   │   │   ├── 01_loss.png
│   │   │   │   │   ├── 02_position_error.png
│   │   │   │   │   ├── 03_orientation_error.png
│   │   │   │   │   ├── 04_learning_rate.png
│   │   │   │   │   ├── 05_generalization_gap.png
│   │   │   │   │   ├── 06_summary.png
│   │   │   │   │   └── report.md
│   │   │   │   ├── v2_0_run_05_ep10_bs4_lr0p0001
│   │   │   │   │   ├── 01_loss.png
│   │   │   │   │   ├── 02_position_error.png
│   │   │   │   │   ├── 03_orientation_error.png
│   │   │   │   │   ├── 04_learning_rate.png
│   │   │   │   │   ├── 05_generalization_gap.png
│   │   │   │   │   ├── 06_summary.png
│   │   │   │   │   └── report.md
│   │   │   │   ├── v2_0_run_06_ep10_bs4_lr5e-05
│   │   │   │   │   ├── 01_loss.png
│   │   │   │   │   ├── 02_position_error.png
│   │   │   │   │   ├── 03_orientation_error.png
│   │   │   │   │   ├── 04_learning_rate.png
│   │   │   │   │   ├── 05_generalization_gap.png
│   │   │   │   │   ├── 06_summary.png
│   │   │   │   │   └── report.md
│   │   │   │   ├── v2_0_run_07_ep10_bs4_lr0p0002
│   │   │   │   │   ├── 01_loss.png
│   │   │   │   │   ├── 02_position_error.png
│   │   │   │   │   ├── 03_orientation_error.png
│   │   │   │   │   ├── 04_learning_rate.png
│   │   │   │   │   ├── 05_generalization_gap.png
│   │   │   │   │   ├── 06_summary.png
│   │   │   │   │   └── report.md
│   │   │   │   ├── v2_0_run_08_ep80_bs8_lr0p0001
│   │   │   │   │   ├── 01_loss.png
│   │   │   │   │   ├── 02_position_error.png
│   │   │   │   │   ├── 03_orientation_error.png
│   │   │   │   │   ├── 04_learning_rate.png
│   │   │   │   │   ├── 05_generalization_gap.png
│   │   │   │   │   ├── 06_summary.png
│   │   │   │   │   └── report.md
│   │   │   │   ├── v2_0_run_09_ep80_bs8_lr5e-05
│   │   │   │   │   ├── 01_loss.png
│   │   │   │   │   ├── 02_position_error.png
│   │   │   │   │   ├── 03_orientation_error.png
│   │   │   │   │   ├── 04_learning_rate.png
│   │   │   │   │   ├── 05_generalization_gap.png
│   │   │   │   │   ├── 06_summary.png
│   │   │   │   │   └── report.md
│   │   │   │   ├── v2_0_run_10_ep300_bs8_lr0p0001
│   │   │   │   │   ├── 01_loss.png
│   │   │   │   │   ├── 02_position_error.png
│   │   │   │   │   ├── 03_orientation_error.png
│   │   │   │   │   ├── 04_learning_rate.png
│   │   │   │   │   ├── 05_generalization_gap.png
│   │   │   │   │   ├── 06_summary.png
│   │   │   │   │   └── report.md
│   │   │   │   ├── v2_0_run_11_ep300_bs8_lr0p0001_sd123
│   │   │   │   │   ├── 01_loss.png
│   │   │   │   │   ├── 02_position_error.png
│   │   │   │   │   ├── 03_orientation_error.png
│   │   │   │   │   ├── 04_learning_rate.png
│   │   │   │   │   ├── 05_generalization_gap.png
│   │   │   │   │   ├── 06_summary.png
│   │   │   │   │   └── report.md
│   │   │   │   ├── v2_0_run_12_ep2_bs8_lr0p0001_sd42_smoke_test
│   │   │   │   │   ├── 01_loss.png
│   │   │   │   │   ├── 02_position_error.png
│   │   │   │   │   ├── 03_orientation_error.png
│   │   │   │   │   ├── 04_learning_rate.png
│   │   │   │   │   ├── 05_generalization_gap.png
│   │   │   │   │   ├── 06_summary.png
│   │   │   │   │   └── report.md
│   │   │   │   ├── v2_0_run_13_ep120_bs8_lr0p0001_sd42_scheduler_ep120
│   │   │   │   │   ├── 01_loss.png
│   │   │   │   │   ├── 02_position_error.png
│   │   │   │   │   ├── 03_orientation_error.png
│   │   │   │   │   ├── 04_learning_rate.png
│   │   │   │   │   ├── 05_generalization_gap.png
│   │   │   │   │   ├── 06_summary.png
│   │   │   │   │   └── report.md
│   │   │   │   └── v2_0_run_14_ep120_bs8_lr0p0001_sd42_wd0p0001_e14_wd
│   │   │   │       ├── 01_loss.png
│   │   │   │       ├── 02_position_error.png
│   │   │   │       ├── 03_orientation_error.png
│   │   │   │       ├── 04_learning_rate.png
│   │   │   │       ├── 05_generalization_gap.png
│   │   │   │       ├── 06_summary.png
│   │   │   │       └── report.md
│   │   │   ├── summaries
│   │   │   │   ├── 10 epochs
│   │   │   │   │   ├── v2_0_run_04_ep10_bs8_lr0p0001.png
│   │   │   │   │   ├── v2_0_run_05_ep10_bs4_lr0p0001.png
│   │   │   │   │   ├── v2_0_run_06_ep10_bs4_lr5e-05.png
│   │   │   │   │   └── v2_0_run_07_ep10_bs4_lr0p0002.png
│   │   │   │   ├── 2 epochs
│   │   │   │   │   ├── v2_0_run_01_ep2_bs2_lr0p0001.png
│   │   │   │   │   ├── v2_0_run_02_ep4_bs1_lr0p0001.png
│   │   │   │   │   └── v2_0_run_12_ep2_bs8_lr0p0001_sd42_smoke_test.png
│   │   │   │   ├── 80 120 300 epochs
│   │   │   │   │   ├── v2_0_run_03_ep80_bs4_lr0p0001.png
│   │   │   │   │   ├── v2_0_run_08_ep80_bs8_lr0p0001.png
│   │   │   │   │   ├── v2_0_run_09_ep80_bs8_lr5e-05.png
│   │   │   │   │   ├── v2_0_run_10_ep300_bs8_lr0p0001.png
│   │   │   │   │   ├── v2_0_run_11_ep300_bs8_lr0p0001_sd123.png
│   │   │   │   │   ├── v2_0_run_13_ep120_bs8_lr0p0001_sd42_scheduler_ep120.png
│   │   │   │   │   └── v2_0_run_14_ep120_bs8_lr0p0001_sd42_wd0p0001_e14_wd.png
│   │   │   │   ├── v2_0_run_01_ep2_bs2_lr0p0001.png
│   │   │   │   ├── v2_0_run_02_ep4_bs1_lr0p0001.png
│   │   │   │   ├── v2_0_run_03_ep80_bs4_lr0p0001.png
│   │   │   │   ├── v2_0_run_04_ep10_bs8_lr0p0001.png
│   │   │   │   ├── v2_0_run_05_ep10_bs4_lr0p0001.png
│   │   │   │   ├── v2_0_run_06_ep10_bs4_lr5e-05.png
│   │   │   │   ├── v2_0_run_07_ep10_bs4_lr0p0002.png
│   │   │   │   ├── v2_0_run_08_ep80_bs8_lr0p0001.png
│   │   │   │   ├── v2_0_run_09_ep80_bs8_lr5e-05.png
│   │   │   │   ├── v2_0_run_10_ep300_bs8_lr0p0001.png
│   │   │   │   ├── v2_0_run_11_ep300_bs8_lr0p0001_sd123.png
│   │   │   │   ├── v2_0_run_12_ep2_bs8_lr0p0001_sd42_smoke_test.png
│   │   │   │   ├── v2_0_run_13_ep120_bs8_lr0p0001_sd42_scheduler_ep120.png
│   │   │   │   └── v2_0_run_14_ep120_bs8_lr0p0001_sd42_wd0p0001_e14_wd.png
│   │   │   └── all_reports.md
│   │   ├── analysis_compare
│   │   │   ├── 01_val_loss_compare.png
│   │   │   ├── 02_best_val_loss.png
│   │   │   ├── 03_best_position_error.png
│   │   │   ├── 04_best_orientation_error.png
│   │   │   ├── 05_numeric_summary.md
│   │   │   ├── 06_sanity_checks.md
│   │   │   ├── 07_fig1_pipeline_overview.png
│   │   │   ├── 08_fig2_hyperparam_sweep.png
│   │   │   ├── 09_fig3_overfitting.png
│   │   │   ├── 10_fig4_control_mechanisms.png
│   │   │   ├── 11_fig5_tradeoff_scatter.png
│   │   │   ├── 12_fig5b_overfit_diagnostic.png
│   │   │   ├── 13_fig6_pair_compare.png
│   │   │   ├── 14_fig7_training_times.png
│   │   │   └── report.md
│   │   ├── v2_0_run_01_ep2_bs2_lr0p0001
│   │   │   ├── best_model.pth
│   │   │   ├── history.json
│   │   │   └── run_info.json
│   │   ├── v2_0_run_02_ep4_bs1_lr0p0001
│   │   │   ├── best_model.pth
│   │   │   ├── history.json
│   │   │   └── run_info.json
│   │   ├── v2_0_run_03_ep80_bs4_lr0p0001
│   │   │   ├── best_model.pth
│   │   │   ├── history.json
│   │   │   └── run_info.json
│   │   ├── v2_0_run_04_ep10_bs8_lr0p0001
│   │   │   ├── best_model.pth
│   │   │   ├── history.json
│   │   │   └── run_info.json
│   │   ├── v2_0_run_05_ep10_bs4_lr0p0001
│   │   │   ├── best_model.pth
│   │   │   ├── history.json
│   │   │   └── run_info.json
│   │   ├── v2_0_run_06_ep10_bs4_lr5e-05
│   │   │   ├── best_model.pth
│   │   │   ├── history.json
│   │   │   └── run_info.json
│   │   ├── v2_0_run_07_ep10_bs4_lr0p0002
│   │   │   ├── best_model.pth
│   │   │   ├── history.json
│   │   │   └── run_info.json
│   │   ├── v2_0_run_08_ep80_bs8_lr0p0001
│   │   │   ├── best_model.pth
│   │   │   ├── history.json
│   │   │   └── run_info.json
│   │   ├── v2_0_run_09_ep80_bs8_lr5e-05
│   │   │   ├── best_model.pth
│   │   │   ├── history.json
│   │   │   └── run_info.json
│   │   ├── v2_0_run_10_ep300_bs8_lr0p0001
│   │   │   ├── best_model.pth
│   │   │   ├── history.json
│   │   │   └── run_info.json
│   │   ├── v2_0_run_11_ep300_bs8_lr0p0001_sd123
│   │   │   ├── best_model.pth
│   │   │   ├── history.json
│   │   │   └── run_info.json
│   │   ├── v2_0_run_12_ep2_bs8_lr0p0001_sd42_smoke_test
│   │   │   ├── best_model.pth
│   │   │   ├── history.json
│   │   │   ├── run_info.json
│   │   │   └── val_predictions.csv
│   │   ├── v2_0_run_13_ep120_bs8_lr0p0001_sd42_scheduler_ep120
│   │   │   ├── best_model.pth
│   │   │   ├── history.json
│   │   │   ├── run_info.json
│   │   │   └── val_predictions.csv
│   │   └── v2_0_run_14_ep120_bs8_lr0p0001_sd42_wd0p0001_e14_wd
│   │       ├── best_model.pth
│   │       ├── history.json
│   │       ├── run_info.json
│   │       └── val_predictions.csv
│   └── resnet18_v1.0
│       ├── best_model_2epochs.pth
│       ├── best_model.pth
│       ├── history_2epochs.json
│       └── history.json
├── results_colmap
│   ├── test_012
│   │   ├── sparse
│   │   │   └── 0
│   │   │       ├── cameras.bin
│   │   │       ├── images.bin
│   │   │       ├── points3D.bin
│   │   │       └── project.ini
│   │   └── database.db
│   ├── v1_0
│   │   ├── sparse
│   │   │   ├── 0
│   │   │   │   ├── cameras.bin
│   │   │   │   ├── images.bin
│   │   │   │   ├── points3D.bin
│   │   │   │   └── project.ini
│   │   │   ├── 0_txt
│   │   │   │   ├── cameras.txt
│   │   │   │   ├── images.txt
│   │   │   │   └── points3D.txt
│   │   │   ├── 1
│   │   │   │   ├── cameras.bin
│   │   │   │   ├── images.bin
│   │   │   │   ├── points3D.bin
│   │   │   │   └── project.ini
│   │   │   └── 1_txt
│   │   │       ├── cameras.txt
│   │   │       ├── images.txt
│   │   │       └── points3D.txt
│   │   ├── database.db
│   │   ├── database.db-shm
│   │   ├── database.db-wal
│   │   ├── no_registradas_modelo_principal.txt
│   │   ├── no_registradas_ningun_modelo.txt
│   │   ├── registradas_cualquier_modelo.txt
│   │   ├── registradas_modelo_0.txt
│   │   ├── registradas.txt
│   │   └── todas.txt
│   ├── v1_0_v2_0
│   │   ├── sparse
│   │   │   ├── 0
│   │   │   │   ├── cameras.bin
│   │   │   │   ├── images.bin
│   │   │   │   ├── points3D.bin
│   │   │   │   └── project.ini
│   │   │   ├── 1
│   │   │   │   ├── cameras.bin
│   │   │   │   ├── images.bin
│   │   │   │   ├── points3D.bin
│   │   │   │   └── project.ini
│   │   │   └── 1_txt
│   │   │       ├── cameras.txt
│   │   │       ├── images.txt
│   │   │       └── points3D.txt
│   │   ├── database.db
│   │   └── imagenes_restantes.txt
│   └── v2_0
│       ├── alignment
│       │   ├── alignment_summary.txt
│       │   ├── manual_review.txt
│       │   ├── poses_drone_FLU.csv
│       │   ├── pose_validation_all.csv
│       │   ├── pose_validation_summary.txt
│       │   └── similarity_transform_colmap_to_FLU.txt
│       ├── sparse
│       │   ├── 0
│       │   │   ├── cameras.bin
│       │   │   ├── images.bin
│       │   │   ├── points3D.bin
│       │   │   └── project.ini
│       │   └── 0_txt
│       │       ├── cameras.txt
│       │       ├── images.txt
│       │       └── points3D.txt
│       ├── database.db
│       └── filtering_report.txt
├── src
│   ├── analysis_nn
│   │   ├── analyze_run.py
│   │   ├── compare_runs.py
│   │   └── __init__.py
│   ├── neuralNetwork
│   │   ├── dataset.py
│   │   ├── __init__.py
│   │   ├── model.py
│   │   ├── test_resnet18.py
│   │   ├── train_2.py
│   │   └── train.py
│   ├── post_colmap
│   │   ├── filter
│   │   │   └── filter_colmap_reconstruction.py
│   │   ├── v1
│   │   │   ├── align_colmap_poses.py
│   │   │   ├── export_colmap_poses.py
│   │   │   ├── split_dataset.py
│   │   │   └── validate_poses.py
│   │   ├── align_colmap_to_flu.py
│   │   ├── split_dataset.py
│   │   └── validate_poses.py
│   ├── pre_colmap
│   │   └── extract_frames.py
│   └── __init__.py
├── .venv
│   ├── bin  [22 entries exceeds filelimit, not opening dir]
│   ├── include
│   │   └── python3.12
│   ├── lib
│   │   └── python3.12
│   │       └── site-packages  [99 entries exceeds filelimit, not opening dir]
│   ├── lib64 -> lib
│   ├── share
│   │   └── man
│   │       └── man1
│   │           ├── isympy.1
│   │           └── ttx.1
│   └── pyvenv.cfg
├── Bitacora.md
├── .gitignore
├── Progress_Report.md
├── README_04_11.md
├── README_07_10.md
├── README_11_11.md
├── README_21_10.md
├── README_28_10.md
├── README.md
├── requirements.txt
├── resumen_entrenamientos_drone_6dof.md
├── Technical_Advances.md
└── train_resnet18.ipynb

141 directories, 360 files
.
├── checkpoints
│   ├── .gitkeep
│   └── pretrained_heads_epoch_250.pth.tar
├── dataset
│   ├── results_colmap
│   │   ├── test_012
│   │   │   ├── sparse
│   │   │   │   └── 0
│   │   │   │       ├── cameras.bin
│   │   │   │       ├── images.bin
│   │   │   │       ├── points3D.bin
│   │   │   │       └── project.ini
│   │   │   └── database.db
│   │   ├── v1_0
│   │   │   ├── sparse
│   │   │   │   ├── 0
│   │   │   │   │   ├── cameras.bin
│   │   │   │   │   ├── images.bin
│   │   │   │   │   ├── points3D.bin
│   │   │   │   │   └── project.ini
│   │   │   │   ├── 0_txt
│   │   │   │   │   ├── cameras.txt
│   │   │   │   │   ├── images.txt
│   │   │   │   │   └── points3D.txt
│   │   │   │   ├── 1
│   │   │   │   │   ├── cameras.bin
│   │   │   │   │   ├── images.bin
│   │   │   │   │   ├── points3D.bin
│   │   │   │   │   └── project.ini
│   │   │   │   └── 1_txt
│   │   │   │       ├── cameras.txt
│   │   │   │       ├── images.txt
│   │   │   │       └── points3D.txt
│   │   │   ├── database.db
│   │   │   ├── database.db-shm
│   │   │   ├── database.db-wal
│   │   │   ├── no_registradas_modelo_principal.txt
│   │   │   ├── no_registradas_ningun_modelo.txt
│   │   │   ├── registradas_cualquier_modelo.txt
│   │   │   ├── registradas_modelo_0.txt
│   │   │   ├── registradas.txt
│   │   │   └── todas.txt
│   │   ├── v1_0_v2_0
│   │   │   ├── sparse
│   │   │   │   ├── 0
│   │   │   │   │   ├── cameras.bin
│   │   │   │   │   ├── images.bin
│   │   │   │   │   ├── points3D.bin
│   │   │   │   │   └── project.ini
│   │   │   │   ├── 1
│   │   │   │   │   ├── cameras.bin
│   │   │   │   │   ├── images.bin
│   │   │   │   │   ├── points3D.bin
│   │   │   │   │   └── project.ini
│   │   │   │   └── 1_txt
│   │   │   │       ├── cameras.txt
│   │   │   │       ├── images.txt
│   │   │   │       └── points3D.txt
│   │   │   ├── database.db
│   │   │   └── imagenes_restantes.txt
│   │   └── v2_0
│   │       ├── alignment
│   │       │   ├── alignment_summary.txt
│   │       │   ├── manual_review.txt
│   │       │   ├── poses_drone_FLU.csv
│   │       │   ├── pose_validation_all.csv
│   │       │   ├── pose_validation_summary.txt
│   │       │   └── similarity_transform_colmap_to_FLU.txt
│   │       ├── sparse
│   │       │   ├── 0
│   │       │   │   ├── cameras.bin
│   │       │   │   ├── images.bin
│   │       │   │   ├── points3D.bin
│   │       │   │   └── project.ini
│   │       │   └── 0_txt
│   │       │       ├── cameras.txt
│   │       │       ├── images.txt
│   │       │       └── points3D.txt
│   │       ├── database.db
│   │       └── filtering_report.txt
│   ├── v1_0
│   │   ├── frames  [12 entries exceeds filelimit, not opening dir]
│   │   ├── frames_all  [646 entries exceeds filelimit, not opening dir]
│   │   ├── videos  [12 entries exceeds filelimit, not opening dir]
│   │   ├── colmap_alignment_stage1.json
│   │   ├── poses_colmap.csv
│   │   ├── poses_colmap_metric_aligned_A.csv
│   │   └── poses_colmap_split.csv
│   ├── v1_0_v2_0
│   │   ├── frames  [18 entries exceeds filelimit, not opening dir]
│   │   └── frames_all  [1315 entries exceeds filelimit, not opening dir]
│   ├── v2_0
│   │   ├── bebop_tests  [16 entries exceeds filelimit, not opening dir]
│   │   ├── frames
│   │   │   ├── bebop_001_val  [325 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_002_train  [165 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_003_train  [222 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_004_train  [268 entries exceeds filelimit, not opening dir]
│   │   │   ├── bebop_005_train  [319 entries exceeds filelimit, not opening dir]
│   │   │   └── ref  [15 entries exceeds filelimit, not opening dir]
│   │   ├── frames_all  [1314 entries exceeds filelimit, not opening dir]
│   │   ├── videos
│   │   │   └── bebop_test_001.avi
│   │   ├── colmap_reference_positions.txt
│   │   └── poses_split.csv
│   ├── v2_1
│   │   ├── frames  [11 entries exceeds filelimit, not opening dir]
│   │   ├── frames_all  [1123 entries exceeds filelimit, not opening dir]
│   │   └── videos  [11 entries exceeds filelimit, not opening dir]
│   ├── .~lock.poses_colmap_metric_aligned_A.csv#
│   └── .~lock.poses_colmap_split.csv#
├── docs
│   ├── archive
│   │   ├── Bitacora.md
│   │   ├── README_04_11.md
│   │   ├── README_07_10.md
│   │   ├── README_11_11.md
│   │   ├── README_21_10.md
│   │   └── README_28_10.md
│   ├── figures
│   │   └── training_analysis  [15 entries exceeds filelimit, not opening dir]
│   └── reports
│       ├── Progress_Report.md
│       ├── Technical_Advances.md
│       ├── Training_Experiments_Summary.md
│       └── comparacion.md
├── eval_results
│   └── .gitkeep
├── experiments
│   └── .gitkeep
├── geomapnet  [12 entries exceeds filelimit, not opening dir]
├── src
│   ├── analysis_nn
│   │   ├── analyze_run.py
│   │   ├── compare_runs.py
│   │   └── __init__.py
│   ├── mapnet_adapters
│   │   ├── __init__.py
│   │   └── prepare_for_mapnet.py
│   ├── neuralNetwork
│   │   ├── dataset.py
│   │   ├── __init__.py
│   │   ├── model.py
│   │   ├── test_resnet18.py
│   │   ├── train_2.py
│   │   └── train.py
│   ├── post_colmap
│   │   ├── filter
│   │   │   └── filter_colmap_reconstruction.py
│   │   ├── v1
│   │   │   ├── align_colmap_poses.py
│   │   │   ├── export_colmap_poses.py
│   │   │   ├── split_dataset.py
│   │   │   └── validate_poses.py
│   │   ├── align_colmap_to_flu.py
│   │   ├── split_dataset.py
│   │   └── validate_poses.py
│   ├── pre_colmap
│   │   └── extract_frames.py
│   └── __init__.py
├── .gitignore
├── README.md
└── requirements.txt

61 directories, 103 files


*----------*****************************************************************************************************
*----------*****************************************************************************************************
*----------*****************************************************************************************************

