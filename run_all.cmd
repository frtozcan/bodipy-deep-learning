@echo off
rem run_all.cmd - tum analiz hattini sirayla calistirir (veri seti, oznitelikler, modeller, harici testler,
rem yorumlanabilirlik, ablasyonlar, bootstrap GA, sekiller). Loglar: results\logs\
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist results\logs mkdir results\logs
echo RUN_ALL START %date% %time%> results\logs\STATUS.txt
call :run build_dataset
call :run feature_extraction
call :run multiseed
call :run train
call :run external_test
call :run interpret
call :run attention_maps
call :run attention_stability
call :run shap_analysis
call :run external_pool --exclude-derin
call :run qy_bimodal
call :run solvent_ablation
call :run multisplit
call :run baselines
call :run task_ablation
call :run strict_core
call :run similarity
call :run bootstrap_ci
call :run lopo
call :run replot_figures
echo RUN_ALL ALL DONE %date% %time%>> results\logs\STATUS.txt
exit /b 0

:run
echo %1 START %date% %time%>> results\logs\STATUS.txt
python -u src\%1.py %2 > results\logs\%1.log 2>&1
if errorlevel 1 (
  echo %1 FAILED %date% %time%>> results\logs\STATUS.txt
  exit 1
)
echo %1 DONE %date% %time%>> results\logs\STATUS.txt
exit /b 0
