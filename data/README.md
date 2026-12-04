# Data

The data are not included. PPMI and ADNI are released under data use agreements that do not
allow redistribution. Apply for access, then place the files as below.

## PPMI

Source: Parkinson's Progression Markers Initiative, via the LONI Image & Data Archive
(https://www.ppmi-info.org). We used the study data download of 16 August 2026. Put the CSVs in
`data/raw/ppmi_csv/`:

```
Age_at_visit, Clinical_Diagnosis, Concomitant_Medication_Log, Demographics, Dopamine_Imaging,
Epworth_Sleepiness_Scale, Geriatric_Depression_Scale__Short_Version_,
LEDD_Concomitant_Medication_Log, MDS-UPDRS_Part_I, MDS-UPDRS_Part_I_Patient_Questionnaire,
MDS_UPDRS_Part_II__Patient_Questionnaire, MDS-UPDRS_Part_III,
MDS-UPDRS_Part_IV__Motor_Complications, Montreal_Cognitive_Assessment__MoCA_,
PD_Diagnosis_History, PPMI_PD_Variants_Genetic_Status_WGS, REM_Sleep_Behavior_Disorder_Screening_Questionnaire,
SCOPA-AUT, State-Trait_Anxiety_Inventory_for_Adults, Subject_Cohort_History,
Xing_Core_Lab_-_Quant_SBR, Xing_Core_Lab_-_Visual_Read, iu_genetic_consensus
```

File names carry the download date (e.g. `Demographics_16Aug2026.csv`); if yours differ, adjust
the file names in `src/trace_explain/data/preprocess_ppmi.py`.

## ADNI

Source: Alzheimer's Disease Neuroimaging Initiative (https://adni.loni.usc.edu), distributed as
the ADNIMERGE2 R package. Extract the package and convert the tables we use:

```
pip install pyreadr
python -m trace_explain.data.convert_adnimerge /path/to/ADNIMERGE2
```

This writes `data/raw/adni_csv/` (REGISTRY, VISITS, PTDEMOG, DXSUM, MMSE, MOCA, CDR, GDSCALE, FAQ,
NEUROBAT, ECOGPT, ECOGSP, NPIQ, VITALS, APOERES).

## Building the analysis tables

```
make data
```

runs both preprocessing scripts and creates the patient-level test splits in `data/interim/`.
Preprocessing is deterministic: the same extract gives byte-identical tables.

`metadata/ppmi_column_descriptions.csv` holds plain-language descriptions of the PPMI columns
(no patient data).
