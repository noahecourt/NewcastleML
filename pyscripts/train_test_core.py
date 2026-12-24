from fns import build_feature_table, filter_test_data, filter_train_data, data_preprocess, build_patient_cohort
from featurevectors import StaticRadiomics, MultiphaseRadiomics, EngineeredTempRadiomics, TimeSeriesRadiomics
from pathlib import Path
import pandas as pd
import json
import traceback
from datetime import datetime
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score
import pysera
from time import perf_counter

def save_run_info(run_info, run_dir):
    with open(run_dir / "run_info.json", "w") as file:
        json.dump(run_info, file, indent=4)

def main():
    # Build paths from this file rather than the current working directory, so
    # the script can be launched from either the project root or ``pyscripts``.
    project_root = Path(__file__).resolve().parent.parent
    #datapath = project_root / "breast1" / "NACT_extracted"
    datapath = project_root / "MAMA_MIA_ISPY2" / "images"
    clinpath = project_root / "clinical_and_imaging_info.xlsx"
    full_comb_list = [
        "M",
        "S",
        "E",
        "S_E",
        "M_E",
        "C_S_T",
        "C_T",
        "C_M_T",
        "C_S_E_T",
        "T",
        "S_T",
        "M_T"
    ]

    '''for deep features
    full_comb_list = [
        "DR",
        "C_DR",
        "C_S_DR",
        "C_S_E_DR",
        "DM",
        "C_DM",
        "C_M_DM",
        "C_S_DM"
    ]'''
    num_phases = 6
    static_phase = 0 # this is for the static phase 
    preprocess = True
    dataset_name = 'ispy2'
    comp = True # compressed 
    num_workers = 1
    random_state = 42
    n_splits = 5

    use_feature_cache = True
    cache_dir_parent = Path(__file__).resolve().parent / "feature_cache"

    save_cache = True

    #print(dataset["NACT_01"]["time_res"])
    # grid search of C for tuning

    c_vals = [0.001, 0.01, 0.1, 1]
    ks = [5, 10, 25, 50]

    def inner_cv_search(x_values, y_values, candidate_k: list, candidate_c: list, feature_names, inner_n_splits: int=4): # Helper for lg
        inner_cv = StratifiedKFold(n_splits=inner_n_splits, shuffle=True, random_state=random_state)
        best_k = None
        best_c = None
        best_mean_inner_auc = -np.inf # this is needed for obvious reasons

        for cand_k_value in candidate_k:
            for cand_c_value in candidate_c:
                inner_aucs = []
                candidate_is_valid = True

                for inner_train_index, inner_test_index in inner_cv.split(x_values, y_values):
                    inner_x_train_fold, inner_x_test_fold = x_values[inner_train_index], x_values[inner_test_index]
                    inner_y_train_fold, inner_y_test_fold = y_values[inner_train_index], y_values[inner_test_index]
                    try:
                        inner_x_train_fold, feature_names_filtered, vf, retain, selector, scalerobject = filter_train_data(inner_x_train_fold, inner_y_train_fold, feature_names=feature_names, k=cand_k_value)
                    except ValueError:
                        candidate_is_valid = False
                        break
                    inner_x_test_fold = filter_test_data(inner_x_test_fold, vf_object=vf, retain_matrix=retain, selector_object=selector, scaler_object=scalerobject)

                    inner_model = LogisticRegression(penalty='l1', C=cand_c_value, random_state=random_state, solver='saga', max_iter=5000, class_weight='balanced')
                    inner_model.fit(inner_x_train_fold, inner_y_train_fold)
                    inner_probability = inner_model.predict_proba(inner_x_test_fold)[:, 1]
                    inner_fold_auc = (roc_auc_score(inner_y_test_fold, inner_probability))
                    inner_aucs.append(inner_fold_auc)

                if not candidate_is_valid:
                    print(
                        f"  Skipping k={cand_k_value}, "
                        f"C={cand_c_value}: invalid in an inner fold"
                    )
                    continue
                mean_inner_auc = np.mean(inner_aucs)

                print(f"  k={cand_k_value}, "f"C={cand_c_value}, "f"mean inner AUC={mean_inner_auc:.3f}")
                if mean_inner_auc > best_mean_inner_auc:
                    best_mean_inner_auc = mean_inner_auc
                    best_k = cand_k_value
                    best_c = cand_c_value
        if best_k is None:
            raise ValueError("no valid k/C combination found")

        return best_k, best_c, best_mean_inner_auc

    cohort_checks = ["phase_nums", "acquisition_times", "pcr_values", "clinical_features"]

    eligible_folders, cohort_report = build_patient_cohort(datapath=clinpath, checks=cohort_checks, dataset_name=dataset_name, expected_num_phases=num_phases)
    if not eligible_folders:
        raise ValueError('there are no eligible folders')
    print(f'number of eligible patients: {len(eligible_folders)}')
    excluded = cohort_report.loc[~cohort_report['eligible']]
    print(excluded['exclusion_reason'].value_counts())
    expected_ids = [folder.removesuffix("_data") for folder in eligible_folders]

    for i, comb in enumerate(full_comb_list, start=1):
        print(f"\nRunning combination {i}/{len(full_comb_list)}: {comb}")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        run_dir = Path(__file__).resolve().parent / "output" / f"{dataset_name}_{comb}_{timestamp}"
        run_dir.mkdir(parents=True, exist_ok=False)

        run_info = {
            "timestamp": timestamp,
            "status": "running",
            "dataset": dataset_name,
            "combination": comb,
            "num_phases": num_phases,
            "static_phase": static_phase,
            "preprocess": preprocess,
            "random_state": random_state,
            "outer_folds": n_splits,
            "inner_folds": 4,
            "c_vals": c_vals,
            "ks": ks,
            "fold_results": [],
            "use feature cache": use_feature_cache
        }

        save_run_info(run_info, run_dir)

        start = perf_counter()

        try:
            x, y, feature_names, patient_ids, num_of_patients, num_of_features = build_feature_table(dataset_name=dataset_name, num_phases=num_phases, static_phase=static_phase, datapath=datapath, clinpath=clinpath, comb=comb, preprocess=preprocess, comp=comp, num_workers=num_workers, selected_patients=eligible_folders, use_feature_cache=use_feature_cache, cache_dir_parent=cache_dir_parent, save_cache=save_cache)

            run_info["num_patients"] = num_of_patients
            run_info["num_features"] = num_of_features

            save_run_info(run_info, run_dir)

            if patient_ids != expected_ids:
                missing = sorted(set(expected_ids) - set(patient_ids))
                raise ValueError(f"Patient IDs or order changed during extraction. Missing: {missing}")

            if not np.isfinite(x).all():
                raise ValueError('nan or infinite features were produced')

            print(f"number of patients: {num_of_patients}\nnumber of features: {num_of_features}\ncomb: {comb}\nnum_phases: {num_phases}\nstatic_phase: {static_phase}\npreprocess: {preprocess}\ndataset_name: {dataset_name}\ncomp: {comp}\nnum_workers: {num_workers}\nrandom_state: {random_state}\nn_splits: {n_splits}\nks: {ks}\nc_vals: {c_vals}\n")

            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            lst_accu_stratified = []
            aucs = []

            outer_probabilities = []
            outer_labels = [] # this is for the actual pcr label
            outer_ids = []
            outer_folds = []

            
            for fold_number, (train_index, test_index) in enumerate(skf.split(x, y), start=1):
                
                x_train_fold, x_test_fold = x[train_index], x[test_index]
                y_train_fold, y_test_fold = y[train_index], y[test_index]

                best_k, best_c, best_inner_auc = inner_cv_search(x_values=x_train_fold, y_values=y_train_fold, feature_names=feature_names, candidate_k=ks, candidate_c=c_vals, inner_n_splits=4)

                print(
                    f"Chosen settings for outer fold {fold_number}: "
                    f"k={best_k}, C={best_c}, "
                    f"inner AUC={best_inner_auc:.3f}"
                )

                x_train_fold, feature_names_filtered, vf, retain, selector, scalerobject = filter_train_data(x_train_fold, y_train_fold, feature_names=feature_names, k=best_k)
                x_test_fold = filter_test_data(x_test_fold, vf_object=vf, retain_matrix=retain, selector_object=selector, scaler_object=scalerobject)
                model = LogisticRegression(penalty='l1', C=best_c, random_state=random_state, solver='saga', max_iter=5000, class_weight='balanced') # max_iter is a ceiling.

                print("selected features: ", feature_names_filtered)

                model.fit(x_train_fold, y_train_fold)
                lst_accu_stratified.append(model.score(x_test_fold, y_test_fold))

                y_probability = model.predict_proba(x_test_fold)[:, 1] # probability of pcr. list
                outer_probabilities.extend(y_probability)
                outer_labels.extend(y_test_fold)
                outer_ids.extend(patient_ids[index] for index in test_index)

                outer_folds.extend([fold_number] * len(test_index))

                fold_auc = roc_auc_score(y_test_fold, y_probability)
                aucs.append(fold_auc)
                print("Classes:", model.classes_)
                print("True labels:", np.unique(y_test_fold, return_counts=True))
                print("Predicted labels:", np.unique(model.predict(x_test_fold), return_counts=True))

                fold_result = {
                    "fold": fold_number,
                    "k": int(best_k),
                    "C": float(best_c),
                    "inner_auc": float(best_inner_auc),
                    "outer_auc": float(fold_auc),
                    "accuracy": float(lst_accu_stratified[-1]),
                    "selected_features": feature_names_filtered.tolist()
                }

                run_info["fold_results"].append(fold_result)

                save_run_info(run_info, run_dir)
                predictions = pd.DataFrame({
                    "patient_id": outer_ids,
                    "fold": outer_folds,
                    "pcr": outer_labels,
                    "probability": outer_probabilities
                })
                predictions.to_csv(run_dir / "predictions.csv", index=False)

            assert len(outer_probabilities) == len(y)
            assert len(outer_labels) == len(y)
            assert len(outer_ids) == len(y)
            assert len(set(outer_ids)) == len(y)
            

            pooled_auc = roc_auc_score(outer_labels, outer_probabilities) # this gets the 

            print("Pooled out-of-fold AUC:", pooled_auc)

            elapsed_time = (perf_counter() - start)/60

            run_info["pooled_auc"] = float(pooled_auc)
            run_info["mean_auc"] = float(np.mean(aucs))
            run_info["mean_accuracy"] = float(np.mean(lst_accu_stratified))
            run_info["elapsed_minutes"] = float(elapsed_time)
            run_info["status"] = "completed"

            save_run_info(run_info, run_dir)
            print(f"elapsed time: {elapsed_time}")
            print("Fold accuracies:", lst_accu_stratified)
            print("Mean accuracy:", np.mean(lst_accu_stratified))
            print("Fold ROC-AUCs:", aucs)
            print("Mean ROC-AUC:", np.mean(aucs))
            print("Chosen settings by outer fold:")
            for result in run_info["fold_results"]:
                print(result)

            # checking input
            print(x.shape)
            print(np.unique(y, return_counts=True))

        except Exception as error: #Codex rec
            run_info["status"] = "failed"
            run_info["error"] = str(error)
            run_info["traceback"] = traceback.format_exc()
            run_info["elapsed_minutes"] = (perf_counter() - start) / 60

            save_run_info(run_info, run_dir)

            print(f"Combination {comb} failed: {error}")
            traceback.print_exc()

            continue

        except KeyboardInterrupt: #Codex rec
            run_info["status"] = "interrupted"
            run_info["elapsed_minutes"] = (perf_counter() - start) / 60

            save_run_info(run_info, run_dir)

            print(f"Combination {comb} manually interrupted.")

            raise


if __name__ == "__main__":
    main()
